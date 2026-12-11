#!/usr/bin/env python3
"""Build the universal Terrain Diffusion jar for unobfuscated Minecraft releases (26.x).

Like mage (../mage/mod/build.py): the Minecraft-independent core (src/main/java minus the Loom-only Fabric 1.21.11
files) compiles once, for Java 17. The Minecraft-facing adapter (mc/src/java, written against the newest release,
with per-release overrides in mc/src/versions/<overlay>/) compiles once per release in versions.json against that
release's official server jar (the client screen and its mixins against the official client jar), into its own package. A Mixin config plugin picks the running release's adapter at
startup, so one jar serves every listed release on Fabric, Quilt, Forge and NeoForge, without Fabric API.

Each release also gets its own worldgen data, derived from its vanilla data by mc/datagen.py and served by the
adapter's built-in data pack.

  python3 mc/build.py build [--offline]
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import urllib.request
import zipfile

import datagen

MC = Path(__file__).resolve().parent
ROOT = MC.parent
CACHE = MC / '.cache'
BUILD = ROOT / 'build' / 'mc'
VERSIONS = json.loads((MC / 'versions.json').read_text())
PROPS = dict(line.split('=', 1) for line in (ROOT / 'gradle.properties').read_text().splitlines()
             if '=' in line and not line.lstrip().startswith('#'))
VERSION = PROPS['mod_version'].strip()
JAR_NAME = f"terrain-diffusion-vulkan-{VERSION}+mc26-universal.jar"
PACKAGE = 'com/github/xandergos/terraindiffusionmc/mc'
DEPENDENCIES = {
    'asm.jar': 'https://maven.fabricmc.net/org/ow2/asm/asm/9.10.1/asm-9.10.1.jar',
    'asm-tree.jar': 'https://maven.fabricmc.net/org/ow2/asm/asm-tree/9.10.1/asm-tree-9.10.1.jar',
    'mixin.jar': 'https://maven.fabricmc.net/net/fabricmc/sponge-mixin/0.17.5+mixin.0.8.7/sponge-mixin-0.17.5+mixin.0.8.7.jar',
    'neoforge-loader.jar': 'https://maven.neoforged.net/releases/net/neoforged/fancymodloader/loader/12.0.12/loader-12.0.12.jar',
    'forge-language.jar': 'https://maven.minecraftforge.net/net/minecraftforge/javafmllanguage/26.3-66.1.0/javafmllanguage-26.3-66.1.0.jar',
}
# Loom-only sources (Fabric API entry point and Yarn-named classes for the Gradle 1.21.11 build).
CORE_EXCLUDES = re.compile(r'^import (net\.minecraft|net\.fabricmc)\.', re.M)


def run(command, **kwargs):
    subprocess.run(list(map(str, command)), check=True, **kwargs)


def release(version):
    return tuple(int(part) for part in version.split('.'))


def fetch(url, file, offline):
    if file.exists():
        return
    if offline:
        raise SystemExit(f'Missing {file}; run once with network access')
    file.parent.mkdir(parents=True, exist_ok=True)
    temporary = file.with_suffix(file.suffix + '.part')
    with urllib.request.urlopen(url, timeout=300) as response, temporary.open('wb') as out:
        shutil.copyfileobj(response, out)
    temporary.replace(file)


def dependencies(offline):
    lock = json.loads((MC / 'dependencies.lock.json').read_text())
    for name, url in DEPENDENCIES.items():
        fetch(url, CACHE / name, offline)
        if hashlib.sha256((CACHE / name).read_bytes()).hexdigest() != lock[name]:
            raise SystemExit(f'Build dependency checksum mismatch: {name}')
    return [CACHE / name for name in DEPENDENCIES]


def server(version, offline):
    """The release's official server jar, its bundled libraries, and its vanilla data (extracted once)."""
    spec = VERSIONS[version]['server']
    cache = CACHE / 'versions' / version
    archive = cache / 'server.jar'
    fetch(spec['url'], archive, offline)
    if hashlib.sha1(archive.read_bytes()).hexdigest() != spec['sha1']:
        archive.unlink()
        raise SystemExit(f'Minecraft {version} server checksum mismatch')
    with zipfile.ZipFile(archive) as bundled:
        for name in bundled.namelist():
            if name.endswith('.jar') and not (cache / name).exists():
                bundled.extract(name, cache)
    jars = sorted(p for p in cache.rglob('*.jar') if p != archive)
    vanilla = cache / 'vanilla'
    if not (vanilla / 'data' / 'minecraft').exists():
        game = next(p for p in jars if p.parent.parent.name == 'versions')
        with zipfile.ZipFile(game) as jar:
            for name in jar.namelist():
                if name.startswith('data/minecraft/') and name.endswith('.json'):
                    jar.extract(name, vanilla)
    return jars, vanilla


def client(version, offline):
    """The release's official client jar (unobfuscated on 26.x), for the world-creation screen and client mixins."""
    spec = VERSIONS[version]['client']
    archive = CACHE / 'client' / version / 'client.jar'
    fetch(spec['url'], archive, offline)
    if hashlib.sha1(archive.read_bytes()).hexdigest() != spec['sha1']:
        archive.unlink()
        raise SystemExit(f'Minecraft {version} client checksum mismatch')
    return archive


def gradle_outputs():
    """Shaders (glslc), the model asset manifest and the bundled small model assets come from the Gradle build."""
    env = dict(os.environ, JAVA_HOME=os.environ.get('TD_GRADLE_JAVA_HOME', '/usr/lib/jvm/java-21-openjdk'))
    run([ROOT / 'gradlew', '-q', '--console=plain', 'compileShaders', 'generateModelAssetManifest'], cwd=ROOT, env=env)
    return ROOT / 'build/generated/shaders', ROOT / 'build/generated/model-assets'


def template(text, extra):
    releases = sorted(VERSIONS, key=release)
    values = {
        'version': VERSION,
        'minecraft_list': json.dumps(releases),
        'minecraft_ranges': ','.join(f'[{v}]' for v in releases),
        'java': str(min(VERSIONS[v]['java'] for v in releases)),
        **extra,
    }
    for key, value in values.items():
        text = text.replace('${' + key + '}', value)
    if '${' in text:
        raise SystemExit('unfilled template value in loader metadata')
    return text


# Adapter source packages under mc/src/java/<PACKAGE>/ and whether they need the client jar.
ADAPTER_PACKAGES = (('minecraft', False), ('mixin', False), ('client', True), ('mixin/client', True))


def adapter_sources(version, generated):
    """This release's adapter: base sources with its overlays applied, moved into its own package.

    Returns (common, client) source lists; client sources (the world-creation screen and its mixins) compile against
    the client jar and their mixins go in the config's client list."""
    spec = VERSIONS[version]
    namespace = spec['namespace']
    base = MC / 'src' / 'java'
    out = ([], [])
    for package, client_side in ADAPTER_PACKAGES:
        for original in sorted((base / PACKAGE / package).glob('*.java')):
            relative = original.relative_to(base)
            selected = original
            for overlay in spec['overlays']:
                override = MC / 'src/versions' / overlay / relative
                if override.exists():
                    selected = override
            if not selected.read_text().strip():
                continue  # an empty overlay file removes the class for this release
            text = (selected.read_text()
                    .replace('terraindiffusionmc.mc.minecraft', f'terraindiffusionmc.mc.{namespace}.minecraft')
                    .replace('terraindiffusionmc.mc.client', f'terraindiffusionmc.mc.{namespace}.client')
                    .replace('terraindiffusionmc.mc.mixin', f'terraindiffusionmc.mc.adapters.{namespace}')
                    .replace('__ADAPTER_NAMESPACE__', namespace))
            target_package = (f'adapters/{namespace}' + package[len('mixin'):] if package.startswith('mixin')
                              else f'{namespace}/{package}')
            destination = generated / namespace / PACKAGE / target_package / original.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(text)
            out[client_side].append(destination)
    return out


def pack_meta(version, spec):
    major, minor = spec['pack']
    if release(version) >= (1, 21, 9):
        return {'pack': {'description': 'Terrain Diffusion worldgen', 'min_format': [major, minor], 'max_format': [major, minor]}}
    return {'pack': {'description': 'Terrain Diffusion worldgen', 'pack_format': major}}


def build(offline=False, javac='javac'):
    deps = dependencies(offline)
    shaders, manifest = gradle_outputs()
    classes = BUILD / 'classes'
    generated = BUILD / 'generated'
    for directory in (classes, generated):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)

    newest = max(VERSIONS, key=release)
    newest_jars, _ = server(newest, offline)
    newest_cp = os.pathsep.join(map(str, newest_jars))

    # 1. The core: everything in src/main/java that does not touch Minecraft or Fabric. Java 17 for 1.17+.
    core = sorted(p for p in (ROOT / 'src/main/java').rglob('*.java') if not CORE_EXCLUDES.search(p.read_text()))
    run([javac, '--release', '17', '-proc:none', '-Xlint:-options', '-nowarn', '-cp', newest_cp, '-d', classes, *core])
    # 2. Loader glue without Minecraft types.
    shared = sorted((MC / 'src/java' / PACKAGE / 'bootstrap').glob('*.java')) + sorted((MC / 'src/java' / PACKAGE / 'loader').glob('*.java'))
    run([javac, '--release', '21', '-proc:none', '-cp', os.pathsep.join(map(str, [classes, *deps, *newest_jars])), '-d', classes, *shared])

    # 3. One adapter per release, against that release's own classes.
    mixin_config = json.loads((MC / 'src/resources/terrain-diffusion-vulkan.mixins.json').read_text())
    adapters = {}
    for version, spec in VERSIONS.items():
        jars, vanilla = server(version, offline)
        sources, client_sources = adapter_sources(version, generated)
        cp = os.pathsep.join(map(str, [classes, *jars, *deps]))
        run([javac, '--release', str(spec['java']), '-proc:none', '-nowarn', '-cp', cp, '-d', classes, *sources])
        # The client jar holds the common classes too; the server's bundled libraries cover its other dependencies.
        client_cp = os.pathsep.join(map(str, [classes, client(version, offline), *jars, *deps]))
        run([javac, '--release', str(spec['java']), '-proc:none', '-nowarn', '-cp', client_cp, '-d', classes,
             *client_sources])
        adapters[version] = {'namespace': spec['namespace'], 'mixins': mixin_config['mixins'],
                             'client': mixin_config.get('client', [])}
        pack = classes / 'terrain-diffusion-mc' / 'packs' / spec['namespace']
        files = datagen.generate(vanilla, ROOT / 'src/main/resources/data', spec['data'], pack)
        (pack / 'pack.mcmeta').write_text(json.dumps(pack_meta(version, spec), indent=2) + '\n')
        (pack / 'index.txt').write_text('\n'.join(files) + '\n')

    # 4. Resources: shared assets/config (worldgen data comes from the per-release packs), shaders, manifest.
    resources = ROOT / 'src/main/resources'
    for path in resources.rglob('*'):
        relative = path.relative_to(resources)
        if path.is_dir() or relative.parts[0] == 'data' or relative.name in ('fabric.mod.json', 'terrain-diffusion-mc.mixins.json'):
            continue
        (classes / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, classes / relative)
    shutil.copytree(shaders, classes, dirs_exist_ok=True)
    shutil.copytree(manifest, classes, dirs_exist_ok=True)  # manifest and bundled small model assets
    for path in (MC / 'src/resources').rglob('*'):
        if path.is_file() and path.name != 'manifest.mf':
            relative = path.relative_to(MC / 'src/resources')
            (classes / relative).parent.mkdir(parents=True, exist_ok=True)
            if relative.parts[0] == 'assets' and relative.parent.name == 'lang' and (classes / relative).exists():
                # Merge with the core's translations of the same language.
                merged = {**json.loads((classes / relative).read_text()), **json.loads(path.read_text())}
                (classes / relative).write_text(json.dumps(merged, indent=2, ensure_ascii=False) + '\n')
                continue
            (classes / relative).write_text(template(path.read_text(), {}))
    config = json.loads((classes / 'terrain-diffusion-vulkan.mixins.json').read_text())
    config.update({'package': 'com.github.xandergos.terraindiffusionmc.mc.adapters',
                   'plugin': 'com.github.xandergos.terraindiffusionmc.mc.bootstrap.VersionedMixins', 'mixins': [],
                   'client': []})
    (classes / 'terrain-diffusion-vulkan.mixins.json').write_text(json.dumps(config, indent=2) + '\n')
    (classes / 'terrain-diffusion-mc' / 'adapters.json').write_text(json.dumps(adapters, indent=2) + '\n')

    destination = ROOT / 'build' / 'libs' / JAR_NAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    archive(classes, destination, template((MC / 'src/resources/manifest.mf').read_text(), {}))
    print(destination)
    return destination


def archive(classes, destination, manifest):
    """A jar whose bytes depend only on its contents: sorted entries, one fixed timestamp."""
    stamp = (2026, 1, 1, 0, 0, 0)
    if destination.exists():
        destination.unlink()
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED) as jar:
        for name, data in [('META-INF/', None), ('META-INF/MANIFEST.MF', manifest.encode())]:
            entry = zipfile.ZipInfo(name, stamp)
            entry.compress_type = zipfile.ZIP_STORED if data is None else zipfile.ZIP_DEFLATED
            jar.writestr(entry, b'' if data is None else data)
        for path in sorted(p for p in classes.rglob('*') if p.is_file()):
            name = path.relative_to(classes).as_posix()
            if name == 'META-INF/MANIFEST.MF':
                continue
            entry = zipfile.ZipInfo(name, stamp)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o644 << 16
            jar.writestr(entry, path.read_bytes())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=['build'], nargs='?', default='build')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--javac', default=os.environ.get('JAVAC', 'javac'))
    args = parser.parse_args()
    build(args.offline, args.javac)
