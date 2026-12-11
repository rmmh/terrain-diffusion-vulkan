#!/usr/bin/env python3
"""One Terrain Diffusion jar for every supported (release, loader): build/libs/terrain-diffusion-vulkan-<v>-universal.jar.

Combines finished jars, each already in its runtime names:

* mc/build.py's 26.x universal jar (26.1-26.4; unobfuscated, so one adapter per release serves Fabric, Quilt, Forge
  and NeoForge);
* the merged Fabric jar (mc/loom/merge.py; 1.17.1-1.21.11, intermediary names, also Quilt);
* the Loom per-target jars for Forge 1.17.1 and 1.20.1 (SRG names) and NeoForge 1.21.1 (Mojang names).

Every adapter lives in its own namespace (`...mc.<ns>.*`, `...mc.adapters.<ns>.*`, `terrain-diffusion-mc/packs/<ns>/`),
so they are copied as they are. `adapters.json` maps each release to its adapter, or to a list of adapters with their
`mapping` when one release has several (1.17.1 and 1.20.1: intermediary + srg; 1.21.1: intermediary + mojang);
VersionedMixins picks by the running loader. The Minecraft-free core and the loader glue (VersionedMixins, the
@Mod classes) are taken once, from the Java 17 builds, so the jar loads on Java 17 (1.17.1-1.20.4). Loader metadata is
written once per loader, covering all of its releases.

  python3 mc/universal.py [--skip-build] [--javac /usr/lib/jvm/java-27-openjdk/bin/javac]

Without --skip-build it first runs `mc/build.py build` and `./gradlew mcJars mcFabricJar`.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import zipfile

MC = Path(__file__).resolve().parent
ROOT = MC.parent
LIBS = ROOT / 'build' / 'libs'
PROPS = dict(line.split('=', 1) for line in (ROOT / 'gradle.properties').read_text().splitlines()
             if '=' in line and not line.lstrip().startswith('#'))
VERSION = PROPS['mod_version'].strip()
BASE = f'terrain-diffusion-vulkan-{VERSION}'
OUT = LIBS / f'{BASE}-universal.jar'
ADAPTERS = 'terrain-diffusion-mc/adapters.json'
MIXINS = 'terrain-diffusion-vulkan.mixins.json'
PKG = 'com/github/xandergos/terraindiffusionmc/mc/'
NAMESPACED = re.compile(r'^(?:' + re.escape(PKG) + r'(?:adapters/)?|terrain-diffusion-mc/packs/)(mc[0-9a-z_]+)/')
# Written here from the inputs, not copied.
METADATA = {'fabric.mod.json', 'quilt.mod.json', 'META-INF/mods.toml', 'META-INF/neoforge.mods.toml',
            'META-INF/MANIFEST.MF', MIXINS, ADAPTERS, 'pack.mcmeta'}
# Classes that may target a newer Java than 17: loaded only where that Java is required anyway.
NEWER_JAVA_OK = {PKG + 'loader/NeoForgeEntry.class'}  # NeoForge 1.21.1+: Java 21
# Lowest Forge FML (javafml) and NeoForge FML major versions: Forge 1.17.1 is 37, NeoForge 1.21.1 ships FML 4.
FORGE_LOADER = '[37,)'
NEOFORGE_LOADER = '[4,)'
# Root pack.mcmeta for Forge's mod-file resource pack: 1.17.1 reads pack_format (7); Forge 1.18-1.20.4 prefers its
# forge:* keys (1.20.1: 15); 26.x ignores the file's format for mod packs. See mc/README.md.
PACK_MCMETA = {'pack': {'description': 'Terrain Diffusion', 'pack_format': 7,
                        'forge:resource_pack_format': 15, 'forge:data_pack_format': 15}}


def release_key(release):
    return tuple(int(p) for p in release.split('.'))


def inputs():
    fabric = sorted(LIBS.glob(f'{BASE}+*-*-fabric.jar'), key=lambda p: p.stat().st_mtime)
    fabric = [p for p in fabric if re.fullmatch(re.escape(BASE) + r'\+\d[\d.]*-\d[\d.]*-fabric\.jar', p.name)]
    if not fabric:
        raise SystemExit('no merged Fabric jar; run ./gradlew mcFabricJar')
    # Shared classes come from the first input that has them: Java 17 builds first.
    return [LIBS / f'{BASE}+1.17.1-forge.jar', fabric[-1], LIBS / f'{BASE}+1.20.1-forge.jar',
            LIBS / f'{BASE}+1.21.1-neoforge.jar', LIBS / f'{BASE}+mc26-universal.jar']


def read(path):
    if not path.exists():
        raise SystemExit(f'missing input {path}')
    with zipfile.ZipFile(path) as z:
        return {i.filename: z.read(i) for i in z.infolist() if not i.is_dir()}


def class_major(data):
    return int.from_bytes(data[6:8], 'big')


# ---------------------------------------------------------------------------------------------------------------------
# Deduplication: adapters that are the same code in different namespaces, and pack files repeated across releases.

def _utf8_entries(data):
    """Yields (start, end) byte ranges of the class file's CONSTANT_Utf8 strings (after their length field)."""
    count, pos, i = int.from_bytes(data[8:10], 'big'), 10, 1
    sizes = {3: 4, 4: 4, 5: 8, 6: 8, 7: 2, 8: 2, 9: 4, 10: 4, 11: 4, 12: 4, 15: 3, 16: 2, 17: 4, 18: 4, 19: 2, 20: 2}
    while i < count:
        tag = data[pos]
        if tag == 1:
            n = int.from_bytes(data[pos + 1:pos + 3], 'big')
            yield pos + 3, pos + 3 + n
            pos += 3 + n
        else:
            pos += 1 + sizes[tag]
        if tag in (5, 6):
            i += 1  # longs and doubles take two slots
        i += 1


def _normalized(name, data, ns):
    """The entry with its namespace replaced by a placeholder: class constant-pool strings, or any other text."""
    pattern = re.compile(rb'(?<=[./])' + re.escape(ns.encode()) + rb'(?=[./])')
    if not name.endswith('.class'):
        return pattern.sub(b'@NS@', data)
    out, last = bytearray(), 0
    for start, end in _utf8_entries(data):
        text = pattern.sub(b'@NS@', data[start:end])
        out += data[last:start - 2] + len(text).to_bytes(2, 'big') + text
        last = end
    return bytes(out + data[last:])


def _namespace_files(merged, ns):
    prefixes = (PKG + ns + '/', PKG + 'adapters/' + ns + '/', 'terrain-diffusion-mc/packs/' + ns + '/')
    return {n: n.replace('/' + ns + '/', '/@NS@/') for n in merged if n.startswith(prefixes)}


def share_identical_adapters(merged, adapters):
    """
    Adapters whose classes and packs are identical apart from their namespace (26.1, 26.1.1 and 26.1.2, say) keep
    only the first: the others' adapters.json entries point at it.
    """
    entries = [a for v in adapters.values() for a in (v if isinstance(v, list) else [v])]
    kept, alias = {}, {}
    for a in entries:
        ns = a['namespace']
        if ns in alias or ns in kept.values():
            continue
        files = _namespace_files(merged, ns)
        key = (a.get('mapping'), tuple(a.get('mixins', [])), tuple(a.get('client', [])),
               tuple(sorted((rel, hashlib.sha1(_normalized(n, merged[n], ns)).hexdigest()) for n, rel in files.items())))
        if key in kept:
            alias[ns] = kept[key]
            for n in files:
                del merged[n]
        else:
            kept[key] = ns
    for a in entries:
        if a['namespace'] in alias:
            a['namespace'] = alias[a['namespace']]
    return alias


def share_pack_files(merged):
    """Stores pack files that several adapters carry once, under packs/shared/, with index.txt lines pointing there."""
    packs = 'terrain-diffusion-mc/packs/'
    indexed = set()  # only files the index lists can be redirected; root files (pack.mcmeta) stay put
    for n in [n for n in merged if n.startswith(packs) and n.endswith('/index.txt')]:
        root = n[:-len('index.txt')]
        indexed.update(root + line.strip() for line in merged[n].decode().splitlines() if line.strip())
    by_hash = {}
    for n in indexed:
        if n in merged:
            by_hash.setdefault(hashlib.sha1(merged[n]).hexdigest(), []).append(n)
    moved = {}
    for digest, names in by_hash.items():
        if len(names) < 2:
            continue
        stored = 'shared/' + digest[:16] + Path(names[0]).suffix
        merged[packs + stored] = merged[names[0]]
        for n in names:
            moved[n] = stored
            del merged[n]
    for n in [n for n in merged if n.startswith(packs) and n.endswith('/index.txt')]:
        ns_root = n[:-len('index.txt')]
        lines = []
        for line in merged[n].decode().splitlines():
            path = line.strip()
            if path and '\t' not in path and ns_root + path in moved:
                line = path + '\t' + moved[ns_root + path]
            lines.append(line)
        merged[n] = ('\n'.join(lines) + '\n').encode()
    return len(moved), len({v for v in moved.values()})


def assemble():
    jars = [(p, read(p)) for p in inputs()]
    merged, owner = {}, {}
    per_release = {}
    lang = {}
    loaders_of = {}  # release -> set of loaders
    for path, entries in jars:
        adapters = json.loads(entries[ADAPTERS])
        own = set()
        for release, adapter in adapters.items():
            for a in adapter if isinstance(adapter, list) else [adapter]:
                own.add(a['namespace'])
                per_release.setdefault(release, []).append(a)
                if 'loader' in a:
                    loaders_of.setdefault(release, set()).add(a['loader'])
                else:  # 26.x: every loader
                    loaders_of.setdefault(release, set()).update({'fabric', 'forge', 'neoforge'})
        for name, data in entries.items():
            m = NAMESPACED.match(name)
            if m:
                if m[1] not in own:
                    raise SystemExit(f'{path.name}: {name} is in namespace {m[1]}, not its own {sorted(own)}')
                if name in merged and merged[name] != data and owner[name] != path:
                    raise SystemExit(f'{name} is in both {owner[name].name} and {path.name}')
                merged[name], owner[name] = data, path
                continue
            if name in METADATA:
                continue
            if re.fullmatch(r'assets/[^/]+/lang/[^/]+\.json', name):
                table = lang.setdefault(name, {})
                for k, v in json.loads(data).items():
                    table.setdefault(k, v)  # the first (Java 17) input wins; later inputs add missing keys
                continue
            if name not in merged:
                if name.endswith('.class') and class_major(data) > 61 and name not in NEWER_JAVA_OK:
                    raise SystemExit(f'{path.name}: shared class {name} targets Java {class_major(data) - 44}')
                merged[name], owner[name] = data, path
            elif not name.endswith('.class') and merged[name] != data:
                raise SystemExit(f'{name} differs between {owner[name].name} and {path.name}')
    for name, table in lang.items():
        merged[name] = (json.dumps(table, indent=2, ensure_ascii=False) + '\n').encode()

    releases = sorted(per_release, key=release_key)
    adapters = {r: per_release[r][0] if len(per_release[r]) == 1 else per_release[r] for r in releases}
    shared = share_identical_adapters(merged, adapters)
    copies, stored = share_pack_files(merged)
    print(f'shared adapters: {shared or "none"}; pack files: {copies} copies stored as {stored}')
    merged[ADAPTERS] = (json.dumps(adapters, indent=2) + '\n').encode()
    by_loader = {l: [r for r in releases if l in loaders_of[r]] for l in ('fabric', 'forge', 'neoforge')}

    u26 = dict(jars)[inputs()[-1]]
    fabric = json.loads(u26['fabric.mod.json'])
    fabric['depends'] = {**fabric['depends'], 'minecraft': by_loader['fabric'], 'java': '>=17'}
    merged['fabric.mod.json'] = (json.dumps(fabric, indent=2) + '\n').encode()
    quilt = json.loads(u26['quilt.mod.json'])
    for dep in quilt['quilt_loader']['depends']:
        if dep['id'] == 'minecraft':
            dep['versions'] = by_loader['fabric']
        elif dep['id'] == 'java':
            dep['versions'] = '>=17'
    merged['quilt.mod.json'] = (json.dumps(quilt, indent=2) + '\n').encode()

    def toml(name, loader_version, loader):
        text = u26[name].decode()
        ranges = ','.join(f'[{r}]' for r in by_loader[loader])
        text = re.sub(r'(?m)^loaderVersion=.*$', f'loaderVersion="{loader_version}"', text)
        text = re.sub(r'(?m)^versionRange=.*$', f'versionRange="{ranges}"', text)
        return text.encode()
    merged['META-INF/mods.toml'] = toml('META-INF/mods.toml', FORGE_LOADER, 'forge')
    merged['META-INF/neoforge.mods.toml'] = toml('META-INF/neoforge.mods.toml', NEOFORGE_LOADER, 'neoforge')
    merged['META-INF/MANIFEST.MF'] = u26['META-INF/MANIFEST.MF']
    config = json.loads(u26[MIXINS])
    # Forge 1.17.1 ships Mixin 0.8.4; the oldest Java is 17.
    config.update({'minVersion': '0.8.4', 'compatibilityLevel': 'JAVA_17'})
    merged[MIXINS] = (json.dumps(config, indent=2) + '\n').encode()
    merged['pack.mcmeta'] = (json.dumps(PACK_MCMETA, indent=2) + '\n').encode()

    tmp = OUT.with_suffix('.jar.part')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in sorted(merged, key=lambda n: (n != 'META-INF/MANIFEST.MF', n)):
            info = zipfile.ZipInfo(name, date_time=(1980, 2, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, merged[name], compresslevel=9)
    tmp.replace(OUT)
    namespaces = len({a['namespace'] for v in adapters.values() for a in (v if isinstance(v, list) else [v])})
    print(f'{OUT}: {OUT.stat().st_size} bytes, {namespaces} adapters for {len(adapters)} releases')
    for loader, rs in by_loader.items():
        print(f'  {loader}: {", ".join(rs)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--skip-build', action='store_true', help='assemble the existing input jars only')
    parser.add_argument('--javac', default=os.environ.get('JAVAC', '/usr/lib/jvm/java-27-openjdk/bin/javac'))
    args = parser.parse_args()
    if not args.skip_build:
        subprocess.run(['python3', str(MC / 'build.py'), 'build', '--javac', args.javac], cwd=ROOT, check=True)
        env = dict(os.environ, JAVA_HOME=os.environ.get('TD_GRADLE_JAVA_HOME', '/usr/lib/jvm/java-21-openjdk'))
        subprocess.run([str(ROOT / 'gradlew'), '--console=plain', 'mcJars', 'mcFabricJar'], cwd=ROOT, env=env,
                       check=True)
    assemble()


if __name__ == '__main__':
    main()
