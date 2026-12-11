#!/usr/bin/env python3
"""Launch a real 26.x client (no launcher) on a private headless X server and click through world creation.

The jar's test hook (-Dterraindiffusion.uitest=1, see mc/src/java/.../mc/client/UiTest.java) opens Create World,
picks Terrain Diffusion, presses Customize, sets non-default values, takes screenshots, creates the world and quits
once the player is in it. This script checks the integrated server logged those values and copies the screenshots.

  python3 mc/uitest.py [--versions 26.4] [--loaders fabric neoforge] [--display :77] [--shots DIR] [--skip-build]

Downloads (client jar, libraries, asset index, loader profile) go to mc/.cache and are checked against the hashes in
Mojang's metadata, versions.json and loaders.lock.json. Needs Xvfb (/usr/bin/Xvfb) and Mesa (llvmpipe is enough).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import urllib.request

import build
import verify

MC = build.MC
CACHE = build.CACHE
MANIFEST = 'https://piston-meta.mojang.com/mc/game/version_manifest_v2.json'
EXPECTED = 'scale=3 (10 m per block), continent_size=×1.50, climate_zone_size=×2.00, ocean_coverage=40%, ' \
           'temperature_offset=+5.0 °C, precipitation_scale=×0.60, elevation_guidance=×2.00, climate_guidance=×0.50, ' \
           'vertical_exaggeration=×1.00'


def get(url, file, sha1=None):
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(url, headers={'User-Agent': 'terrain-diffusion-uitest'})
        temporary = file.with_suffix(file.suffix + '.part')
        with urllib.request.urlopen(request, timeout=300) as response, temporary.open('wb') as out:
            shutil.copyfileobj(response, out)
        temporary.replace(file)
    if sha1 and hashlib.sha1(file.read_bytes()).hexdigest() != sha1:
        file.unlink()
        raise RuntimeError(f'checksum mismatch: {file}')
    return file


def allowed(rules):
    if not rules:
        return True
    verdict = False
    for rule in rules:
        os_rule = rule.get('os', {})
        if 'features' in rule or (os_rule.get('name') not in (None, 'linux')) or os_rule.get('arch'):
            continue
        verdict = rule['action'] == 'allow'
    return verdict


def vanilla(version):
    """Mojang's version JSON (its sha1 is in the manifest URL), libraries, client jar and asset index."""
    manifest = json.loads(get(MANIFEST, CACHE / 'client' / 'version_manifest_v2.json').read_text())
    entry = next((v for v in manifest['versions'] if v['id'] == version), None)
    if entry is None:  # cached manifest older than the release
        (CACHE / 'client' / 'version_manifest_v2.json').unlink()
        manifest = json.loads(get(MANIFEST, CACHE / 'client' / 'version_manifest_v2.json').read_text())
        entry = next(v for v in manifest['versions'] if v['id'] == version)
    meta = json.loads(get(entry['url'], CACHE / 'client' / version / f'{version}.json', entry['sha1']).read_text())
    jars = []
    for library in meta['libraries']:
        artifact = library.get('downloads', {}).get('artifact')
        if artifact and allowed(library.get('rules')):
            jars.append(get(artifact['url'], CACHE / 'libraries' / artifact['path'], artifact['sha1']))
    index = meta['assetIndex']
    objects = json.loads(get(index['url'], CACHE / 'assets' / 'indexes' / f"{index['id']}.json",
                             index['sha1']).read_text())['objects']
    # Everything but sounds (380 MB the test never plays; the game only warns about them).
    wanted = [o['hash'] for name, o in objects.items() if not name.startswith('minecraft/sounds/')]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda h: get(f'https://resources.download.minecraft.net/{h[:2]}/{h}',
                                    CACHE / 'assets' / 'objects' / h[:2] / h, h), wanted))
    return meta, jars, build.client(version, False)


def maven_path(name):
    group, artifact, version = name.split(':')[:3]
    return f"{group.replace('.', '/')}/{artifact}/{version}/{artifact}-{version}.jar"


def fabric(version, loader_version):
    """Fabric Loader's launcher profile: its libraries (with Fabric Meta's sha1s) and main class."""
    url = f'https://meta.fabricmc.net/v2/versions/loader/{version}/{loader_version}/profile/json'
    profile = json.loads(get(url, CACHE / 'client' / version / f'fabric-{loader_version}.json').read_text())
    jars = [get(lib['url'].rstrip('/') + '/' + maven_path(lib['name']), CACHE / 'libraries' / maven_path(lib['name']),
                lib.get('sha1')) for lib in profile['libraries']]
    return profile['mainClass'], profile['arguments'].get('jvm', []), jars


def neoforge(version, loader_version, java, root):
    """NeoForge's installer in client mode (once per game directory); returns main class, JVM and game args."""
    _, url = verify.loader_spec(version, 'neoforge')
    installer = CACHE / f'neoforge-{loader_version}-installer.jar'
    verify.download(url, installer, False, False)
    install = CACHE / 'client' / f'neoforge-{loader_version}'
    profile = install / 'versions' / f'neoforge-{loader_version}' / f'neoforge-{loader_version}.json'
    if not profile.exists():
        install.mkdir(parents=True, exist_ok=True)
        (install / 'launcher_profiles.json').write_text('{"profiles": {}}\n')
        # The installer wants the vanilla client jar and JSON where a launcher keeps them.
        vanilla_dir = install / 'versions' / version
        vanilla_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(CACHE / 'client' / version / f'{version}.json', vanilla_dir / f'{version}.json')
        shutil.copy2(build.client(version, False), vanilla_dir / f'{version}.jar')
        with (CACHE / f'neoforge-{loader_version}-client-install.log').open('w') as out:
            subprocess.run([java, '-jar', str(installer), '--install-client', str(install)], cwd=install,
                           stdout=out, stderr=subprocess.STDOUT, check=True)
    meta = json.loads(profile.read_text())
    libraries = install / 'libraries'
    jars = [libraries / lib['downloads']['artifact']['path'] for lib in meta['libraries']
            if lib.get('downloads', {}).get('artifact')]

    def expand(values):
        out = []
        for value in values:
            if isinstance(value, dict):
                continue
            out.append(value.replace('${library_directory}', str(libraries))
                       .replace('${classpath_separator}', os.pathsep).replace('${version_name}', meta['id']))
        return out
    return meta['mainClass'], expand(meta['arguments'].get('jvm', [])), expand(meta['arguments'].get('game', [])), jars


def run_client(version, loader, jar, args):
    root = MC / 'run' / 'client' / f'{version}-{loader}'
    shutil.rmtree(root, ignore_errors=True)
    (root / 'mods').mkdir(parents=True)
    shutil.copy2(jar, root / 'mods' / jar.name)
    for extra in args.extra_mods:
        shutil.copy2(extra, root / 'mods' / Path(extra).name)
    (root / 'config').mkdir()
    (root / 'config' / 'terrain-diffusion-vulkan.properties').write_text(
        f'inference.device={args.device}\nvalidate_model=false\n')
    (root / 'terrain-diffusion-vulkan-models').symlink_to(Path(args.models).resolve(), target_is_directory=True)
    (root / 'options.txt').write_text('onboardAccessibility:false\nnarrator:0\ntutorialStep:none\n'
                                      'renderDistance:2\nsimulationDistance:5\nsoundCategory_master:0.0\n')
    meta, libraries, client_jar = vanilla(version)
    loader_version = build.VERSIONS[version]['loaders'][loader]
    extra_game = []
    if loader == 'fabric':
        main, jvm, loader_jars = fabric(version, loader_version)
        classpath = [*loader_jars, *libraries, client_jar]
    elif loader == 'neoforge':
        main, jvm, extra_game, loader_jars = neoforge(version, loader_version, args.java, root)
        classpath = [*loader_jars, *libraries]  # NeoForge loads the (patched) game itself
    else:
        raise SystemExit(f'client runs are not set up for {loader}')
    seen, unique = set(), []
    for path in classpath:  # Fabric and Mojang both list ASM etc. (other versions); keep the loader's
        key = (path.parent.parent, path.name.replace(path.parent.name, ''))  # artifact and classifier, no version
        if key not in seen:
            seen.add(key)
            unique.append(path)
    command = [args.java, '-Xmx4G', '-Dterraindiffusion.uitest=1',
               f'-Dterraindiffusion.uitest.holdTicks={args.hold_ticks}', *jvm,
               '-cp', os.pathsep.join(map(str, unique)), main,
               '--username', 'UiTest', '--version', version, '--gameDir', str(root),
               '--assetsDir', str(CACHE / 'assets'), '--assetIndex', meta['assetIndex']['id'],
               '--uuid', '00000000000000000000000000000000', '--accessToken', '0', '--versionType', 'release',
               '--width', '1280', '--height', '720', *extra_game]
    env = {k: v for k, v in os.environ.items() if k not in ('DISPLAY', 'WAYLAND_DISPLAY')}
    env['DISPLAY'] = args.display
    log_path = build.ROOT / 'build' / 'mc' / 'reports' / f'client-{version}-{loader}.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with log_path.open('w') as log:
        process = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT)
        try:
            process.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    seconds = round(time.monotonic() - started, 1)
    output = log_path.read_text(errors='replace')
    settings = re.search(r'Terrain Diffusion world settings: ([^\r\n]+)', output)
    shots = Path(args.shots)
    shots.mkdir(parents=True, exist_ok=True)
    copied = []
    for shot in sorted((root / 'screenshots').glob('tdui-*.png')):
        target = shots / f'{version}-{loader}-{shot.name[5:]}'
        shutil.copy2(shot, target)
        copied.append(str(target))
    checks = {
        'client_mixins': 'TERRAIN_DIFFUSION_CLIENT_MIXINS' in output,
        'customize_active': 'TERRAIN_DIFFUSION_UITEST customize active=true' in output,
        'settings_logged': bool(settings) and settings[1].strip() == EXPECTED,
        'quit': 'TERRAIN_DIFFUSION_UITEST done' in output,
    }
    return {'version': version, 'loader': loader, 'seconds': seconds, 'checks': checks,
            'settings': settings[1] if settings else None, 'screenshots': copied, 'log': str(log_path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--versions', nargs='+', default=['26.4'], choices=list(build.VERSIONS))
    parser.add_argument('--loaders', nargs='+', default=['fabric'], choices=['fabric', 'neoforge'])
    parser.add_argument('--display', default=':77')
    parser.add_argument('--java', default=str(CACHE / 'jdk25' / 'bin' / 'java'))
    parser.add_argument('--javac', default=os.environ.get('JAVAC', 'javac'))
    parser.add_argument('--models', default=str(CACHE / 'models'))
    parser.add_argument('--device', default='auto')
    parser.add_argument('--shots', default=str(MC.parent / 'build' / 'mc' / 'ui-shots'))
    parser.add_argument('--timeout', type=int, default=240)
    parser.add_argument('--skip-build', action='store_true')
    parser.add_argument('--extra-mods', nargs='*', default=[], help='other mod jars to install alongside ours')
    parser.add_argument('--hold-ticks', type=int, default=0,
                        help='stay in the world this many ticks before quitting (screenshot in-world-held)')
    parser.add_argument('--jar', help='test this jar (e.g. the universal jar from mc/universal.py); implies --skip-build')
    args = parser.parse_args()
    jar = Path(args.jar).resolve() if args.jar else build.ROOT / 'build' / 'libs' / build.JAR_NAME
    if not args.skip_build and not args.jar:
        jar = build.build(False, args.javac)
    xvfb = None
    if not Path(f'/tmp/.X11-unix/X{args.display.lstrip(":")}').exists():
        xvfb = subprocess.Popen(['Xvfb', args.display, '-screen', '0', '1280x720x24', '-nolisten', 'tcp'],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1)
    failed = False
    try:
        for version in args.versions:
            for loader in args.loaders:
                result = run_client(version, loader, jar, args)
                ok = all(result['checks'].values())
                failed |= not ok
                print(('PASS' if ok else 'FAIL'), json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    finally:
        if xvfb:
            xvfb.terminate()
            xvfb.wait()
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
