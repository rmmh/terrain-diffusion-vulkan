#!/usr/bin/env python3
"""Run the per-release Loom jars (obfuscated 1.18.2 to 1.21.11) on disposable dedicated servers, one at a time.

Same checks as mc/verify.py, each run under a minute of wall time: this release's adapter selected, an inference
backend up, a land spawn found, a 64-chunk forceload completed, no ERROR lines, and the non-default world settings
from the test config logged at load and saved with the world. Loaders are installed once, outside
the timed run. Jars come from `./gradlew mcJars` (build/libs/terrain-diffusion-vulkan-<version>+<release>-<loader>.jar).

  python3 mc/loom/verify.py --accept-eula [--targets 1.21.11-fabric 1.20.1-forge] [--build] [--merged-fabric]

--merged-fabric runs every Fabric target on the one merged Fabric jar (`./gradlew mcFabricJar`, mc/loom/merge.py).

Loader installers and launchers run as code, so each must match its SHA-256 in mc/loom/loaders.lock.json
(--update-lock records new ones). Logs: build/mc/reports/loom-<release>-<loader>.log.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import urllib.request

LOOM = Path(__file__).resolve().parent
MC = LOOM.parent
ROOT = MC.parent
CACHE = MC / '.cache' / 'loom'
TARGETS = {k: v for k, v in json.loads((LOOM / 'targets.json').read_text()).items() if not k.startswith('_')}
LOCK = LOOM / 'loaders.lock.json'
PROPS = dict(line.split('=', 1) for line in (ROOT / 'gradle.properties').read_text().splitlines()
             if '=' in line and not line.lstrip().startswith('#'))
VERSION = PROPS['mod_version'].strip()
LIMIT_SECONDS = 55
# 1.20.1 and older print the chunk position where newer releases print the count.
MARKED = r'Marked (\d+|\[-?\d+, -?\d+\]) chunks'
JAVA = {17: '/usr/lib/jvm/java-17-openjdk/bin/java', 21: '/usr/lib/jvm/java-21-openjdk/bin/java'}
FABRIC_INSTALLER = '1.1.2'
# New-world settings for the test servers (config world.* keys): non-default, so loading and saving them is checked.
WORLD_SETTINGS = {'continent_size': '1.5', 'temperature_offset': '2.5'}
SETTINGS_LOGGED = r'Terrain Diffusion world settings: .*continent_size=\S1\.50.*temperature_offset=\+2\.5'


def release_key(release):
    return tuple(int(p) for p in release.split('.'))


def all_targets():
    return [f'{r}-{l}' for r in sorted(TARGETS, key=release_key, reverse=True) for l in TARGETS[r]['loaders']]


def checked(file, update_lock):
    lock = json.loads(LOCK.read_text()) if LOCK.exists() else {}
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    if file.name not in lock and update_lock:
        lock[file.name] = digest
        LOCK.write_text(json.dumps(dict(sorted(lock.items())), indent=2) + '\n')
    if lock.get(file.name) != digest:
        file.unlink()
        raise RuntimeError(f'{file.name} is not in {LOCK.name} or does not match it; '
                           'check the download and rerun with --update-lock to record it')


def download(url, file, update_lock):
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(url, headers={'User-Agent': 'terrain-diffusion-verify'})
        temporary = file.with_suffix(file.suffix + '.part')
        with urllib.request.urlopen(request, timeout=300) as response, temporary.open('wb') as out:
            shutil.copyfileobj(response, out)
        temporary.replace(file)
    checked(file, update_lock)


def prepare(release, loader, java, args):
    """A server directory for this release and loader (loader installed once), with a fresh world and our config."""
    version = TARGETS[release]['loaders'][loader]
    root = MC / 'run' / release / loader
    (root / 'mods').mkdir(parents=True, exist_ok=True)
    for stale in ('world', 'logs'):
        shutil.rmtree(root / stale, ignore_errors=True)
    if not (root / 'eula.txt').exists():
        if not args.accept_eula:
            raise RuntimeError('Minecraft requires EULA acceptance; pass --accept-eula for these disposable test servers')
        (root / 'eula.txt').write_text('eula=true\n')
    (root / 'server.properties').write_text(
        'online-mode=false\nserver-ip=127.0.0.1\nserver-port=0\nlevel-name=world\n'
        'level-type=terrain-diffusion-mc\\:terrain_diffusion\n'
        'view-distance=2\nsimulation-distance=2\nspawn-protection=0\nmax-tick-time=-1\n'
        'pause-when-empty-seconds=0\nsync-chunk-writes=false\nenable-query=false\nenable-rcon=false\n')
    (root / 'config').mkdir(exist_ok=True)
    (root / 'config' / 'terrain-diffusion-vulkan.properties').write_text(
        f'inference.device={args.device}\nvalidate_model=false\n'
        + ''.join(f'world.{k}={v}\n' for k, v in WORLD_SETTINGS.items()))
    models = root / 'terrain-diffusion-vulkan-models'
    if models.is_symlink() or models.exists():
        models.unlink() if models.is_symlink() else shutil.rmtree(models)
    models.symlink_to(Path(args.models).resolve(), target_is_directory=True)
    marker = root / '.loader-version'
    installed = marker.exists() and marker.read_text().strip() == version
    if loader == 'fabric':
        launcher = CACHE / f'fabric-server-{release}-{version}-{FABRIC_INSTALLER}.jar'
        download(f'https://meta.fabricmc.net/v2/versions/loader/{release}/{version}/{FABRIC_INSTALLER}/server/jar',
                 launcher, args.update_lock)
        if not installed:
            # Without an accepted EULA the launcher downloads its libraries and the game, then exits.
            eula = (root / 'eula.txt').read_text()
            (root / 'eula.txt').unlink()
            try:
                subprocess.run([java, '-jar', str(launcher), '--nogui'], cwd=root, stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, timeout=600, check=False)
            finally:
                (root / 'eula.txt').write_text(eula)
            marker.write_text(version + '\n')
        return root, ['-jar', str(launcher)]
    if loader == 'forge':
        url = f'https://maven.minecraftforge.net/net/minecraftforge/forge/{version}/forge-{version}-installer.jar'
        group = 'minecraftforge/forge'
    else:
        url = f'https://maven.neoforged.net/releases/net/neoforged/neoforge/{version}/neoforge-{version}-installer.jar'
        group = 'neoforged/neoforge'
    arguments = root / 'libraries' / 'net' / group / version / 'unix_args.txt'
    if not arguments.exists() or not installed:
        installer = CACHE / f'{loader}-{version}-installer.jar'
        download(url, installer, args.update_lock)
        with (CACHE / f'{loader}-{version}-install.log').open('w') as out:
            subprocess.run([java, '-jar', str(installer), '--installServer'], cwd=root,
                           stdout=out, stderr=subprocess.STDOUT, check=True)
        marker.write_text(version + '\n')
    return root, ['-Djline.terminal=none', '@' + str(arguments.relative_to(root))]


def merged_fabric_jar(release):
    """The newest-built merged Fabric jar (`+<first>-<last>-fabric`) whose release range covers this release."""
    libs = ROOT / 'build' / 'libs'
    pattern = re.compile(re.escape(f'terrain-diffusion-vulkan-{VERSION}+') + r'(\d[\d.]*)-(\d[\d.]*)-fabric\.jar$')
    candidates = []
    for jar in libs.glob(f'terrain-diffusion-vulkan-{VERSION}+*-fabric.jar'):
        m = pattern.match(jar.name)
        if m and release_key(m[1]) <= release_key(release) <= release_key(m[2]):
            candidates.append(jar)
    if not candidates:
        return libs / f'terrain-diffusion-vulkan-{VERSION}+<first>-<last>-fabric.jar'
    return max(candidates, key=lambda j: j.stat().st_mtime)


def verify(target, args, reports):
    release, loader = target.rsplit('-', 1)
    spec = TARGETS[release]
    java = args.java or JAVA[spec['java']]
    jar = ROOT / 'build' / 'libs' / f'terrain-diffusion-vulkan-{VERSION}+{release}-{loader}.jar'
    if loader == 'fabric' and args.merged_fabric:
        jar = merged_fabric_jar(release)
    if not jar.exists():
        raise RuntimeError(f'{jar} is missing; run ./gradlew mcJars mcFabricJar (or pass --build)')
    root, launch = prepare(release, loader, java, args)
    for stale in (root / 'mods').glob('terrain-diffusion-*.jar'):
        stale.unlink()
    shutil.copy2(jar, root / 'mods' / jar.name)
    log_path = reports / f'loom-{release}-{loader}.log'
    started = time.monotonic()
    deadline = started + LIMIT_SECONDS
    with log_path.open('w') as log:
        process = subprocess.Popen([java, '-Xmx4G', *launch, '--nogui'], cwd=root, stdin=subprocess.PIPE,
                                   stdout=log, stderr=subprocess.STDOUT, text=True)

        def wait_for(pattern):
            while time.monotonic() < deadline and process.poll() is None:
                text = log_path.read_text(errors='replace')
                if re.search(pattern, text):
                    return True
                if re.search(r'Exception in server tick loop|This crash report|Failed to start the minecraft server', text):
                    return False
                time.sleep(0.25)
            return False

        def send(command):
            process.stdin.write(command + '\n')
            process.stdin.flush()

        timings = {}
        ok = wait_for(r'Done \(')
        timings['ready'] = round(time.monotonic() - started, 1)
        if ok:
            t = time.monotonic()
            send('forceload add -1100 -1100 -973 -973')
            ok = wait_for(MARKED)
            timings['forceload_64_chunks'] = round(time.monotonic() - t, 1)
        try:
            send('stop')
        except (BrokenPipeError, OSError):
            pass
        try:
            process.wait(timeout=max(1, deadline + 3 - time.monotonic()))
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    seconds = round(time.monotonic() - started, 1)
    output = log_path.read_text(errors='replace')
    saved = root / 'world' / 'data' / 'terrain_diffusion_world_settings.dat'
    saved_text = gzip.decompress(saved.read_bytes()).decode('utf-8', 'replace') if saved.exists() else ''
    namespace = 'mc' + release.replace('.', '_') + {'fabric': '', 'forge': '_srg', 'neoforge': '_mojmap'}[loader]
    checks = {
        'adapter': f'TERRAIN_DIFFUSION_ADAPTER minecraft={release} namespace={namespace}' in output,
        'backend': 'Terrain diffusion inference backend:' in output,
        'spawn': 'found land spawn' in output,
        'chunks': bool(re.search(MARKED, output)),
        'settings_logged': bool(re.search(SETTINGS_LOGGED, output)),
        'settings_saved': '"continent_size":1.5' in saved_text and '"temperature_offset":2.5' in saved_text,
        'no_errors': not re.search(r'/ERROR\]|\[ERROR\]|Exception in server tick loop|Mixin apply.*failed', output),
        'time': seconds <= LIMIT_SECONDS + 5,
    }
    if not all(checks.values()):
        failed = [k for k, v in checks.items() if not v]
        raise RuntimeError(f'{target}: failed {failed} after {seconds}s; inspect {log_path}')
    backend = re.search(r'Terrain diffusion inference backend: ([^\r\n]+)', output)
    return {'target': target, 'jar': jar.name, 'loader_version': spec['loaders'][loader], 'java': java,
            'backend': backend[1] if backend else None, 'seconds': seconds, **timings,
            'log': str(log_path.relative_to(ROOT))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--accept-eula', action='store_true')
    parser.add_argument('--update-lock', action='store_true')
    parser.add_argument('--build', action='store_true', help='run ./gradlew mcJars for the chosen targets first')
    parser.add_argument('--java', help='java for the servers (default: 17 or 21 by release)')
    parser.add_argument('--models', default=str(MC / '.cache' / 'models'))
    parser.add_argument('--device', default='auto', help='inference.device for the test servers')
    parser.add_argument('--targets', nargs='+', choices=all_targets(), default=all_targets())
    parser.add_argument('--merged-fabric', action='store_true',
                        help='run the Fabric targets on the merged Fabric jar (./gradlew mcFabricJar)')
    args = parser.parse_args()
    if args.build:
        env = dict(os.environ, JAVA_HOME=os.environ.get('TD_GRADLE_JAVA_HOME', '/usr/lib/jvm/java-21-openjdk'))
        if args.merged_fabric:  # the merged jar needs every Fabric target
            selected = sorted(set(args.targets) | {t for t in all_targets() if t.endswith('-fabric')})
            tasks = ['mcJars', 'mcFabricJar']
        else:
            selected, tasks = args.targets, ['mcJars']
        subprocess.run([ROOT / 'gradlew', '--console=plain', f'-Pmc={",".join(selected)}', *tasks],
                       cwd=ROOT, env=env, check=True)
    reports = ROOT / 'build' / 'mc' / 'reports'
    reports.mkdir(parents=True, exist_ok=True)
    outcomes, errors = [], []
    for target in args.targets:  # one at a time: the servers share one GPU
        try:
            outcome = verify(target, args, reports)
            outcomes.append(outcome)
            print(f"PASS {target}: {outcome['seconds']}s (ready {outcome['ready']}s, "
                  f"64 chunks {outcome.get('forceload_64_chunks')}s) {outcome['backend']}", flush=True)
        except Exception as error:
            errors.append(str(error))
            print(f'FAIL {target}: {error}', flush=True)
    (reports / 'loom-verification.json').write_text(json.dumps({'results': outcomes, 'errors': errors}, indent=2) + '\n')
    if errors:
        raise SystemExit('\n'.join(errors))
    print(f'VERIFIED {len(outcomes)} target(s); report {reports / "loom-verification.json"}')


if __name__ == '__main__':
    main()
