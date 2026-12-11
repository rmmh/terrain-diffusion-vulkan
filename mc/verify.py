#!/usr/bin/env python3
"""Run the universal jar on disposable dedicated servers, one per (release, loader), each in under a minute.

Each run makes a fresh Terrain Diffusion world, checks that this release's adapter and an inference backend were
selected, that a land spawn was found, and that a block of chunks generates; then stops the server.

  python3 mc/verify.py --accept-eula [--versions 26.4] [--loaders fabric] [--models DIR] [--skip-build]

Models are not downloaded per server: --models names a directory holding the model files (the
terrain-diffusion-vulkan-models folder of an installed game, by default mc/.cache/models), which each server links.
Loader installers run as code, so each must match its SHA-256 in loaders.lock.json (--update-lock records new ones).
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
import threading
import time
import urllib.request
import zipfile

import build

MC = Path(__file__).resolve().parent
VERSIONS = build.VERSIONS
LOADERS = ('fabric', 'quilt', 'forge', 'neoforge')
LOCK = MC / 'loaders.lock.json'
LIMIT_SECONDS = 55
_lock_mutex = threading.Lock()


def loader_spec(minecraft, name):
    version = VERSIONS[minecraft]['loaders'][name]
    if name == 'fabric':
        url = f'https://meta.fabricmc.net/v2/versions/loader/{minecraft}/{version}/1.1.2/server/jar'
    elif name == 'quilt':
        url = 'https://maven.quiltmc.org/repository/release/org/quiltmc/quilt-installer/0.15.1/quilt-installer-0.15.1.jar'
    elif name == 'forge':
        url = f'https://maven.minecraftforge.net/net/minecraftforge/forge/{version}/forge-{version}-installer.jar'
    else:
        url = f'https://maven.neoforged.net/releases/net/neoforged/neoforge/{version}/neoforge-{version}-installer.jar'
    return version, url


def checked(file, update_lock):
    with _lock_mutex:
        lock = json.loads(LOCK.read_text()) if LOCK.exists() else {}
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        if file.name not in lock and update_lock:
            lock[file.name] = digest
            LOCK.write_text(json.dumps(dict(sorted(lock.items())), indent=2) + '\n')
        if lock.get(file.name) != digest:
            file.unlink()
            raise RuntimeError(f'{file.name} is not in {LOCK.name} or does not match it; '
                               'check the download and rerun with --update-lock to record it')


def download(url, file, offline, update_lock):
    if not file.exists():
        if offline:
            raise RuntimeError(f'Missing {file}; fetch once with network access')
        request = urllib.request.Request(url, headers={'User-Agent': 'terrain-diffusion-verify'})
        temporary = file.with_suffix(file.suffix + '.part')
        with urllib.request.urlopen(request, timeout=300) as response, temporary.open('wb') as out:
            shutil.copyfileobj(response, out)
        temporary.replace(file)
    checked(file, update_lock)


def prepare(minecraft, name, args):
    """A server directory for this release and loader (installed once), with a fresh world and our config."""
    version, url = loader_spec(minecraft, name)
    root = MC / 'run' / minecraft / name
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
        'pause-when-empty-seconds=0\nsync-chunk-writes=false\n')
    (root / 'config').mkdir(exist_ok=True)
    (root / 'config' / 'terrain-diffusion-vulkan.properties').write_text(
        f'inference.device={args.device}\nvalidate_model=false\n')
    models = root / 'terrain-diffusion-vulkan-models'
    if models.is_symlink() or models.exists():
        models.unlink() if models.is_symlink() else shutil.rmtree(models)
    models.symlink_to(Path(args.models).resolve(), target_is_directory=True)
    # The official server jar is already cached by the build; loaders that want it in place get a copy.
    cached_server = build.CACHE / 'versions' / minecraft / 'server.jar'
    if name == 'fabric':
        launcher = build.CACHE / f'fabric-server-{minecraft}-{version}.jar'
        download(url, launcher, args.offline, args.update_lock)
        if cached_server.exists() and not (root / 'server.jar').exists():
            shutil.copy2(cached_server, root / 'server.jar')
        installed = root / '.loader-version'
        if not installed.exists() or installed.read_text().strip() != version:
            # One-time install outside the timed run: without an accepted EULA the launcher downloads its
            # libraries and the game, then exits at the EULA check.
            eula = (root / 'eula.txt').read_text()
            (root / 'eula.txt').unlink()
            try:
                subprocess.run([args.java, '-jar', str(launcher), '--nogui'], cwd=root, stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, timeout=600, check=False)
            finally:
                (root / 'eula.txt').write_text(eula)
            installed.write_text(version + '\n')
        return root, ['-jar', str(launcher)]
    if name == 'quilt':
        launcher = root / 'quilt-server-launch.jar'
        marker = root / '.loader-version'
        if not launcher.exists() or not marker.exists() or marker.read_text().strip() != version:
            installer = build.CACHE / 'quilt-installer-0.15.1.jar'
            download(url, installer, args.offline, args.update_lock)
            subprocess.run([args.java, '-jar', str(installer), 'install', 'server', minecraft, version,
                            f'--install-dir={root}', '--download-server'], check=True)
            marker.write_text(version + '\n')
        return root, ['-jar', str(launcher)]
    group = 'minecraftforge/forge' if name == 'forge' else 'neoforged/neoforge'
    arguments = root / 'libraries' / 'net' / group / version / 'unix_args.txt'
    if not arguments.exists():
        installer = build.CACHE / f'{name}-{version}-installer.jar'
        download(url, installer, args.offline, args.update_lock)
        with (build.CACHE / f'{name}-{version}-install.log').open('w') as out:
            subprocess.run([args.java, '-jar', str(installer), '--installServer'], cwd=root,
                           stdout=out, stderr=subprocess.STDOUT, check=True)
    return root, ['-Djline.terminal=none', '@' + str(arguments.relative_to(root))]



def forceload_command(log_text):
    """`forceload add` for the 2x2 chunks centred on the spawn our SpawnSelector logged (else on 0, 0)."""
    spawns = re.findall(r'SpawnSelector: spawn at Spawn\[x=(-?\d+), y=-?\d+, z=(-?\d+)', log_text)
    x, z = map(int, spawns[-1]) if spawns else (0, 0)
    # The chunk-aligned corner nearest to (x - 8, z - 8): the spawn lies within the middle 16 blocks of the square.
    x0, z0 = ((x - 8) >> 4) << 4, ((z - 8) >> 4) << 4
    return f'forceload add {x0} {z0} {x0 + 31} {z0 + 31}'

def expected_namespace(minecraft, jar):
    """The adapter this release should select: from the jar's adapters.json (the universal jar shares one adapter
    between releases whose code is identical), else the one build.py made for it."""
    try:
        with zipfile.ZipFile(jar) as z:
            entry = json.loads(z.read('terrain-diffusion-mc/adapters.json')).get(minecraft)
    except (OSError, KeyError, zipfile.BadZipFile, json.JSONDecodeError):
        entry = None
    for a in entry if isinstance(entry, list) else [entry] if entry else []:
        if 'mapping' not in a or a.get('mapping') == 'mojang':  # 26.x runs Mojang names on every loader
            return a['namespace']
    return VERSIONS[minecraft]['namespace']


def verify(minecraft, name, jar, args, reports):
    root, launch = prepare(minecraft, name, args)
    for stale in (root / 'mods').glob('*.jar'):  # only our jar is ever installed; clear copies under any name
        stale.unlink()
    shutil.copy2(jar, root / 'mods' / jar.name)
    log_path = reports / f'{minecraft}-{name}.log'
    started = time.monotonic()
    deadline = started + LIMIT_SECONDS
    with log_path.open('w') as log:
        process = subprocess.Popen([args.java, '-Xmx4G', *launch, '--nogui'], cwd=root, stdin=subprocess.PIPE,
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
            send(forceload_command(log_path.read_text(errors='replace')))
            ok = wait_for(r'Marked (\d+|\[-?\d+, -?\d+\]) chunks')
            timings['forceload_4_chunks'] = round(time.monotonic() - t, 1)
        try:
            send('stop')
        except (BrokenPipeError, OSError):
            pass
        try:
            process.wait(timeout=max(1, deadline + 4 - time.monotonic()))
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    output = log_path.read_text(errors='replace')
    namespace = expected_namespace(minecraft, jar)
    checks = {
        'adapter': f'TERRAIN_DIFFUSION_ADAPTER minecraft={minecraft} namespace={namespace}' in output,
        'backend': 'Terrain diffusion inference backend:' in output,
        'spawn': 'SpawnSelector: spawn at' in output and '(fallback' not in output,
        'chunks': bool(re.search(r'Marked (\d+|\[-?\d+, -?\d+\]) chunks', output)),
        'no_errors': not re.search(r'^\S*\s*\[[^\]]*/ERROR\]|Exception in server tick loop|Mixin apply.*failed', output, re.M),
    }
    seconds = round(time.monotonic() - started, 1)
    if not all(checks.values()) or seconds > LIMIT_SECONDS + 5:
        failed = [k for k, v in checks.items() if not v]
        raise RuntimeError(f'{minecraft}/{name}: failed {failed} after {seconds}s; inspect {log_path}')
    backend = re.search(r'Terrain diffusion inference backend: ([^\r\n]+)', output)
    return {'minecraft': minecraft, 'loader': name, 'loader_version': loader_spec(minecraft, name)[0],
            'backend': backend[1] if backend else None, 'seconds': seconds, **timings,
            'log': str(log_path.relative_to(build.ROOT))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--accept-eula', action='store_true')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--update-lock', action='store_true')
    parser.add_argument('--skip-build', action='store_true')
    parser.add_argument('--java', default=str(build.CACHE / 'jdk25' / 'bin' / 'java'))
    parser.add_argument('--javac', default=os.environ.get('JAVAC', 'javac'))
    parser.add_argument('--models', default=str(build.CACHE / 'models'))
    parser.add_argument('--device', default='auto', help='inference.device for the test servers')
    parser.add_argument('--versions', nargs='+', choices=list(VERSIONS), default=[max(VERSIONS, key=build.release)])
    parser.add_argument('--loaders', nargs='+', choices=list(LOADERS), default=['fabric'])
    parser.add_argument('--all', action='store_true', help='every release with every loader it lists')
    parser.add_argument('--jobs', type=int, default=4,
                        help='servers at once (default 4; each has its own directory and port 0; they share one GPU)')
    parser.add_argument('--jar', help='test this jar (e.g. the all-release universal jar from mc/universal.py); '
                                      'implies --skip-build')
    args = parser.parse_args()
    jar = Path(args.jar).resolve() if args.jar else build.ROOT / 'build' / 'libs' / build.JAR_NAME
    if not args.skip_build and not args.jar:
        jar = build.build(args.offline, args.javac)
    reports = build.ROOT / 'build' / 'mc' / 'reports'
    reports.mkdir(parents=True, exist_ok=True)
    combos = [(v, l) for v in (VERSIONS if args.all else args.versions)
              for l in (VERSIONS[v]['loaders'] if args.all else args.loaders) if l in VERSIONS[v]['loaders']]
    # Loaders install (and download) once, one at a time, before any timed run; the first server then runs alone so
    # one-time work shared by all of them (model caches) is done before servers run side by side.
    for v, l in combos:
        prepare(v, l, args)

    def run(combo):
        try:
            return combo, verify(*combo, jar, args, reports), None
        except Exception as error:
            return combo, None, error

    results = [run(combos[0])] if combos else []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        results += list(pool.map(run, combos[1:]))  # in order; each combination logs to its own file
    outcomes, errors = [], []
    for (v, l), outcome, error in results:
        if error is None:
            outcomes.append(outcome)
            print(f"PASS {v}/{l}: {outcome['seconds']}s (ready {outcome['ready']}s, "
                  f"4 chunks {outcome.get('forceload_4_chunks')}s) {outcome['backend']}", flush=True)
        else:
            errors.append(str(error))
            print(f'FAIL {v}/{l}: {error}', flush=True)
    report = {'jar': jar.name, 'jar_sha256': hashlib.sha256(jar.read_bytes()).hexdigest(),
              'results': sorted(outcomes, key=lambda o: (build.release(o['minecraft']), o['loader'])), 'errors': errors}
    (reports / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    if errors or not combos:
        raise SystemExit('\n'.join(errors) or 'nothing to verify')
    print(f'VERIFIED {jar.name}: {len(outcomes)} combination(s); report {reports / "verification.json"}')


if __name__ == '__main__':
    main()
