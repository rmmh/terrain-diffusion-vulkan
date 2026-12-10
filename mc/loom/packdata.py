#!/usr/bin/env python3
"""Worldgen data pack for one obfuscated release (built by the Loom subprojects, see mc/loom/targets.json).

Gets the release's vanilla data (from its server jar, or from the vanilla data generator for releases whose jar has
no worldgen JSON), derives our data from it with mc/datagen.py and writes it with pack.mcmeta and index.txt.
1.17.1 (data format v1_17) has no worldgen data at all; its data comes from 1.18.2's (datagen.generate_v1_17).

  packdata.py <release> <java executable> <out dir (the pack root)>
"""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
import zipfile

LOOM = Path(__file__).resolve().parent
MC = LOOM.parent
ROOT = MC.parent
sys.path.insert(0, str(MC))
import datagen  # noqa: E402

CACHE = MC / '.cache' / 'loom'
TARGETS = json.loads((LOOM / 'targets.json').read_text())
MANIFEST = 'https://piston-meta.mojang.com/mc/game/version_manifest_v2.json'


def get_json(url):
    with urllib.request.urlopen(url, timeout=120) as response:
        return json.load(response)


def fetch(url, file):
    if file.exists():
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_suffix('.part')
    with urllib.request.urlopen(url, timeout=600) as response, part.open('wb') as out:
        shutil.copyfileobj(response, out)
    part.replace(file)


def server_jar(release):
    """The official server jar and the game jar inside it (1.18+ servers are bundlers)."""
    cache = CACHE / release
    archive = cache / 'server.jar'
    if not archive.exists():
        entry = next(v for v in get_json(MANIFEST)['versions'] if v['id'] == release)
        fetch(get_json(entry['url'])['downloads']['server']['url'], archive)
    game = cache / 'game.jar'
    if not game.exists():
        with zipfile.ZipFile(archive) as bundler:
            inner = [n for n in bundler.namelist() if n.startswith('META-INF/versions/') and n.endswith('.jar')]
            game.write_bytes(bundler.read(inner[0]) if inner else archive.read_bytes())
    return archive, game


def vanilla_data(release, java):
    """A directory holding data/minecraft/** for this release."""
    out = CACHE / release / 'vanilla'
    if (out / 'data' / 'minecraft' / 'worldgen' / 'noise_settings' / 'overworld.json').exists():
        return out
    archive, game = server_jar(release)
    with zipfile.ZipFile(game) as jar:
        names = [n for n in jar.namelist() if n.startswith('data/minecraft/') and n.endswith('.json')]
        if 'data/minecraft/worldgen/noise_settings/overworld.json' in names:
            for name in names:
                jar.extract(name, out)
            return out
    # Before 1.19.3 worldgen lived in code: the data generator's reports hold it as JSON.
    generated = CACHE / release / 'generated'
    shutil.rmtree(generated, ignore_errors=True)
    subprocess.run([java, '-DbundlerMainClass=net.minecraft.data.Main', '-jar', str(archive.resolve()),
                    '--server', '--reports', '--output', str(generated.resolve())],
                   cwd=CACHE / release, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    roots = [p.parent.parent.parent for p in generated.rglob('worldgen/noise_settings/overworld.json')]
    if not roots:
        raise SystemExit(f'{release}: the data generator wrote no worldgen/noise_settings/overworld.json')
    source = roots[0]  # .../<namespace dir>, holding minecraft/... or data/minecraft/...
    target = out / 'data' / 'minecraft'
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source / 'minecraft' if (source / 'minecraft').is_dir() else source, target, dirs_exist_ok=True)
    # Data the jar does have (tags, dimension types in some releases) fills the gaps.
    with zipfile.ZipFile(game) as jar:
        for name in names:
            if not (out / name).exists():
                jar.extract(name, out)
    return out


def synthesize_world_preset(vanilla):
    """Before 1.19 there are no world presets; datagen.generate() derives ours from vanilla's normal preset, so
    give it one built from the data generator's dimension reports. 1.18.2 ignores the resulting world_preset files
    (the adapter's WorldTypeMixin builds the world from server.properties level-type instead)."""
    preset = vanilla / 'data/minecraft/worldgen/world_preset/normal.json'
    dimensions = vanilla / 'data/minecraft/dimension'
    if preset.exists() or not dimensions.is_dir():
        return
    preset.parent.mkdir(parents=True, exist_ok=True)
    preset.write_text(json.dumps({'dimensions': {
        f'minecraft:{p.stem}': json.loads(p.read_text()) for p in sorted(dimensions.glob('*.json'))}}, indent=2))


def biome_names(release, java):
    """Biome names of a pre-1.18 release (its data generator reports only biomes; its server jar is not a bundler)."""
    reports = CACHE / release / 'generated' / 'reports' / 'biomes'
    if not reports.is_dir():
        archive, _ = server_jar(release)
        generated = CACHE / release / 'generated'
        shutil.rmtree(generated, ignore_errors=True)
        subprocess.run([java, '-cp', str(archive.resolve()), 'net.minecraft.data.Main', '--reports', '--output',
                        str(generated.resolve())], cwd=CACHE / release, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    return {p.stem for p in reports.glob('*.json')}


def pack_format(game):
    with zipfile.ZipFile(game) as jar:
        version = json.loads(jar.read('version.json'))
    pack = version['pack_version']
    if isinstance(pack, int):
        return pack, None
    return pack.get('data_major', pack.get('data')), pack.get('data_minor')


def main(release, java, out):
    spec = TARGETS[release]
    out = Path(out)
    shutil.rmtree(out, ignore_errors=True)
    if spec['data'] == 'v1_17':
        files = datagen.generate_v1_17(vanilla_data('1.18.2', java), biome_names(release, java), out)
    else:
        vanilla = vanilla_data(release, java)
        synthesize_world_preset(vanilla)
        files = datagen.generate(vanilla, ROOT / 'src/main/resources/data', spec['data'], out)
    major, minor = pack_format(server_jar(release)[1])
    if minor is not None:
        meta = {'description': 'Terrain Diffusion worldgen', 'min_format': [major, minor], 'max_format': [major, minor]}
    else:
        meta = {'description': 'Terrain Diffusion worldgen', 'pack_format': major}
    (out / 'pack.mcmeta').write_text(json.dumps({'pack': meta}, indent=2) + '\n')
    (out / 'index.txt').write_text('\n'.join(files) + '\n')


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
