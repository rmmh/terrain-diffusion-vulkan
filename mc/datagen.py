#!/usr/bin/env python3
"""Derive the mod's worldgen data for one Minecraft release from that release's own vanilla data.

The goal is vanilla gameplay on Terrain Diffusion's terrain. Every file is a small, explicit edit of the matching
vanilla file, so it follows each release's data format:

- noise_settings: vanilla's overworld settings with only the terrain *shape* (overworld/sloped_cheese,
  overworld/depth, the preliminary/chunk surface level) and the *climate* the biome source reads (continents,
  erosion, temperature, vegetation) replaced by Terrain Diffusion. Vanilla's multi-noise biome source then picks
  every vanilla biome (cave biomes included) from our terrain and climate, and vanilla surface rules, caves,
  aquifers, ore veins, features and structures all apply. Weirdness stays vanilla noise, kept away from the
  river-valley band. The world is taller than vanilla's, so vanilla's top-of-world fade moves up to the new ceiling.
- dimension types: vanilla's overworld type with the taller height for each world scale.
- world preset: vanilla's normal preset with the overworld's noise settings and dimension type swapped.

Usage: datagen.py <vanilla data dir (containing data/minecraft)> <template data dir> <format> <out dir>
"""
import copy
import json
import re
import sys
from pathlib import Path

NS = 'terrain-diffusion-mc'
OURS = f'{NS}:terrain_diffusion'
MIN_Y, NOISE_HEIGHT = -64, 2032
# Dimension heights per world scale (matching HeightConverter: 10 km of relief at the scale's resolution).
SCALE_HEIGHTS = {1: 464, 2: 800, 3: 1136, 4: 1472, 5: 1808, 6: 2032}
DEFAULT_SCALE = 2
# Units: vanilla's depth falls by 3 over 384 blocks (1/128 per block); sloped_cheese is about 4 x depth x factor,
# so 1/8 per block puts the start of vanilla's deep caves (sloped_cheese >= 1.5625) about 12 blocks underground.
SLOPED_CHEESE_SCALE = 1 / 8
DEPTH_SCALE = 1 / 128


def density(scale):
    return {'type': OURS, 'scale': scale}


def ours(output, scale=1.0):
    node = {'type': OURS, 'output': output}
    if scale != 1.0:
        node['scale'] = scale
    return node


HEIGHT = ours('height')
# Vanilla functions replaced by Terrain Diffusion: the terrain shape, and the climate parameters vanilla's
# multi-noise biome source reads, so biomes follow the generated terrain and the model's climate.
REPLACE = {
    'minecraft:overworld/sloped_cheese': density(SLOPED_CHEESE_SCALE),
    'minecraft:overworld/depth': density(DEPTH_SCALE),
    'minecraft:overworld/preliminary_surface_level': HEIGHT,
    'minecraft:overworld/continents': ours('continents'),
    'minecraft:overworld/erosion': ours('erosion'),
    'minecraft:overworld/temperature': ours('temperature'),
    'minecraft:overworld/vegetation': ours('vegetation'),
}


class Vanilla:
    def __init__(self, root):
        self.data = Path(root) / 'data' / 'minecraft'

    def load(self, kind, name):
        return json.loads((self.data / kind / f'{name}.json').read_text())

    def exists(self, kind, name):
        return (self.data / kind / f'{name}.json').exists()

    def names(self, kind):
        base = self.data / kind
        return {str(p.relative_to(base))[:-5] for p in base.rglob('*.json')}


def depends_on_terrain(vanilla, ref, seen=None):
    """Whether the vanilla density function `ref` uses (directly or not) a terrain function we replace."""
    if ref in REPLACE:
        return True
    seen = seen if seen is not None else set()
    if ref in seen or not ref.startswith('minecraft:'):
        return False
    seen.add(ref)
    name = ref[len('minecraft:'):]
    if not vanilla.exists('worldgen/density_function', name):
        return False
    refs = re.findall(r'"(minecraft:[a-z0-9_/]+)"', json.dumps(vanilla.load('worldgen/density_function', name)))
    return any(depends_on_terrain(vanilla, r, seen) for r in refs)


def swap_terrain(vanilla, node, top):
    """Replace vanilla's terrain shape in a density function tree; keep everything else (caves, veins...)."""
    if isinstance(node, str):
        if node in REPLACE:
            return copy.deepcopy(REPLACE[node])
        if node.startswith('minecraft:') and depends_on_terrain(vanilla, node):
            return swap_terrain(vanilla, vanilla.load('worldgen/density_function', node[len('minecraft:'):]), top)
        return node
    if isinstance(node, list):
        return [swap_terrain(vanilla, n, top) for n in node]
    if not isinstance(node, dict):
        return node
    out = {k: swap_terrain(vanilla, v, top) for k, v in node.items()}
    # Vanilla fades the terrain to air between y=240 and y=256; our mountains go higher.
    if out.get('type') == 'minecraft:y_clamped_gradient' and (out.get('from_y'), out.get('to_y')) == (240, 256):
        out['from_y'], out['to_y'] = top - 16, top
    if (out.get('type') == 'minecraft:gradient' and out.get('axis') == 'y'
            and (out.get('from_coordinate'), out.get('to_coordinate')) == (240, 256)):
        out['from_coordinate'], out['to_coordinate'] = top - 16, top
    return out


# Local variety: the model's climate varies over tens of kilometres (like real climate), vanilla's every few hundred
# blocks. Biome parameters are the model's value plus this share of vanilla's own noise, so biomes change locally like
# vanilla while following the model regionally. Continentalness stays ours alone, so coasts match the terrain.
VANILLA_NOISE_SHARE = {'temperature': 0.3, 'vegetation': 0.6, 'erosion': 0.4}


def ops(fmt):
    if fmt == 'v1_18':
        return (lambda a, b: {'type': 'minecraft:mul', 'argument1': a, 'argument2': b},
                lambda a, b: {'type': 'minecraft:add', 'argument1': a, 'argument2': b})
    return (lambda a, b: {'type': 'minecraft:mul', 'left': a, 'right': b},
            lambda a, b: {'type': 'minecraft:add', 'left': a, 'right': b})


def away_from_valleys(weirdness, fmt):
    """Vanilla puts river valleys where weirdness is near 0 (and carves them into its own terrain). Our terrain
    has its own valleys, so keep weirdness at least 0.15 from 0 (biome choice is nearest-match over all parameters,
    so a small gap still lets rivers through): w' = 0.85 w + 0.15 clamp(1000 w, -1, 1)."""
    if fmt == 'v1_18':
        mul = lambda a, b: {'type': 'minecraft:mul', 'argument1': a, 'argument2': b}
        add = lambda a, b: {'type': 'minecraft:add', 'argument1': a, 'argument2': b}
        clamp = lambda x: {'type': 'minecraft:clamp', 'input': x, 'min': -1.0, 'max': 1.0}
    else:
        mul = lambda a, b: {'type': 'minecraft:mul', 'left': a, 'right': b}
        add = lambda a, b: {'type': 'minecraft:add', 'left': a, 'right': b}
        clamp = lambda x: {'type': 'minecraft:clamp', 'input': x, 'min': -1.0, 'max': 1.0}
    return add(mul(0.85, weirdness), mul(0.15, clamp(mul(1000.0, weirdness))))


def noise_settings(vanilla, fmt):
    """Vanilla's overworld noise settings with Terrain Diffusion's terrain shape and climate; everything else
    (surface rules, caves, aquifers, ore veins, biome selection) is vanilla."""
    s = vanilla.load('worldgen/noise_settings', 'overworld')
    top = MIN_Y + NOISE_HEIGHT
    s['noise']['min_y'] = MIN_Y
    s['noise']['height'] = NOISE_HEIGHT
    router = s['noise_router']
    vanilla_climate = {k: copy.deepcopy(router[k]) for k in VANILLA_NOISE_SHARE}
    for key, value in list(router.items()):
        router[key] = swap_terrain(vanilla, value, top)
    router['depth'] = density(DEPTH_SCALE)
    router['continents'] = ours('continents')
    mul, add = ops(fmt)
    for key, share in VANILLA_NOISE_SHARE.items():
        router[key] = add(ours(key), mul(share, vanilla_climate[key]))
    router['ridges'] = away_from_valleys(router['ridges'], fmt)
    if fmt == 'v1_18':
        router['preliminary_surface_level'] = copy.deepcopy(HEIGHT)
    elif fmt == 'v26_3':
        router['chunk_surface_level'] = copy.deepcopy(HEIGHT)
        if 'aquifers' in s:
            s['aquifers'] = swap_terrain(vanilla, s['aquifers'], top)
        s.pop('debug_functions', None)
    else:
        raise SystemExit(f'unknown data format {fmt}')
    return s


def generate(vanilla_root, template_root, fmt, out):
    vanilla = Vanilla(vanilla_root)
    templates = Path(template_root)
    out = Path(out)
    files = {}

    def put(path, value):
        files[path] = value

    put(f'data/{NS}/worldgen/noise_settings/terrain_diffusion.json', noise_settings(vanilla, fmt))

    overworld_type = vanilla.load('dimension_type', 'overworld')
    for scale, height in SCALE_HEIGHTS.items():
        dim = dict(overworld_type, min_y=MIN_Y, height=height, logical_height=height)
        put(f'data/{NS}/dimension_type/terrain_diffusion_scale_{scale}.json', dim)
        if scale == DEFAULT_SCALE:
            put(f'data/{NS}/dimension_type/terrain_diffusion.json', dim)

    preset = vanilla.load('worldgen/world_preset', 'normal')
    overworld = preset['dimensions']['minecraft:overworld']
    overworld['type'] = f'{NS}:terrain_diffusion'
    overworld['generator']['settings'] = OURS  # vanilla multi-noise biome source stays
    put(f'data/{NS}/worldgen/world_preset/terrain_diffusion.json', preset)
    put('data/minecraft/tags/worldgen/world_preset/normal.json', {'values': [OURS]})

    for path, value in files.items():
        target = out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(value, indent=2) + '\n')
    return sorted(files)


if __name__ == '__main__':
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    for f in generate(*sys.argv[1:]):
        print(f)
