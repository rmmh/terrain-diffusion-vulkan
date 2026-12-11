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
- v1_17 (generate_v1_17): 1.17 has no noise router, so only dimension types and a biome table derived from
  1.18.2's vanilla data (see the function).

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
# What vanilla's aquifer reads as the surface: it floods a column to sea level only when that surface is 8+ blocks
# under it, so this is lowered under the sea; otherwise shallow sea floor stays dry behind walls of standing water.
AQUIFER_SURFACE = ours('aquifer_surface')
# Vanilla functions replaced by Terrain Diffusion: the terrain shape, and the climate parameters vanilla's
# multi-noise biome source reads, so biomes follow the generated terrain and the model's climate.
REPLACE = {
    'minecraft:overworld/sloped_cheese': density(SLOPED_CHEESE_SCALE),
    'minecraft:overworld/depth': density(DEPTH_SCALE),
    'minecraft:overworld/preliminary_surface_level': AQUIFER_SURFACE,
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


# Vanilla ties two cave types to absolute height: noodle caves exist only for -60 <= y < 321, and the 2D spaghetti
# layer is placed by a y gradient over -64..320. Vanilla's surface is rarely above ~200, so its caves fill the column
# up to the surface; under our highlands (often y 300-1500) the top hundreds of blocks had almost none. Above
# CAVE_SURFACE these follow the column's surface instead: shift = max(0, surface - CAVE_SURFACE).
CAVE_SURFACE = 100
NOODLE_MIN_Y = -60


def cave_ops(fmt):
    mul, add = ops(fmt)
    a, b = ('argument1', 'argument2') if fmt == 'v1_18' else ('left', 'right')
    lo = lambda x, y: {'type': 'minecraft:min', a: x, b: y}
    hi = lambda x, y: {'type': 'minecraft:max', a: x, b: y}
    return mul, add, lo, hi


def surface_relative_caves(vanilla, node, fmt):
    """Inline vanilla's noodle and 2D spaghetti caves with their height limits measured from the surface (above)."""
    mul, add, lo, hi = cave_ops(fmt)
    shift = hi(add(ours('height'), -float(CAVE_SURFACE)), 0.0)
    y = 'minecraft:y'
    shifted_y = add(y, mul(-1.0, shift))
    # Noodles keep their lower limit and extend the upper one by shift: max(y - shift, min(y, -60)) is in
    # [-60, 321) exactly when -60 <= y < 321 + shift.
    noodle_y = hi(shifted_y, lo(y, float(NOODLE_MIN_Y)))

    def gradient(n):
        """A y gradient (clamped) evaluated at y - shift."""
        if n.get('type') == 'minecraft:y_clamped_gradient':
            y0, y1, v0, v1 = n['from_y'], n['to_y'], n['from_value'], n['to_value']
        else:
            y0, y1, v0, v1 = n['from_coordinate'], n['to_coordinate'], n['from_value'], n['to_value']
        t = {'type': 'minecraft:clamp', 'input': add(copy.deepcopy(shifted_y), -float(y0)), 'min': 0.0,
             'max': float(y1 - y0)}
        return add(float(v0), mul((v1 - v0) / (y1 - y0), t))

    def transform(n, kind):
        if isinstance(n, dict):
            t = n.get('type')
            if kind == 'spaghetti_2d' and (t == 'minecraft:y_clamped_gradient' or
                                           (t == 'minecraft:gradient' and n.get('axis') == 'y')):
                return gradient(n)
            return {k: transform(v, kind) for k, v in n.items()}
        if isinstance(n, list):
            return [transform(v, kind) for v in n]
        if n == y and kind == 'noodle':
            return copy.deepcopy(noodle_y)
        return n

    def visit(n):
        if isinstance(n, str):
            for kind in ('noodle', 'spaghetti_2d'):
                if n == f'minecraft:overworld/caves/{kind}':
                    return transform(vanilla.load('worldgen/density_function', f'overworld/caves/{kind}'), kind)
            return n
        if isinstance(n, dict):
            return {k: visit(v) for k, v in n.items()}
        if isinstance(n, list):
            return [visit(v) for v in n]
        return n

    return visit(node)


def exact_surface(final_density, fmt):
    """Vanilla interpolates final_density over 4x8x4-block cells, so our smooth surface becomes bilinear within each
    cell and its one-block terraces run straight along the cell grid (square artifacts). Add, outside the
    interpolation, the part of our surface density the interpolation loses: S - interpolated(S), which moves the
    zero crossing back to the exact surface height of every column; S is clamped, so the correction vanishes more
    than 8 blocks from the surface."""
    mul, add = ops(fmt)
    found = []

    def visit(node):
        if isinstance(node, dict):
            if node.get('type') in ('minecraft:interpolated', 'minecraft:upscale') and not found:
                found.append(node)
                key = 'input' if 'input' in node else 'argument'
                inner = node[key]
                # 26.3+ put vanilla's 0.64 multiplier inside the interpolation; earlier releases outside it.
                factor = 1.0
                if isinstance(inner, dict) and inner.get('type') == 'minecraft:mul':
                    consts = [v for v in inner.values() if isinstance(v, (int, float))]
                    factor = consts[0] if consts else 1.0
                # Clamped to +-1 (8 blocks either side of the surface): deeper the correction is 0, so caves and
                # aquifers keep vanilla's interpolated shapes.
                surface = {'type': 'minecraft:clamp', 'input': density(SLOPED_CHEESE_SCALE), 'min': -1.0, 'max': 1.0}
                smoothed = dict(node, **{key: copy.deepcopy(surface)})
                correction = add(copy.deepcopy(surface), mul(-1.0, smoothed))
                return add(node, mul(factor, correction) if factor != 1.0 else correction)
            return {k: visit(v) for k, v in node.items()}
        if isinstance(node, list):
            return [visit(n) for n in node]
        return node

    out = visit(final_density)
    if not found:
        raise SystemExit('final_density has no interpolated/upscale node')
    return out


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
    router['final_density'] = exact_surface(surface_relative_caves(vanilla, router['final_density'], fmt), fmt)
    if fmt == 'v1_18':
        # Before 26.3 the aquifer and the surface rules share it.
        router['preliminary_surface_level'] = copy.deepcopy(AQUIFER_SURFACE)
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


# 1.17 has no data-driven noise router or overworld multi-noise biome source, and its data generator reports no
# worldgen. Its adapter (mc/src/versions/1.17.1) chooses biomes the 1.18 way from 1.18.2's overworld parameter
# table, so v1_17 data is derived from 1.18.2's vanilla data: 1.18 biomes renamed to their 1.17 counterparts (or the
# nearest 1.17 biome where 1.18 added one).
RENAME_1_17 = {
    'snowy_plains': 'snowy_tundra', 'windswept_hills': 'mountains', 'windswept_forest': 'wooded_mountains',
    'windswept_gravelly_hills': 'gravelly_mountains', 'windswept_savanna': 'shattered_savanna',
    'old_growth_pine_taiga': 'giant_tree_taiga', 'old_growth_spruce_taiga': 'giant_spruce_taiga',
    'old_growth_birch_forest': 'tall_birch_forest', 'sparse_jungle': 'jungle_edge', 'stony_shore': 'stone_shore',
    'wooded_badlands': 'wooded_badlands_plateau', 'meadow': 'plains', 'grove': 'snowy_taiga',
    'snowy_slopes': 'snowy_mountains', 'frozen_peaks': 'snowy_mountains', 'jagged_peaks': 'snowy_mountains',
    'stony_peaks': 'mountains',
}
# Vanilla 1.18 noises the 1.17 biome source samples (as shifted_noise, xz_scale 0.25, shifted by `offset`).
NOISES_1_17 = ('temperature', 'vegetation', 'erosion', 'ridge', 'offset')


def generate_v1_17(vanilla_1_18_root, biomes_1_17, out):
    """1.17.1 data from 1.18.2's vanilla data: dimension types (1.17's infiniburn is a plain id, not a tag) and
    terrain_diffusion/biome_parameters.json, read by the 1.17.1 biome source: 1.18.2's overworld surface entries
    (depth range containing 0; 1.17 has no overworld cave biomes) with 1.17 biome names, the vanilla noises and
    VANILLA_NOISE_SHARE. `biomes_1_17` is the set of 1.17 biome names (without namespace), to validate the renames."""
    vanilla = Vanilla(vanilla_1_18_root)
    out = Path(out)
    files = {}

    def interval(v):
        return v if isinstance(v, list) else [v, v]

    rows = []
    source = vanilla.load('dimension', 'overworld')['generator']['biome_source']
    for entry in source['biomes']:
        p = entry['parameters']
        depth = interval(p['depth'])
        if not depth[0] <= 0 <= depth[1]:
            continue
        name = entry['biome'].split(':', 1)[1]
        name = RENAME_1_17.get(name, name)
        if name not in biomes_1_17:
            raise SystemExit(f'v1_17: no 1.17 biome for {entry["biome"]} (renamed {name})')
        rows.append([name, *interval(p['temperature']), *interval(p['humidity']), *interval(p['continentalness']),
                     *interval(p['erosion']), *interval(p['weirdness']), p['offset']])
    files[f'data/{NS}/terrain_diffusion/biome_parameters.json'] = {
        'biomes': rows,
        'noises': {n: vanilla.load('worldgen/noise', n) for n in NOISES_1_17},
        'vanilla_noise_share': VANILLA_NOISE_SHARE,
    }

    overworld_type = vanilla.load('dimension_type', 'overworld')
    overworld_type['infiniburn'] = overworld_type['infiniburn'].lstrip('#')
    for scale, height in SCALE_HEIGHTS.items():
        dim = dict(overworld_type, min_y=MIN_Y, height=height, logical_height=height)
        files[f'data/{NS}/dimension_type/terrain_diffusion_scale_{scale}.json'] = dim
        if scale == DEFAULT_SCALE:
            files[f'data/{NS}/dimension_type/terrain_diffusion.json'] = dim

    for path, value in files.items():
        target = out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        compact = path.endswith('biome_parameters.json')
        target.write_text((json.dumps(value, separators=(',', ':')) if compact else json.dumps(value, indent=2)) + '\n')
    return sorted(files)


if __name__ == '__main__':
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    for f in generate(*sys.argv[1:]):
        print(f)
