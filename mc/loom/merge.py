#!/usr/bin/env python3
"""Combine per-target Loom jars that share one runtime mapping into one jar (today: Fabric 1.18.2 to 1.21.11).

Each input is a finished, remapped per-(release, loader) jar from `./gradlew mcJars`. Their adapters already live in
their own packages (`...mc.<namespace>.minecraft`, `...mc.adapters.<namespace>`, client code under
`...mc.<namespace>.client` and `...mc.adapters.<namespace>.client`) with their own data pack
(`terrain-diffusion-mc/packs/<namespace>/`), and `terrain-diffusion-mc/adapters.json` maps each release to its
namespace and mixins. `VersionedMixins` reads that file and enables only the running release's adapter, so the merge is:

* adapter packages and packs: copied from their jar (a namespace may appear in one input only);
* `adapters.json`: the union of the inputs' entries (one release may appear in one input only);
* the Minecraft-free core and shared resources: once, from the input with the lowest Java level (so the jar runs on
  the oldest release's Java); other inputs must carry the same resources byte for byte;
* mixin configs: the same in every input except `compatibilityLevel` and `minVersion`, which become the lowest;
* `fabric.mod.json`: the inputs' with `depends.minecraft` = every release, `depends.java` = the lowest Java.

  python3 mc/loom/merge.py OUT.jar IN.jar...
"""
import argparse
import json
import re
import sys
import zipfile

ADAPTERS = 'terrain-diffusion-mc/adapters.json'
MOD_JSON = 'fabric.mod.json'
PKG = 'com/github/xandergos/terraindiffusionmc/mc/'
NAMESPACED = re.compile(r'^(?:' + re.escape(PKG) + r'(?:adapters/)?|terrain-diffusion-mc/packs/)(mc[0-9a-z_]+)/')
JAVA_LEVEL = re.compile(r'^JAVA_(\d+)$')


def strip(config):
    return {k: v for k, v in config.items() if k not in ('compatibilityLevel', 'minVersion')}


def release_key(release):
    return tuple(int(p) for p in release.split('.'))


def read(path):
    with zipfile.ZipFile(path) as z:
        entries = {i.filename: z.read(i) for i in z.infolist() if not i.is_dir()}
    adapters = json.loads(entries[ADAPTERS])
    mod = json.loads(entries[MOD_JSON])
    java = int(re.sub(r'[^0-9]', '', mod['depends']['java']))
    return {'path': path, 'entries': entries, 'adapters': adapters, 'mod': mod, 'java': java}


def merge(out, inputs):
    jars = sorted((read(p) for p in inputs), key=lambda j: (j['java'], min(release_key(r) for r in j['adapters'])))
    base = jars[0]
    merged = {}
    owners = {}
    adapters = {}
    for jar in jars:
        for release, adapter in jar['adapters'].items():
            if release in adapters:
                raise SystemExit(f'{release} is in both {owners[adapter["namespace"]]} and {jar["path"]}')
            adapters[release] = adapter
            owners[adapter['namespace']] = jar['path']
    namespaces = {a['namespace'] for a in adapters.values()}
    for jar in jars:
        own = {a['namespace'] for a in jar['adapters'].values()}
        for name, data in jar['entries'].items():
            m = NAMESPACED.match(name)
            if m:
                if m[1] not in own:
                    raise SystemExit(f'{jar["path"]}: {name} is in namespace {m[1]}, not its own {sorted(own)}')
                merged[name] = data
                continue
            if name in (ADAPTERS, MOD_JSON):
                continue
            if name.endswith('.mixins.json'):
                # The same config everywhere except the Java level and the Mixin version a release ships with: the
                # merged jar must load on the oldest, so it takes the lowest of each.
                config = json.loads(data)
                if name in merged:
                    previous = json.loads(merged[name])
                    if strip(previous) != strip(config):
                        raise SystemExit(f'{name} differs between inputs (beyond compatibilityLevel/minVersion)')
                    for key, parse in (('compatibilityLevel', lambda v: int(JAVA_LEVEL.match(v)[1])),
                                       ('minVersion', release_key)):
                        if key in config and (key not in previous or parse(config[key]) < parse(previous[key])):
                            previous[key] = config[key]
                    merged[name] = (json.dumps(previous, indent=2) + '\n').encode()
                else:
                    merged[name] = data
                continue
            if name not in merged:
                if jar is not base and name.endswith('.class'):
                    raise SystemExit(f'{jar["path"]}: shared class {name} is missing from {base["path"]}')
                merged[name] = data
            elif merged[name] != data and not name.endswith('.class') and name != 'META-INF/MANIFEST.MF':
                # Core classes differ only by class-file version (each target compiles for its own Java); the
                # lowest-Java copy, taken first, serves every release.
                raise SystemExit(f'{name} differs between {base["path"]} and {jar["path"]}')
    releases = sorted(adapters, key=release_key)
    mod = dict(base['mod'])
    mod['depends'] = {**mod['depends'], 'minecraft': releases, 'java': f'>={base["java"]}'}
    merged[MOD_JSON] = (json.dumps(mod, indent=2) + '\n').encode()
    merged[ADAPTERS] = (json.dumps({r: adapters[r] for r in releases}, indent=2) + '\n').encode()
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        names = sorted(merged, key=lambda n: (n != 'META-INF/MANIFEST.MF', n))
        for name in names:
            info = zipfile.ZipInfo(name, date_time=(1980, 2, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, merged[name])
    print(f'{out}: {", ".join(releases)} ({len(namespaces)} adapters, Java {base["java"]}+)')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('out')
    parser.add_argument('inputs', nargs='+')
    args = parser.parse_args()
    merge(args.out, args.inputs)


if __name__ == '__main__':
    sys.exit(main())
