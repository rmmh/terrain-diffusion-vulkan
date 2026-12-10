# Multi-version Minecraft support

Terrain Diffusion's inference, pipeline, explorer and config are plain Java with no Minecraft or Fabric imports
(`src/main/java`, minus the Loom-only files that import `net.minecraft`/`net.fabricmc`). They compile once for
Java 17 and talk to the game only through `Lifecycle` (events), `Platform` (directories) and
`world/TerrainQuery` (surface height and classifier biome id per block column). Everything Minecraft-specific
is a thin adapter, written once in **Mojang names** and specialized per release.

## Layout

| Path | What |
| --- | --- |
| `mc/src/java/.../mc/minecraft/` | Adapter classes: event forwarding (`TerrainDiffusion`), biome source, density function, saved world scale, built-in data pack (`ModPack`). Written against the **newest** release (26.4). |
| `mc/src/java/.../mc/mixin/` | Vanilla mixins only (no Fabric API): bootstrap, registry bootstraps, server lifecycle and spawn, commands, data pack source, biome precipitation. |
| `mc/src/java/.../mc/bootstrap/` | `VersionedMixins`: Mixin config plugin that reads the running release from `version.json` and enables only that release's adapter. |
| `mc/src/java/.../mc/loader/` | Forge / NeoForge `@Mod` classes (Fabric/Quilt need no entry point). |
| `mc/src/versions/<overlay>/` | Per-release replacements for any file above, same relative path. A release lists its overlays in `versions.json`; later overlays win. |
| `mc/src/resources/` | Loader metadata templates (`fabric.mod.json`, `quilt.mod.json`, `META-INF/mods.toml`, `META-INF/neoforge.mods.toml`), the mixin config, the jar manifest. |
| `mc/datagen.py` | Derives every worldgen data file for a release from that release's vanilla data (see its docstring). Formats: `v1_18` (1.18.2 to 26.2 noise settings) and `v26_3` (26.3+). |
| `mc/build.py` | Universal jar for unobfuscated releases (26.x): compiles the core, then each release's adapter against its official server jar into its own package (`...mc.<namespace>.minecraft`, `...mc.adapters.<namespace>`), plus each release's data pack. |
| `mc/verify.py` | Disposable dedicated servers per (release, loader), each under a minute: adapter selected, backend up, land spawn found, chunks generate. |
| `mc/versions.json` | Releases: namespace, Java version, server jar checksum, tested loader versions, data pack format, data format, overlays. |

## Worldgen integration

Only the terrain *shape* is ours. `datagen.py` copies vanilla's overworld noise settings and swaps
`overworld/sloped_cheese`, `overworld/depth` and the preliminary/chunk surface level for
`terrain-diffusion-mc:terrain_diffusion` (`output: density` = `(surfaceY - y) * scale`, or `output: height`).
Vanilla caves, entrances, noodles, aquifers and ore veins remain and follow the generated terrain. Biomes come
from the classifier through `TerrainDiffusionBiomeSource`. Biome searches (`findBiomeHorizontal`,
`findClosestBiome3d`) return nothing, because sampling biomes across the world would run the model everywhere.

## Commands

```sh
python3 mc/build.py build --javac /usr/lib/jvm/java-27-openjdk/bin/javac
python3 mc/verify.py --accept-eula --skip-build [--versions 26.4] [--loaders fabric]
```

`verify.py` uses JDK 25 (`mc/.cache/jdk25`) to run servers and links `mc/.cache/models` (a directory holding the
model files) into each server instead of downloading them. Logs: `build/mc/reports/<release>-<loader>.log`.

## Status

`verify.py --all` (one server at a time, JDK 25, RTX 5070 Ti / Vulkan); seconds per run, each under the 55 s limit.

| Release | Fabric | Quilt | Forge | NeoForge |
| --- | --- | --- | --- | --- |
| 26.1 | 0.20.1: 18.1 s | 0.31.0-beta.4: 23.3 s | 26.1-62.0.9: 18.5 s | 26.1.0.19-beta: 19.7 s |
| 26.1.1 | 0.20.1: 19.4 s | 0.31.0-beta.4: 20.1 s | 26.1.1-63.0.2: 17.5 s | 26.1.1.15-beta: 19.1 s |
| 26.1.2 | 0.20.1: 18.9 s | 0.31.0-beta.4: 22.0 s | 26.1.2-64.1.5: 17.6 s | 26.1.2.124: 20.9 s |
| 26.2 | 0.20.1: 18.4 s | 0.31.0-beta.4: 25.7 s | 26.2-65.1.5: 18.1 s | 26.2.0.93: 20.2 s |
| 26.3 | 0.20.1: 17.7 s | 0.31.0-beta.4: 20.8 s | 26.3-66.1.0: 16.5 s | 26.3.0.99: 17.9 s |
| 26.4 | 0.20.1: 19.0 s | no 26.4 build in Quilt meta | 26.4-67.0.0: 14.1 s | 26.4.0.9-beta: 19.4 s |

Overlays (`versions.json`): `26.3` (26.1 to 26.3: commands built in the `Commands` constructor, `bootstrap(Registry)`
returning a codec, `BiomeResolver`), then `legacy` (26.1 and 26.2: density functions in `levelgen` with
`compute`/`minValue`/`maxValue`/`KeyDispatchDataCodec`, `getNoiseBiome(x, y, z, sampler)`, `AbstractPackResources`).
The legacy density function is a `SimpleFunction`, so 26.1's `mapAll` and 26.2's `mapChildren` both come from defaults.

## Obfuscated releases (1.18.2 to 1.21.11): per-release Loom jars

The same adapter sources (Mojang names) also build one jar per (release, loader) for the obfuscated releases, with
Architectury Loom (`mappings loom.officialMojangMappings()`): Loom remaps the Mojang-named classes and mixin targets to
intermediary (Fabric), SRG (Forge 1.20.1) or keeps Mojang names (NeoForge 1.21.1). No Fabric API, no refmap (Loom
rewrites mixin annotations while remapping).

| Path | What |
| --- | --- |
| `mc/loom/targets.json` | Releases and loaders: Java version, data format, overlay chain (`mc/src/versions/<overlay>/`, later wins), `replace` source rewrites (`Identifier` was `ResourceLocation` before 1.21.11; `new ResourceLocation(...)` before 1.21), `client` (world-scale screen sources under `src/client/<variant>/`, Fabric only). |
| `mc/loom/target.gradle` | Applied to each subproject `:mc-<release>-<loader>` (directory `mc/loom/<release>-<loader>/`, whose `gradle.properties` sets `loom.platform`). `generateAdapter` writes the effective sources like `build.py`'s `adapter_sources()` (same package moves, `remap = false` dropped so Loom remaps, an empty overlay file removes a class, overlays may add classes, mixin list = the `@Mixin` classes found) plus the loader metadata from `mc/src/resources`; the core is `src/main/java` minus `CORE_EXCLUDES`. `VersionedMixins` still selects and logs the adapter. |
| `mc/loom/packdata.py` | `generatePack`: the release's vanilla data (from its server jar, or `java -DbundlerMainClass=net.minecraft.data.Main -jar server.jar --server --reports` where the jar has no worldgen JSON, i.e. 1.18.2), then `datagen.generate()`, `pack.mcmeta` (format from the jar's `version.json`), `index.txt`. Before 1.19 it synthesizes vanilla's `world_preset/normal.json` from the reported dimensions so datagen runs; 1.18.2 ignores presets and builds the world in `WorldTypeMixin` from `level-type`. |
| `mc/loom/verify.py` | Like `mc/verify.py` for these jars, one server at a time, each under 60 s: adapter selected, backend logged, land spawn found, forceload completed, no ERROR lines. Loaders are installed once outside the timed run (`mc/run/<release>/<loader>`), installers pinned in `mc/loom/loaders.lock.json`. |
| `mc/src/versions/1.21.11` ... `1.18.2` | Overlays by API era: `1.21.11` (pre-26 density/pack/registry/commands API), `1.21.1` (`createLevels(listener)`, `setSpawn(pos, angle)`, `SavedData.Factory`, `getPrecipitationAt(pos)`), `1.20.1` (codec registries, pre-1.20.5 packs, `computeIfAbsent(load, create, name)`), `1.19.4` (`sendSuccess(Component)`), `1.18.2` (`Codec` density codec, `TextComponent`, InputStream packs via `ServerPacksSource.loadPacks`, constructor commands, level-type world creation, height-adjusted temperature). |

```sh
JAVA_HOME=/usr/lib/jvm/java-21-openjdk ./gradlew mcJars                 # every target; -Pmc=1.20.1-forge,1.21.1-neoforge for some
python3 mc/loom/verify.py --accept-eula [--build] [--targets 1.21.11-fabric 1.20.1-forge]
```

Jars land in `build/libs/terrain-diffusion-vulkan-<version>+<release>-<loader>.jar`. The root project is now only the
Minecraft-free core and its tools (`nnTest`, `explorer`, `pipelineTest`, `ortBench`, `compileShaders`,
`generateModelAssetManifest`); `settings.gradle` leaves the Loom subprojects out when only those tasks are requested,
so `mc/build.py` does not pay for Loom's game setup.

| Release | Fabric | Forge | NeoForge |
| --- | --- | --- | --- |
| 1.21.11 | 0.18.1: 18.9 s | | |
| 1.21.1 | 0.18.1: 23.5 s | | 21.1.268: 25.1 s |
| 1.20.6 | 0.18.1: 22.2 s | | |
| 1.20.1 | 0.18.1: 30.9 s (Java 17) | 47.4.29: 32.8 s (Java 17) | |
| 1.19.4 | 0.18.1: 29.1 s (Java 17) | | |
| 1.18.2 | 0.18.1: 41.1 s (Java 17) | | |

The world-creation scale screen (Customize button for the Terrain Diffusion world type) is ported to Mojang names
for Fabric 1.21.11 (`src/client/1.21.11`); it compiles and remaps, but no client run has been tested.
