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
| `mc/src/java/.../mc/client/`, `mc/src/java/.../mc/mixin/client/` | Client only: the world settings screen (`WorldSettingsScreen`) and its mixins (Customize button via `WorldCreationUiState.getPresetEditor`, pending settings cleared per Create World screen, built-in pack for the screen's own pack repository, translations from the jar), plus the test-only `UiTest` driver. Compiled against the release's client jar; listed under `client` in the mixin config, which `VersionedMixins` applies only on the client. |
| `mc/src/java/.../mc/bootstrap/` | `VersionedMixins`: Mixin config plugin that reads the running release from `version.json` and enables only that release's adapter. Plus the Minecraft-free halves of the adapter classes, compiled once: `PackFiles` (data pack index, namespaces, listing), `Translations` (lang files from the jar), `SettingsScreenModel` (the settings screen's keys, groups, slider math, two-column layout and edited settings). Adapter classes keep only the Minecraft calls that differ by release; lifecycle decisions live in the core's `Lifecycle`. |
| `mc/src/java/.../mc/loader/` | Forge / NeoForge `@Mod` classes (Fabric/Quilt need no entry point). |
| `mc/src/versions/<overlay>/` | Per-release replacements for any file above, same relative path. A release lists its overlays in `versions.json`; later overlays win. |
| `mc/src/resources/` | Loader metadata templates (`fabric.mod.json`, `quilt.mod.json`, `META-INF/mods.toml`, `META-INF/neoforge.mods.toml`), the mixin config, the jar manifest. |
| `mc/datagen.py` | Derives every worldgen data file for a release from that release's vanilla data (see its docstring). Formats: `v1_18` (1.18.2 to 26.2 noise settings) and `v26_3` (26.3+). |
| `mc/build.py` | Universal jar for unobfuscated releases (26.x): compiles the core, then each release's adapter against its official server jar into its own package (`...mc.<namespace>.minecraft`, `...mc.adapters.<namespace>`), plus each release's data pack. |
| `mc/uitest.py` | Launcher-free client run (Fabric or NeoForge) on a private Xvfb display: Create World, Terrain Diffusion, Customize, non-default settings, create the world; checks the integrated server's settings log line and saves screenshots. |
| `mc/verify.py` | Disposable dedicated servers per (release, loader), each under a minute: adapter selected, backend up, land spawn found, chunks generate. |
| `mc/versions.json` | Releases: namespace, Java version, server jar checksum, tested loader versions, data pack format, data format, overlays. |

## World settings screen (client)

On the Create World screen, "Customize" works for the Terrain Diffusion world type: it opens a scrolling list with one
slider (with tooltip) per `WorldSettings.Field`, plus Reset to Defaults, Done and Cancel. Done hands the settings to the
integrated server (`WorldSettings.setPending`, consumed by `WorldScaleData` when the world first loads) and switches the
overworld to the `terrain_diffusion_scale_<scale>` dimension type (world height). Opening a new Create World screen drops
an earlier, abandoned choice. Strings are in `mc/src/resources/assets/terrain-diffusion-mc/lang/en_us.json` (merged
into the core's by `build.py`). Creating the world shows vanilla's "experimental settings" warning, as for any data-pack
world preset.

```sh
python3 mc/uitest.py --skip-build [--versions 26.1 26.4] [--loaders fabric neoforge] [--display :77]
```

`uitest.py` downloads the client jar, libraries and assets (no sounds) into `mc/.cache`, starts `Xvfb` on `--display`
if nothing is there yet, runs the client with `-Dterraindiffusion.uitest=1` and copies the screenshots to
`/tmp/terrain-diffusion-mc/ui-shots/`. Log: `build/mc/reports/client-<release>-<loader>.log`. Passing (26.4 renders
through Vulkan on the Xvfb display): Fabric on every 26.x release (26 to 32 s each) and NeoForge 26.4 (32 s).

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

Overlays (`versions.json`): `26.1` (26.1 to 26.1.2: the client screen is still on `Minecraft.screen`/`setScreen`, not `Minecraft.gui`), `26.3` (26.1 to 26.3: commands built in the `Commands` constructor, `bootstrap(Registry)`
returning a codec, `BiomeResolver`), then `legacy` (26.1 and 26.2: density functions in `levelgen` with
`compute`/`minValue`/`maxValue`/`KeyDispatchDataCodec`, `getNoiseBiome(x, y, z, sampler)`, `AbstractPackResources`).
The legacy density function is a `SimpleFunction`, so 26.1's `mapAll` and 26.2's `mapChildren` both come from defaults.

## Obfuscated releases (1.17.1 to 1.21.11): per-release Loom jars

The same adapter sources (Mojang names) also build one jar per (release, loader) for the obfuscated releases, with
Architectury Loom (`mappings loom.officialMojangMappings()`): Loom remaps the Mojang-named classes and mixin targets to
intermediary (Fabric), SRG (Forge before 1.20.6) or keeps Mojang names (NeoForge; Forge 1.20.6+). No Fabric API, no refmap (Loom
rewrites mixin annotations while remapping).

| Path | What |
| --- | --- |
| `mc/loom/targets.json` | Releases and loaders: Java version, data format, overlay chain (`mc/src/versions/<overlay>/`, later wins), `replace` source rewrites (`Identifier` was `ResourceLocation` before 1.21.11; `new ResourceLocation(...)` before 1.21), `forge_pack_format` (root `pack.mcmeta` Forge needs to read the jar as a resource pack), `also` (sibling releases this build serves unchanged, with the loaders tested on each: `"1.20": {"fabric": ..., "forge": ...}` on 1.20.1; they get their own `adapters.json` key pointing at the same adapter, and a metadata entry). |
| `mc/loom/target.gradle` | Applied to each subproject `:mc-<release>-<loader>` (directory `mc/loom/<release>-<loader>/`, whose `gradle.properties` sets `loom.platform`). `generateAdapter` writes the effective sources like `build.py`'s `adapter_sources()` (same package moves, `remap = false` dropped so Loom remaps, an empty overlay file removes a class, overlays may add classes, mixin list = the `@Mixin` classes found; `client/` and `mixin/client/` too, whose mixins go in adapters.json's `client` list) plus the loader metadata and merged translations from `mc/src/resources`; the core is `src/main/java` minus `CORE_EXCLUDES`. `VersionedMixins` still selects and logs the adapter. Adapters are keyed by (release, loader): namespace `mc1_20_1` on Fabric (intermediary), `mc1_20_1_srg` on Forge before 1.20.6 (SRG), `mc1_21_1_forge` on Forge 1.20.6+ (Mojang names), `mc1_21_1_mojmap` on NeoForge, so per-target jars never collide; each `adapters.json` entry carries its `loader`, `mapping` and built `release`. `-PuiTestRunDir=/abs/dir` makes `runClient` run the UI test driver there. |
| `mc/loom/packdata.py` | `generatePack`: the release's vanilla data (from its server jar, or `java -DbundlerMainClass=net.minecraft.data.Main -jar server.jar --server --reports` where the jar has no worldgen JSON, i.e. 1.18.2), then `datagen.generate()`, `pack.mcmeta` (format from the jar's `version.json`), `index.txt`. Before 1.19 it synthesizes vanilla's `world_preset/normal.json` from the reported dimensions so datagen runs; 1.18.2 ignores presets and builds the world in `WorldTypeMixin` from `level-type`. |
| `mc/loom/verify.py` | Like `mc/verify.py` for these jars (sibling releases from `also` run their adapter's jar), `--jobs` (default 4) servers at once after a sequential loader install and one warm-up server, each under 60 s: adapter selected, backend logged, land spawn found, a 2x2-chunk forceload at spawn completed, no ERROR lines, and the test config's non-default `world.*` settings logged at load and saved with the world. `--merged-fabric` runs the Fabric targets on the merged jar. Loaders are installed once outside the timed run (`mc/run/<release>/<loader>`), installers pinned in `mc/loom/loaders.lock.json`. Servers up to 1.20.4 get `-Dterraindiffusion.test.spawnRadius=2`: the adapter's test-only `SpawnRadiusMixin` (overlay `1.20.1`) shrinks vanilla's start-region preparation from radius 11 (441 chunks) to 2 (9 chunks), ticket and awaited count alike; unset, both constants stay vanilla's. 1.20.5+ already has the `spawnChunkRadius` game rule (default 2). |
| `mc/loom/merge.py` | `./gradlew mcFabricJar`: combines the per-release Fabric jars (all intermediary) into `build/libs/terrain-diffusion-vulkan-<version>+<first>-<last>-fabric.jar`: adapter packages and packs as they are (one namespace per input), `adapters.json` merged, the core and shared resources once from the lowest-Java input (the others must match byte for byte), mixin configs identical but for the lowest `compatibilityLevel`/`minVersion`, `fabric.mod.json` depending on the exact release list. |
| `mc/src/versions/1.21.11` ... `1.18.2` | Overlays by API era: `1.21.11` (pre-26 density/pack/registry/commands API), `1.21.10` (1.21.8-1.21.10: no `OptionsList.addHeader`; with the `replace` rules `Identifier`→`ResourceLocation`, `ResourceKey.identifier()`→`location()`), `1.21.8` (`createLevels(listener)`, `setSpawn(pos, angle)`, pre-1.21.9 `UiTest`), `1.21.1` (`createLevels(listener)`, `setSpawn(pos, angle)`, `SavedData.Factory`, `getPrecipitationAt(pos)`), `1.20.4` (1.20.2-1.20.4: two-method `Pack.ResourcesSupplier`, `SavedData.Factory` without registries, `Screen.render` draws the background), `1.20.1` (codec registries, pre-1.20.5 packs, `computeIfAbsent(load, create, name)`, test-only `SpawnRadiusMixin`), `1.19.4` (`sendSuccess(Component)`), `1.19.2` (before the 1.19.3 registry overhaul: InputStream packs through `ServerPacksSource.loadPacks` with id-filtered `getResources`, per-biome precipitation; client: `WorldGenSettingsComponent` with `PresetEditor.EDITORS` reads redirected to add ours, height applied through `WorldGenSettings.withOverworld`), `1.18.2` (`Codec` density codec, `TextComponent`, InputStream packs via `ServerPacksSource.loadPacks`, constructor commands, level-type world creation, height-adjusted temperature). |

```sh
JAVA_HOME=/usr/lib/jvm/java-21-openjdk ./gradlew mcJars mcFabricJar     # every target; -Pmc=1.20.1-forge,1.21.1-neoforge for some
python3 mc/loom/verify.py --accept-eula [--build] [--merged-fabric] [--targets 1.21.11-fabric 1.20.1-forge]
```

Jars land in `build/libs/terrain-diffusion-vulkan-<version>+<release>-<loader>.jar`. The root project is now only the
Minecraft-free core and its tools (`nnTest`, `explorer`, `pipelineTest`, `ortBench`, `compileShaders`,
`generateModelAssetManifest`); `settings.gradle` leaves the Loom subprojects out when only those tasks are requested,
so `mc/build.py` does not pay for Loom's game setup.

`verify.py --jar <universal jar>` (every target, 4 servers at once, JDK 17/21, RTX 5070 Ti / Vulkan; releases up to
1.20.4 with `spawnRadius=2`), seconds per run including loader start, each under the 55 s limit. A release in italics
runs a sibling's adapter unchanged (`also`).

| Release | Fabric (and Quilt) | Forge | NeoForge |
| --- | --- | --- | --- |
| 1.21.11 | 0.18.1: 13.8 s | 61.2.5: 23.1 s | 21.11.48: 22.3 s |
| 1.21.10 | 0.18.1: 17.8 s; Quilt 27.8 s | 60.1.18: 22.3 s | 21.10.64: 21.5 s |
| *1.21.9* (1.21.10's) | 0.18.1: 21.3 s | 59.0.5: 24.1 s (1) | |
| 1.21.8 | 0.18.1: 21.5 s; Quilt 26.8 s | 58.1.26: 24.8 s | 21.8.57: 24.6 s |
| 1.21.1 | 0.18.1: 21.3 s | 52.1.21: 25.8 s | 21.1.268: 25.3 s |
| *1.21* (1.21.1's) | 0.18.1: 24.3 s | 51.0.33: 26.1 s (1) | (2) |
| 1.20.6 | 0.18.1: 20.8 s | | 20.6.144: 25.1 s |
| *1.20.5* (1.20.6's) | 0.18.1: 21.5 s | | |
| 1.20.4 | 0.18.1: 20.8 s; Quilt 22.3 s | | 20.4.253: 25.1 s (Java 17) |
| 1.20.1 | 0.18.1: 23.8 s (Java 17) | 47.4.29: 26.3 s (Java 17) | |
| *1.20* (1.20.1's) | 0.18.1: 22.8 s (Java 17) | 46.0.14: 28.3 s (Java 17) | |
| 1.19.4 | 0.18.1: 20.8 s (Java 17) | 45.4.5: 26.6 s (Java 17) | |
| 1.19.2 | 0.18.1: 26.1 s; Quilt 23.0 s (Java 17) | 43.5.2: 42.2 s (Java 17) | |
| 1.18.2 | 0.18.1: 39.7 s (Java 17) | 40.3.12: 50.4 s (Java 17) | |
| 1.17.1 | 0.18.1: 33.4 s (Java 17) | 37.1.1: 29.8 s (Java 17) | |

(1) Forge 1.21.9 itself (no mods) sometimes never exits after saving (night-config's file watcher leaves a
non-daemon `pool-N-thread-1`); `verify.py` kills a server still up 3 s after "All dimensions are saved" and says so.
(2) NeoForge 21.0 (1.21) scans every class in a mod jar with ASM 9.5 and logs an ERROR for each Java 25 (26.x) class
in the universal jar, so it is not listed; the per-target 1.21.1 NeoForge jar runs on it. Not free: 1.19.3 (1.19.4's
`BiomeMixin` shadows `hasPrecipitation`, added in 1.19.4) and 1.21.9/1.21.10 on 1.21.11's adapter (`Identifier`,
dimension type `attributes`), hence the separate 1.21.10 build. Not ported: 1.21.2-1.21.7 (1.21.4/1.21.5 need at least
the `SavedData` and `ServerLevelData` changes of 1.21.5).

The world-creation settings screen (Customize for the Terrain Diffusion world type, one slider per
`WorldSettings.Field`) is the base client code in `mc/src/java/.../mc/client` and `mixin/client`, with overlays by era:
`1.21.11` (`ClientScreens` on `Minecraft`, `UiTest` tab bar by type), `1.21.1` (no `OptionsList.addHeader`: text rows;
`openFresh` builds the pack repository; pre-1.21.9 `onPress()`), `1.20.6` (`OptionsSubScreen` without a list of its own),
`1.20.4` (two-column screen; `Screen.render` draws the background first), `1.20.1`/`1.19.4` (two-column screen: the
options list only takes option instances; `GuiGraphics`/`PoseStack`), `1.19.2` (`WorldGenSettingsComponent`: the
`PresetEditor.EDITORS` reads are redirected to add ours; `openFresh` loads the data packs' registries so data-pack
presets are listed; the height is set through `WorldGenSettings.withOverworld`), and `1.18.2`, whose client world types are hard-coded `WorldPreset`s: `WorldPresetMixin` adds "Terrain Diffusion" with the
screen as its editor, `CreateWorldScreenMixin` marks the choice and `NewWorldTypeMixin` lets the integrated server
rebuild the world with `WorldTypes.create` (the same generator as the `level-type` path) from its loaded registries
(the client screen only has the built-in ones). Tested on real headless clients (Xvfb): Fabric 1.21.11 and 1.18.2 on
the merged jar, Forge 1.20.1 and NeoForge 1.21.1 through `runClient`; Forge 1.19.2, NeoForge 1.20.4 and Fabric 1.21.8
on `-universal-uitest.jar`, Fabric 1.19.2/1.20.4 and Forge 1.19.2/NeoForge 1.20.4 on their per-target jars
(production clients); each creates a world with non-default settings, the integrated server logs them and the world
is saved with the scale's dimension type.

## One jar for everything: `mc/universal.py`

```sh
python3 mc/universal.py [--skip-build]     # mc/build.py build, ./gradlew mcJars mcFabricJar, then assemble
python3 mc/verify.py --accept-eula --all --jar build/libs/terrain-diffusion-vulkan-<version>-universal.jar
python3 mc/loom/verify.py --accept-eula --jar build/libs/terrain-diffusion-vulkan-<version>-universal.jar \
    [--targets ... 1.20.1-quilt 1.18.2-quilt]
```

`build/libs/terrain-diffusion-vulkan-<version>-universal.jar` combines the 26.x universal jar, the merged Fabric jar
(1.17.1-1.21.11) and every Forge and NeoForge Loom jar in `mc/loom/targets.json`. Adapters keep their namespaces;
`adapters.json` maps a release to a list of adapters when its loaders need different ones (e.g. 1.20.1: Fabric
`intermediary` + Forge `srg`; 1.21.1: Fabric + NeoForge + Forge, the last two `mojang`), each with its `loader`, and
`VersionedMixins` picks the one for the running loader (Fabric/Quilt API present: `fabric`; then NeoForge; then Forge);
26.x adapters have no `loader` and serve every loader. A sibling release served by another's adapter (`also`, e.g.
1.20 on 1.20.1's) is its own key with the same adapter. The core and loader glue come from the Java 17 builds (only
`NeoForgeEntry` may be Java 21; NeoForge 1.20.4's Java 17 build comes first). One metadata file per loader covers its
releases: `fabric.mod.json`/`quilt.mod.json` (every pre-26 release above, 26.x, Java 17+), `mods.toml` (javafml
`[1,)`: every Forge release, plus NeoForge 1.20.4, which still reads `mods.toml`; not `[2,)`, which Forge 1.20.6+
takes for a NeoForge-only file), `neoforge.mods.toml` (FML `[3,)`: NeoForge 1.20.6+, 26.x). One mixin config
(`minVersion` 0.8.4 for Forge 1.17.1, `JAVA_17`), no refmaps. The root `pack.mcmeta` (Forge reads the jar as a
resource pack) carries `pack_format` 7 for Forge 1.17.1 and `forge:resource_pack_format`/`forge:data_pack_format` 15
for Forge 1.18-1.20.4.
