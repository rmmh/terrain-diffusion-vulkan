# Terrain Diffusion (Vulkan)

A Minecraft mod that generates terrain with [Terrain Diffusion](https://github.com/xandergos/terrain-diffusion)
(SIGGRAPH 2026). It is a fork of Alexander Goslin's
[Terrain Diffusion mod](https://github.com/xandergos/terrain-diffusion-mc)
([Modrinth](https://modrinth.com/mod/terrain-diffusion)) that replaces ONNX Runtime with its own inference code:
Vulkan compute shaders, a native Metal backend on macOS, and a CPU fallback. Nothing needs to be installed besides
a GPU driver.

The mod id is `terrain-diffusion-vulkan`, but it keeps the original's Java package and data namespace
(`terrain-diffusion-mc`). Don't install both.

## Supported versions

One jar (`terrain-diffusion-vulkan-<version>-universal.jar`) covers every supported release and loader:

| Minecraft | Loaders |
| --- | --- |
| 26.1 – 26.4 | Fabric, Quilt, Forge, NeoForge |
| 1.20.5 – 1.21.11 (not 1.21.2 – 1.21.7) | Fabric, Quilt, Forge (1.21+), NeoForge |
| 1.17.1 – 1.20.4 (not 1.19.3) | Fabric, Quilt, Forge (1.17.1 – 1.20.1), NeoForge (1.20.4) |

Fabric API is not required. See [mc/README.md](mc/README.md) for the exact loader versions tested.

## Inference backends

The backend is chosen at startup and logged as `Terrain diffusion inference backend: ...`.

- **Vulkan** (default on Windows and Linux). Needs a Vulkan 1.1 driver and about 600 MB of VRAM.
  - NVIDIA RTX: fp16 tensor cores through `VK_NV_cooperative_matrix2`. On an RTX 5070 Ti it matches or beats the
    original mod's ONNX Runtime CUDA build.
  - AMD RDNA3+ and Intel Arc: `VK_KHR_cooperative_matrix`.
  - Any other Vulkan GPU: a portable fp32 shader.
- **Metal** (default on macOS). Uses Metal 4 `matmul2d` on M5 and later and `simdgroup_matrix` on older Apple
  GPUs. No native code is shipped: the kernels are compiled at runtime. If Metal fails, the mod tries Vulkan through
  MoltenVK. See [APPLE.md](APPLE.md).
- **CPU**, used when no GPU backend works. Matrix multiplies go through a system BLAS when one is found (Apple
  Accelerate on macOS; OpenBLAS, Intel MKL or BLIS elsewhere), which is about twice as fast as the built-in Java
  code. Either way it is much slower than a GPU, and it needs about 1 GB of extra Java heap.

The networks cost far less than the rest of chunk generation on any GPU. Times below come from `nnBench` (see
[Building](#building)) and count only neural-network inference, at the default world scale of 2:

<p align="center"><img src="docs/nn-time-per-chunk.svg" alt="Inference time per chunk: RTX 4090 26 µs, RTX 5070 Ti 41 µs, M5 MacBook Pro 91 µs, M4 MacBook Air 358 µs, M1 MacBook Air 838 µs on the GPU; 0.9 to 2.9 ms on the CPU" width="760"></p>

<p align="center"><img src="docs/nn-time-per-chunk-m5.svg" alt="M5 MacBook Pro inference time per chunk: Metal fp16 91 µs, Metal fp32 227 µs, Metal MSL 3 444 µs, Vulkan through MoltenVK 734 µs, CPU with Accelerate 897 µs, CPU in Java 3.0 ms" width="760"></p>

## Installation

1. Install a loader for your Minecraft version (Java 17 or newer, whatever that release requires).
2. Put the universal jar from [Releases](https://github.com/rmmh/terrain-diffusion-vulkan/releases) in `mods/`.
3. Launch once with an internet connection. The model weights (one 345 MB file from this repo's
   [release](https://github.com/rmmh/terrain-diffusion-vulkan/releases/tag/models-int8-v1)) are downloaded to
   `.minecraft/terrain-diffusion-vulkan-models`.
4. Create a world with the **Terrain Diffusion** world type. **Customize** sets the world scale, continent and
   climate zone sizes, ocean coverage, temperature, precipitation and guidance strength. A world keeps the settings
   it was created with.

New worlds spawn on a coast with a mountain in view, facing it, as near (0, 0) as the map allows (see
[Terrain generation](#terrain-generation)).

### World scale

`World Scale` (1 to 6) sets how many blocks represent one 30 m model pixel: scale 1 is 30 m per block, scale 2 is
15 m per block, and so on. The world height is set so a 10,000 m peak fits. Scale 2 is a good default. Lower scales
run the model more often (GPU load); higher scales make taller worlds (CPU load). Most GPUs become CPU-bound around
scale 2 or 3.

### Dedicated servers

Servers create new worlds from the `world.*` keys in the config file (see below). Set `level-type` to
`terrain-diffusion-mc:terrain_diffusion` in `server.properties`.

## Terrain generation

The world generation differs substantially from the original mod's. The model supplies only the terrain shape and
the climate; everything else is vanilla:

- **Vanilla worldgen on top.** Each release's worldgen data is derived from its own vanilla data
  (`mc/datagen.py`), replacing only the terrain shape and the climate inputs of the noise router. Vanilla caves,
  aquifers, ore veins, surface rules, features and structures all apply, and follow the generated terrain.
- **Vanilla biomes from real climate.** The model's temperature, precipitation and elevation are mapped onto the
  temperature, humidity, continentalness and erosion parameters of vanilla's multi-noise biome source
  (`world/VanillaClimate.java`). Vanilla then picks every biome, cave biomes included: snowy below 0 °C, hot
  above 24 °C, swamps on flat wet lowlands, peaks on the highest mountains. A share of vanilla's climate noise is
  blended in for local variety.
- **Coasts and islands.** Land starts one block above the water, and shorelines fall in vanilla's coast band, so
  they get beaches or stony shores. Remote islands rising from deep ocean become mushroom fields.
- **Per-world settings.** Continent and climate-zone size, ocean coverage, temperature and precipitation shifts,
  and how closely the model follows its large-scale maps are all adjustable per world (Customize, or `world.*` on
  servers). The defaults reproduce the model's own configuration.
- **Vertical exaggeration.** Real terrain is gentler than vanilla's. Vertical exaggeration (×1 to ×3) multiplies
  heights above sea level and steepens every slope without changing the map; scale × exaggeration is capped at 6 by
  Minecraft's build height. At scale 2, ×2 doubles mountain heights and doubles the share of slopes steeper than 30°.
- **Exact surface.** Vanilla interpolates terrain density over 4×8×4-block cells, which turned smooth slopes into
  square terraces along the cell grid. The surface is now corrected column by column to the model's exact height;
  caves below it are unchanged.
- **Caves under highlands.** Noodle caves and the flat spaghetti layer follow the surface wherever it is above
  y 100, so plateaus hundreds of blocks up still have caves near the surface.
- **Faster fill.** Vanilla fills every chunk up to the build limit, and these worlds are 800–2000 blocks tall. The
  fill now stops just above the highest surface a chunk can reach, which cuts server chunk generation time by
  9–29% depending on the release.
- **No altitude ice.** The model's temperature already accounts for altitude, so lakes high in temperate biomes no
  longer freeze.
- **Snow depth.** Snow lies deeper the colder the ground: one layer where it barely settles, up to a snow block
  with seven layers on top below -12 °C.
- **Spawn with a view.** The spawn search ranks land near the origin on the coarse map, then checks the best spots
  on the real terrain for sea within 384 blocks and a peak within 768 that rises well above the spawn.
- **Cheap biome searches.** Stronghold placement, `/locate biome` and cartographer maps take their climate from the
  coarse model only, so they don't run the full pipeline across huge areas.

Minecraft 1.17.1 has no noise router, so it uses a custom generator and the hand-written rules in
[`BiomeClassifier.java`](src/main/java/com/github/xandergos/terraindiffusionmc/pipeline/BiomeClassifier.java).

## Terrain explorer

`/td-explore` prints a link (default `http://localhost:19802`) to a map of the world in your browser. Click the
overview to open a detailed view; click the detailed view to see coordinates. You can also filter by climate.

## Configuration

`config/terrain-diffusion-vulkan.properties` is created on first launch with every option commented. The main ones:

| Key | Default | Meaning |
| --- | --- | --- |
| `inference.device` | `auto` | `auto` (Metal on macOS, else Vulkan, else CPU), `metal`, `vulkan` or `cpu`. Naming a GPU backend turns a fallback into an error. |
| `inference.vulkan_device` | | Part of the device name to use when there are several GPUs, e.g. `nvidia`, `radeon`. |
| `inference.vulkan_conv` | `auto` | Force a Vulkan kernel: `nv2`, `khr` or `f32`. |
| `inference.cpu_threads` | `0` | CPU inference threads; 0 means half the logical cores. |
| `inference.cpu_blas` | `auto` | `off`, `auto`, `on` (error if none found), or the path of a CBLAS library. |
| `inference.int8_weights` | `true` | Use the int8 weights (one 345 MB download; most weights stay int8 in memory, expanded just before each layer): 250 MB less GPU memory and 0.7 GB less with CPU inference, for a few percent of speed, with terrain within about a metre of full precision. `false` downloads the original 1.1 GB full-precision weights instead. Metal expands them at load. |
| `tile_size` | `256` | Region side in blocks (power of 2). Larger is more throughput, smaller is more responsive. |
| `explorer.port` / `explorer.bind_address` | `19802` / `127.0.0.1` | Explorer web server. |
| `validate_model` | `true` | Check model file hashes. Set to `false` to use your own model files. |
| `world.*` | | Settings for worlds created without the Customize screen. |

## Troubleshooting

**`Vulkan unavailable ... falling back to CPU inference`**: update your GPU driver. On Linux, install the Vulkan
driver for your GPU (`vulkan-radeon` / `vulkan-intel` for Mesa, or NVIDIA's driver). Set `inference.device=vulkan`
to get an error with the underlying cause instead of a fallback.

**`Failed to load terrain-diffusion models`**: usually out of memory. The CPU backend needs about 1 GB of heap
for the models; give Minecraft more RAM.

Report other problems on the [issue tracker](https://github.com/rmmh/terrain-diffusion-vulkan/issues).

## Building

Requirements: JDK 21 for Gradle, a JDK 25 or newer `javac` for the 26.x adapters (`mc/universal.py --javac`), Python 3, and `glslc` on the `PATH` (from
[shaderc](https://github.com/google/shaderc) or the [Vulkan SDK](https://vulkan.lunarg.com/); Arch: `shaderc`,
Debian/Ubuntu: `glslc`). The build downloads pinned model metadata from Hugging Face.

```sh
python3 mc/universal.py     # builds every adapter and assembles build/libs/*-universal.jar
./gradlew build             # just the 1.21.11 Fabric jar
```

Model repositories and revisions are pinned in `gradle.properties` (`nn_model_*`, `pipeline_data_*`).

### Development

- `src/main/java/.../nn`: the network and its CPU, Vulkan (`vk`) and Metal (`mtl`) backends, independent of
  Minecraft. [NN_OPT.md](NN_OPT.md) covers the design, benchmarks and optimization notes; [APPLE.md](APPLE.md)
  covers macOS.
- `mc/`: per-version adapters, data generation and the multi-loader build. See [mc/README.md](mc/README.md).
- `./gradlew nnTest -PnnArgs="<models dir> <reference dir> cpu|cpu-blas|vulkan[-nv2|-khr|-f32]|metal [cases...]"` checks a
  backend against ONNX Runtime reference outputs (`tools/nn/make_reference.py`) and times it.
- `./gradlew nnBench` (or `./gradlew nnBenchJar`, then `java -jar build/libs/terrain-diffusion-nnbench.jar`) is a
  self-contained benchmark that needs only a JDK 17+ on a fresh clone. It downloads the pinned weights (1.1 GB,
  cached), runs every backend the machine supports against the bundled references (on macOS: Metal NHWC, NCHW and
  MSL 3, Vulkan on the bundled MoltenVK, CPU with and without BLAS), and writes a report with hardware, OS, GPU and
  power details to `nnbench-*.txt`. `--quick` skips the CPU and profiling runs; Vulkan shaders need `glslc` at
  build time.
- `tools/server_smoke_test.sh <server dir> <mod jar>` runs an end-to-end test on a dedicated server in under a
  minute; `mc/verify.py` and `mc/loom/verify.py` do the same across releases and loaders.

## Credits

- [Alexander Goslin](https://github.com/xandergos) made Terrain Diffusion, its models, and the
  [original mod](https://github.com/xandergos/terrain-diffusion-mc) this one is forked from.
- Derek Vawdrey's [terrain-diffusion-plus](https://github.com/derekvawdrey/terrain-diffusion-plus): the bounded
  terrain fill ([b22dc97](https://github.com/derekvawdrey/terrain-diffusion-plus/commit/b22dc976ca06a7a884239582ea00f99f2e57dd21))
  and temperature-dependent snow depth
  ([be2aee8](https://github.com/derekvawdrey/terrain-diffusion-plus/commit/be2aee8ee2489f5c532790bf437083446eceb31a)),
  which builds on [Alesrr/terra-diffusion](https://github.com/Alesrr/terra-diffusion).
- Concurrency fixes adapted from [SirHacksalot](https://github.com/SirHacksalot/terrain-diffusion-mc)
  ([1a8d5be](https://github.com/SirHacksalot/terrain-diffusion-mc/commit/1a8d5be80ef7c8fa146aa82baf892736c27bd05e))
  and [AlvionTech](https://github.com/AlvionTech/terrain-diffusion-mc)
  ([db316ec](https://github.com/AlvionTech/terrain-diffusion-mc/commit/db316ec21b7f5d87decdb8ce8f775887cbdecc3e)).
- Contributors to the original mod are listed in [CONTRIBUTORS.md](CONTRIBUTORS.md).

## License

See [LICENSE.txt](LICENSE.txt).
