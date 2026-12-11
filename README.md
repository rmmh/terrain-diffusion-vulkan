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

- **Vulkan** (default on Windows and Linux). Needs a Vulkan 1.1 driver and about 1 GB of VRAM.
  - NVIDIA RTX: fp16 tensor cores through `VK_NV_cooperative_matrix2`. On an RTX 5070 Ti it matches or beats the
    original mod's ONNX Runtime CUDA build.
  - AMD RDNA3+ and Intel Arc: `VK_KHR_cooperative_matrix`.
  - Any other Vulkan GPU: a portable fp32 shader.
- **Metal** (default on macOS). Uses Metal 4 `matmul2d` on M5 and later and `simdgroup_matrix` on older Apple
  GPUs. No native code is shipped: the kernels are compiled at runtime. If Metal fails, the mod tries Vulkan through
  MoltenVK. See [APPLE.md](APPLE.md).
- **CPU**, used when no GPU backend works. Matrix multiplies go through a system BLAS when one is found (Apple
  Accelerate on macOS; OpenBLAS, Intel MKL or BLIS elsewhere), which is about twice as fast as the built-in Java
  code. Either way it is much slower than a GPU, and it needs about 1.5 GB of extra Java heap.

## Installation

1. Install a loader for your Minecraft version (Java 17 or newer, whatever that release requires).
2. Put the universal jar from [Releases](https://github.com/rmmh/terrain-diffusion-vulkan/releases) in `mods/`.
3. Launch once with an internet connection. The models (about 1.1 GB) are downloaded to
   `.minecraft/terrain-diffusion-vulkan-models`.
4. Create a world with the **Terrain Diffusion** world type. **Customize** sets the world scale, continent and
   climate zone sizes, ocean coverage, temperature, precipitation and guidance strength. A world keeps the settings
   it was created with.

The spawn point is the nearest land to (0, 0); if the origin is deep ocean, finding it can take a moment.

### World scale

`World Scale` (1 to 6) sets how many blocks represent one 30 m model pixel: scale 1 is 30 m per block, scale 2 is
15 m per block, and so on. The world height is set so a 10,000 m peak fits. Scale 2 is a good default. Lower scales
run the model more often (GPU load); higher scales make taller worlds (CPU load). Most GPUs become CPU-bound around
scale 2 or 3.

### Dedicated servers

Servers create new worlds from the `world.*` keys in the config file (see below). Set `level-type` to
`terrain-diffusion-mc:terrain_diffusion` in `server.properties`.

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
| `tile_size` | `256` | Region side in blocks (power of 2). Larger is more throughput, smaller is more responsive. |
| `explorer.port` / `explorer.bind_address` | `19802` / `127.0.0.1` | Explorer web server. |
| `validate_model` | `true` | Check model file hashes. Set to `false` to use your own model files. |
| `world.*` | | Settings for worlds created without the Customize screen. |

## Troubleshooting

**`Vulkan unavailable ... falling back to CPU inference`**: update your GPU driver. On Linux, install the Vulkan
driver for your GPU (`vulkan-radeon` / `vulkan-intel` for Mesa, or NVIDIA's driver). Set `inference.device=vulkan`
to get an error with the underlying cause instead of a fallback.

**`Failed to load terrain-diffusion models`**: usually out of memory. The CPU backend needs about 1.5 GB of heap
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
- `tools/server_smoke_test.sh <server dir> <mod jar>` runs an end-to-end test on a dedicated server in under a
  minute; `mc/verify.py` and `mc/loom/verify.py` do the same across releases and loaders.

## Changing biomes

The model produces elevation and four climate variables; hand-written rules turn those into Minecraft biomes. The
whole classifier is
[`BiomeClassifier.java`](src/main/java/com/github/xandergos/terraindiffusionmc/pipeline/BiomeClassifier.java), about
250 lines. The terrain is far more varied than the biome assignment, so this is the easiest place to improve
results.

## License

See [LICENSE.txt](LICENSE.txt).
