# Terrain Diffusion (Vulkan) Fabric Mod

A version of the [Terrain Diffusion mod](https://github.com/xandergos/terrain-diffusion-mc)
([Modrinth](https://modrinth.com/mod/terrain-diffusion)) that runs its neural networks through Vulkan compute
instead of ONNX Runtime. It is a separate mod (id `terrain-diffusion-vulkan`), but it keeps the original's Java
package and data namespace (`terrain-diffusion-mc`), so don't install it together with the original mod.

#### UPDATE: The research behind this mod has been accepted to SIGGRAPH 2026, the world's premier graphics conference! That means the research was officially peer reviewed and recognized as a significant contribution to the field. Enjoy the mod!

This is a Minecraft Fabric mod integrating [Terrain Diffusion](https://github.com/xandergos/terrain-diffusion).

## How it runs

There is a single build for every platform. Terrain Diffusion runs its neural networks on your GPU through
**Vulkan compute shaders**. No CUDA, cuDNN, DirectML or ONNX Runtime install is needed, just a reasonably
recent GPU driver.

- **NVIDIA RTX:** uses tensor cores via `VK_NV_cooperative_matrix2`. On an RTX 5070 Ti this is as fast as or faster than the old CUDA build.
- **AMD RDNA3+ / Intel Arc:** uses `VK_KHR_cooperative_matrix` (tensor/matrix cores).
- **Any other Vulkan GPU:** uses a portable fp32 shader.
- **No Vulkan:** falls back to a pure-Java CPU implementation, which works but is much slower.

The log line `Terrain diffusion inference backend: ...` tells you which one is in use.

> **macOS:** Vulkan support via MoltenVK is not wired up yet, so Macs currently use the CPU fallback.

## Requirements

- Minecraft with [Fabric](https://fabricmc.net/) and the [Fabric API Mod](https://modrinth.com/mod/fabric-api) installed
- Java 21 or newer
- A GPU with a Vulkan 1.1+ driver is strongly recommended. CPU inference works but is very slow.
- VRAM (GPU RAM) needed: about 1 GB
- RAM: models are uploaded to the GPU and not kept in Java memory. The CPU fallback needs about 1.5 GB extra.

## Usage

1. Download the mod jar from [Releases](https://github.com/xandergos/terrain-diffusion-mc/releases) for your Minecraft version and place it in your Minecraft `mods/` folder. Make sure the Minecraft version matches.
2. Launch Minecraft, at least once online to download the models (~1.1 GB).
3. Create a world, and select the **Terrain Diffusion** world type. Click **Customize** to set the `World Scale` (see [Per-world settings](#per-world-settings) below).
4. The mod will search for a land spawn point near the world origin automatically. If the area around (0, 0) is entirely ocean, it may take a moment to find land. Use `/td-explore` (see below) to scout the world further.

## Exploring the World

The mod includes a built-in terrain explorer web UI. Run the `/td-explore` command in-game; it will print a clickable link (e.g. `http://localhost:19802`) that opens an interactive map in your browser. Click the map on the left to open a "detailed view". Click the detailed view to get coordinates in the bottom left. You can also filter for certain climates.

Use the explorer to scout continents, mountains, islands, and other interesting terrain before venturing out in Minecraft.

## Configuration

Edit `config/terrain-diffusion-vulkan.properties` (created automatically on first launch):

```
# Terrain Diffusion Vulkan configuration

# Inference device:
#   auto   - use the GPU through Vulkan, falling back to the CPU if Vulkan is unavailable (default)
#   vulkan - use the GPU through Vulkan; fail with an error instead of falling back to the CPU
#   cpu    - always use the CPU (much slower)
inference.device=auto

# Optional: part of the Vulkan device name to use when you have several GPUs (e.g. nvidia, radeon, intel).
inference.vulkan_device=

# Vulkan convolution kernel: auto (fastest supported), nv2 (NVIDIA cooperative matrix 2),
# khr (cooperative matrix, e.g. AMD RDNA3+ / Intel Arc), f32 (works on any Vulkan GPU).
inference.vulkan_conv=auto

# CPU inference threads (0 = half of the logical cores).
inference.cpu_threads=0

# Validate SHA-256 for pre-existing files in .minecraft/terrain-diffusion-vulkan-models.
# Set to false if you want to provide custom models/config files without hash checks.
validate_model=true

# Port for the local terrain explorer web UI (/td-explore).
explorer.port=19802

# Spawn search: coarse-pixel region sizes for finding a land spawn near (0, 0).
# Starts at initial_size x initial_size and expands by 8 each step up to max_size x max_size.
# Each coarse pixel covers a large area (hundreds of blocks), so 16–128 is typically sufficient.
spawn_search.initial_size=16
spawn_search.max_size=128
```

### Per-world settings

For Terrain Diffusion worlds, click **Customize** in world creation and set:

- `World Scale` (integer `1..6`)

This value is saved with the world save and affects:

- how many real-world meters each block represents (`scale=1` => `30m/block`, `scale=2` => `15m/block`, etc.)
- world max height for newly created worlds (assumes tallest point is 10000 real-world meters)
- 2 is recommended for a good balance of scale and playability. Use 1 for smaller, more compressed worlds.
- Lower values put more stress on the GPU (Terrain Diffusion runs more often), while higher values put more stress on the CPU (larger world height). Most modern GPUs will be bottlenecked by the CPU around scale 2 or 3.

## Common Issues

**Log says `Vulkan unavailable ... falling back to CPU inference`**

The mod could not create a Vulkan device. Update your GPU driver (Vulkan ships with current NVIDIA, AMD and
Intel drivers on Windows and Linux; on Linux make sure the Vulkan ICD for your GPU is installed, e.g.
`vulkan-radeon`/`vulkan-intel` for Mesa). Set `inference.device=vulkan` to turn this into a hard error that
shows the underlying cause.

**java.lang.IllegalStateException: Failed to load terrain-diffusion models**

This typically indicates an "out of memory" error (the logs should show this as well). With the CPU
fallback the models take about 1.5 GB of Java heap, so make sure to allocate enough RAM to account for this.

**If your issue is still not resolved, please [raise it here](https://github.com/xandergos/terrain-diffusion-mc/issues/new).**

## Building from Source

Requirements: JDK 21, and `glslc` on the `PATH` (from [shaderc](https://github.com/google/shaderc) or the
[Vulkan SDK](https://vulkan.lunarg.com/); Arch: `shaderc`, Debian/Ubuntu: `glslc`) to compile the compute
shaders in `src/main/glsl`. An internet connection is required during the build to fetch the pinned model
manifest metadata from Hugging Face.

```
./gradlew build
```

The model repositories and revisions are pinned in `gradle.properties` (`nn_model_*`, `pipeline_data_*`).

### Inference development

The neural network code lives in `com.github.xandergos.terraindiffusionmc.nn` (model, CPU backend, Vulkan
backend) and is independent of Minecraft. See [NN_OPT.md](NN_OPT.md) for the architecture, benchmarks and
optimization notes. Useful tasks:

- `./gradlew nnTest -PnnArgs="<models dir> <reference dir> cpu|vulkan[-nv2|-khr|-f32] [cases...]"`: validates the
  backends against reference outputs produced by ONNX Runtime (`tools/nn/make_reference.py`) and times them.
  Add `-Pterraindiffusion.vulkan.profile=true` for a per-kernel GPU profile.
- `./gradlew ortBench -PortArgs=<onnx model dir>`: ONNX Runtime CUDA baseline (verification only; ONNX Runtime
  is not part of the mod).
- `tools/server_smoke_test.sh <server dir> <mod jar>`: end-to-end test on a Fabric dedicated server (under 1 minute).
- `tools/nn/convert_fp16.py`: builds the fp16 model repository (about 540 MB instead of 1.1 GB).

## Note For Mod Developers

While modifying the AI terrain itself is quite complex, the integration with Minecraft biomes is extremely simple. The model outputs elevation + 4 climate variables, and this is converted to Minecraft biomes with hand-written rules. This is the most immediate way to improve the quality of the terrain and is relatively easy, but takes time to get realistic. The entire biome classifier is [only 250 lines](https://github.com/xandergos/terrain-diffusion-mc/blob/master/src/main/java/com/github/xandergos/terraindiffusionmc/pipeline/BiomeClassifier.java).

The terrain diversity far outpaces the biome diversity and there's a real opportunity to close that gap. I'm hoping someone goes crazy with it.
