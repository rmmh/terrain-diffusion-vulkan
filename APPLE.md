# macOS: native Metal backend, and the Vulkan backend on MoltenVK

**On macOS `inference.device=auto` now uses the native Metal backend** (`nn/mtl/MetalOps`). That covers clients,
dedicated servers and every Minecraft version, and needs no MoltenVK. If Metal fails, `auto` tries Vulkan
(MoltenVK, below), then the CPU. `inference.device=metal` or `vulkan` picks one backend and fails instead of
falling back.

## Metal backend

- **No native code is shipped.** `nn/mtl/Objc.java` calls the Objective-C runtime through JNA. `objc_msgSend` is
  called with each method's real argument types, which is correct on arm64 and x86-64.
- **Kernels** are compiled at runtime by the Metal framework, so no Xcode is needed anywhere:
  `metal/nhwc.metal` (MSL 4.0, on devices with `MTLGPUFamilyMetal4`: M5 and later) and `metal/ops.metal`
  (MSL 4.0 or 3.0).
- **Plans.** The record/replay plan is the same as VulkanOps. Memory is unified, so inputs are written straight
  into a shared buffer and outputs read straight from it. Each plan is committed in chunks (8 dispatches, then 48),
  so the GPU starts while the rest is still being encoded; encoding takes 2–3 ms of JNA calls.
- **Channels-last path (MSL 4, the default there):**
  - Activations are fp16 NHWC with a one-pixel zero border, channels padded to 64 (16 for the network's narrow
    input and output). Every kernel writes border and padding as zeros, so a 3×3 conv needs no bounds checks.
  - A conv runs over the flat padded pixel index. For tap (ky, kx), the input rows of a pixel tile are a plain
    contiguous `[pixels][channels]` matrix shifted by `(ky-1)(W+2) + (kx-1)`. So a 32- or 64-pixel × 64-channel
    output tile is a sum of Metal 4 `matmul2d` products (the M5's per-core neural accelerators) over
    (concat part, tap, K step of 64 or 128), read straight from device memory, with no im2col and no staging.
  - The epilogue (mod-SiLU, or the residual mp-sum with clip) runs on the tile staged in threadgroup memory, with
    `half4` stores. Concat scales are applied to the accumulator between the two parts. Convs that would launch
    fewer than 80 threadgroups use split-K with an fp32 reduce.
  - Weights are fp16 `[tap][cin][cout]`. A SiLU input (res0 convs) is materialized by a small elementwise kernel.
  - Warm kernel throughput is 13–14 TFLOPS for the large layers. Over a whole model it is about 11 TFLOPS, against
    15–16 for a bare `matmul2d` GEMM: low-resolution layers waste the border (36% at 8×8) and are bound by weight
    reads (about 300 of base's ~600 MB of conv weights are in its 8×8 layers).
- **NCHW path** (MSL 3, or `-Dterraindiffusion.metal.layout=nchw`): fp32 activations, im2col to fp16 over a pixel
  chunk of the batch, GEMM with `matmul2d` or `simdgroup_matrix`, and a fused epilogue. A conv is split into pixel
  chunks when its scratch would exceed `terraindiffusion.metal.scratchMB` (128).
- **Other kernels:** pixelnorm, resample and attention exist in both layouts. Modulation uses one simdgroup per
  output row over fp16 weights for all batch entries, then a per-segment normalization.
- **Properties:**
  - `-Dterraindiffusion.metal.msl4=false` forces MSL 3 (`simdgroup_matrix`, NCHW);
  - `-Dterraindiffusion.metal.tile=64x64x2` forces a conv tile (`32x64x2`, `64x64x2`, `64x64x4`, `32x128x4`,
    `64x128x4`);
  - `-Dterraindiffusion.metal.splitkMinTg=N` sets the split-K threshold (80);
  - `-Dterraindiffusion.metal.profile=true` reports GPU time by kernel, with one command buffer per dispatch. All
    buffers are committed together; even so, the first few full-resolution layers read 1.5–2× slow in this mode.

**Results** on the M5. Times are ms, min of 8 runs, best of two back-to-back sessions, with a background load of
about 3. Accuracy is relRMS against ORT. The RTX 5070 Ti column is the Linux box's Vulkan NV2 (fp16 tensor cores)
path.

| case | Metal NHWC | relRMS | Metal NCHW im2col | Metal simdgroup_matrix | MoltenVK F32 | Accelerate | RTX 5070 Ti |
|---|---|---|---|---|---|---|---|
| coarse | 3.1 | 4.3e-4 | 5.1 | 9.5 | 19.2 | 20 | 2.0 |
| base_b1 | 21.6 | 7.2e-4 | 32.8 | 75.0 | 151 | 193 | 10.3 |
| base B=3 | 55.5 | 6.5e-4 | 89.7 | 192.7 | 429 | 503 | 23.4 |
| base_b4 | 73.9 | 4.5e-4 | 122.6 | 252.7 | 567 | 633 | 31.2 |
| decoder | 31.5 | 1.5e-3 | 93.5 | 150.8 | 263 | 346 | 16.9 |

- **Speed:** the NHWC path is 1.5–3× the im2col path and 7–8× MoltenVK. It is 1.6–2.4× behind the 5070 Ti, which
  has several times the fp16 matrix throughput and 6× the memory bandwidth. Hardware floors at 15 TFLOPS: base B=3
  is ~39 ms and the decoder ~23 ms of conv math alone.
- **Accuracy** is in the range of the Linux fp16 tensor-core paths; activations are fp16 here too.
- **Smoke test:** `mc/verify.py` with a 26.4 Fabric dedicated server on the Mac passes in 8.9 s (4 chunks in
  2.1 s), log `Metal: Apple M5, matmul2d NHWC fp16 (MSL 4)`. The RTX 5070 Ti box took 16.5 s.
- **What was tried and dropped:**
  - implicit GEMM that gathered im2col tiles into threadgroup memory (slower than explicit im2col: the gather was
    the bottleneck);
  - 64-pixel × 4-simdgroup tiles (the 2-simdgroup tiles are faster);
  - one 128-pixel tile for weight-bound low-resolution layers (slower);
  - higher split-K thresholds.
- **GEMM microbenchmark** (384×12288×3456, the largest base conv; `matmul2d` used without im2col):

  | kernel | ms | TFLOPS |
  |---|---|---|
  | MoltenVK `conv_f32` (as a conv) | 35 | 0.9 |
  | `simdgroup_matrix` fp32 | 85.7 | 0.38 |
  | `simdgroup_matrix` fp16 | 8.4 | 3.9 |
  | `matmul2d` fp32 | 11.7 | 2.8 |
  | `matmul2d` fp16 | 3.5 | 9.4 |
  | `matmul2d` fp16, 64×256 tile, 8 simdgroups | 2.2 | 15 |

## Vulkan on MoltenVK (fallback)

Status (2026-12-10): MoltenVK checklist steps 1–3 and 5 pass on an Apple M5 (results below). Step 4, a real game client,
is still to do; the MoltenVK-from-the-jar path it relies on was checked outside the game.

## How it works

On macOS the existing Vulkan backend runs on **MoltenVK** (Vulkan on Metal). We don't bundle or download MoltenVK.
`VulkanDevice.loadLibrary` looks for Vulkan in this order:

1. **`terraindiffusion.vulkan.library`**, if set: an explicit loader or `libMoltenVK.dylib` path. MoltenVK exports
   `vkGetInstanceProcAddr` itself, so it can be loaded directly.
2. **A system Khronos loader**, `libvulkan.1.dylib`, looked up by name, then in `/usr/local/lib` (LunarG Vulkan SDK)
   and `/opt/homebrew/lib` (Homebrew `vulkan-loader`; dlopen's default path doesn't include it on Apple Silicon).
3. **The MoltenVK that Minecraft ships.** 26.2+ clients list `org.lwjgl:lwjgl-vulkan:<ver>:natives-macos` and
   `natives-macos-arm64`, whose jar holds `macos/{arm64,x64}/org/lwjgl/vulkan/libMoltenVK.dylib` (3.8 MB, signed,
   arm64-only or x64-only per jar). `nn/vk/MoltenVk.java` tries these in order:
   - a copy LWJGL already extracted, under `org.lwjgl.system.SharedLibraryExtractPath` (the launcher sets it to
     `<natives>/lwjgl`), `org.lwjgl.librarypath` or `java.library.path`. If Minecraft's renderer already loaded it,
     dlopen returns that same instance;
   - otherwise the dylib read from the natives jar on the classpath (context, mod and system class loaders), copied
     to `terrain-diffusion-vulkan-models/natives/moltenvk/<sha256 prefix>/libMoltenVK.dylib` and loaded with JNA.
     The copy is content-addressed, so each LWJGL version gets its own file and an existing copy is reused.
4. **Otherwise the CPU backend** (with `inference.device=auto`). The warning reads "No Vulkan on this Mac: no Vulkan
   loader … and no MoltenVK from Minecraft (shipped by 26.2+ clients, not by older releases or dedicated servers)".
   - Minecraft 1.17.1–26.1.x clients and **all dedicated servers** have no MoltenVK, so they use the CPU unless the
     user installs the Vulkan SDK or Homebrew `molten-vk` + `vulkan-loader`.

Portability, also in `VulkanDevice`:
- **Instance:** `VK_KHR_portability_enumeration` and `VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR` are set when
  the loader lists the extension, on any OS. Without them the Khronos loader hides MoltenVK. When MoltenVK is loaded
  directly it doesn't list the extension and doesn't need the flag; asking for an extension that isn't listed would
  fail `vkCreateInstance`. That's why enabling it is conditional and not just "on macOS".
- **Device:** `VK_KHR_portability_subset` is enabled whenever the device advertises it, as the spec requires.

**Conv path:** MoltenVK has no `VK_KHR_cooperative_matrix` or `VK_NV_cooperative_matrix2` (checked in the LWJGL
3.4.3 and MoltenVK 1.4.2 binaries), so `caps.khrUsable()` and `caps.nv2Usable()` are false and `VulkanOps` picks
**F32**: `conv_f32` with fp32 activations, plus the fp32 modulation, pixelnorm, resample, attention and split-K
reduce shaders. On the RTX 5070 Ti, forcing that selection with `-Pterraindiffusion.vulkan.coopmat=false` picks F32
and passes, with the same accuracy and speed as `vulkan-f32`.

## Shaders vs Metal (SPIRV-Cross, checked here)

`tools/apple/spirv_to_msl.sh` translates every shipped `.spv` to MSL the way MoltenVK does: MSL 3.0, bindings 0–4 to
`buffer(0..4)`, push constants to `buffer(8)`, simdgroup size 32. On macOS it also compiles each result with
`xcrun metal`. Result with SPIRV-Cross git 41c2648:

| shader | MSL | threadgroup mem | threads | used on MoltenVK |
|---|---|---|---|---|
| conv_f32 | ok | 8 KB | 256 | yes |
| conv_splitk_reduce | ok | 0 | 256 | yes |
| attention | ok | 16.3 KB | 64 | yes |
| modulation | ok | 13 KB | 256 | yes |
| pixelnorm | ok | 0 | 256 | yes |
| resample | ok | 0 | 256 | yes |
| `*_f16` variants of the above | ok | same | same | no (fp16 activations are only used with coopmat paths) |
| conv_cm_khr, conv_cm_khr_direct | fail at MSL 3.0: "Cooperative matrices require MSL 3.1" | – | – | no (no coopmat extension) |
| conv_cm_nv2, conv_cm_nv2t | fail: NV coopmat2 / tensor addressing unsupported | – | – | no (NVIDIA only) |

Every shader MoltenVK would run is under Metal's 32 KB threadgroup limit and uses ≤256 threads, with no subgroup
ops, atomics or 64-bit types, at most 5 storage buffers and a ≤64-byte push-constant block. The `_f16` shaders only
need `storageBuffer16BitAccess`. **No shader needed changes.** The only check left is the real Metal compile and
each pipeline's `maxTotalThreadsPerThreadgroup` (register pressure can push it below 256), which only a Mac can do.

## Results on a Mac (2026-12-10)

Apple M5 (4P + 6E CPU cores, 10-core GPU), MacBook Pro Mac17,2, 32 GB, macOS 27.2.1, JDK 21.0.13 (Homebrew).
No Xcode, only the Command Line Tools. No Minecraft install: the lwjgl-vulkan natives jars came from the Linux box.

1. **Metal compile.** Every shader MoltenVK uses compiles at runtime with the Metal framework
   (`tools/apple/mslcheck.swift`, which `spirv_to_msl.sh` uses when `xcrun metal` is missing). Every pipeline
   reports `maxTotalThreadsPerThreadgroup` = 1024 and SIMD width 32, so register pressure is no issue.
   `conv_cm_*` fail translation, as expected.
2. **MoltenVK from Minecraft's LWJGL 3.4.3 jar, loaded directly.** All cases OK, F32 path:
   `api=1.3 subgroup=32[4..32] shmem=32KB fp16=true storage16=true KHR_coopmat=false`. Accuracy is the same as F32
   on Linux: coarse 4.8e-6, base_b1 2.3e-4, base 2.5e-4, base_b4 1.7e-4, decoder 1.5e-5.
3. **Homebrew `vulkan-loader` 1.4.350 + `molten-vk` 1.4.1.** Same results. MoltenVK is enumerated, so the
   portability flag works. Not run under the validation layer (not installed).
4. **Jar path outside the game.** With the `natives-macos-arm64` jar on the classpath, `MoltenVk.candidates`
   extracts the dylib once to `<cache>/0ff7685e584df2de/libMoltenVK.dylib` and reuses it on the next lookup.
   - The copy is byte-identical, `codesign -v` passes, and it has no quarantine xattr (only `com.apple.provenance`).
   - Without the jar there are no candidates.
   - nnTest on the extracted copy passes.

**Speed** (ms, min of 6, two repetitions within ~2%, run back to back on a machine with a background load of ~5):

| case | MoltenVK F32 | Accelerate, Java tiles (default) | Accelerate, BLAS threads | Java kernel |
|---|---|---|---|---|
| coarse | 20 | 20 | 30 | 68 |
| base_b1 | 151 | 193 | 174 | 580 |
| base B=3 | 430 | 503 | 482 | 1775 |
| base_b4 | 567 | 633 | 615 | 2447 |
| decoder | 263 | 346 | 423 | 1158 |

- **MoltenVK is the fastest backend, but not by much.** The biggest convs reach about 0.9 TFLOPS, roughly 20% of
  the GPU's fp32 peak. That's the same efficiency the scalar `conv_f32` kernel gets on the RTX 5070 Ti, so it isn't
  MoltenVK overhead.
  - Profile for base B=3: conv 636 ms, split-K reduce 28 ms, everything else < 6 ms.
  - The first run of a plan costs about 2 s: MoltenVK compiles MSL and builds pipelines.
  - Uploading the base weights takes 1.4–2 s.
- **Where more speed would come from:** `simdgroup_matrix`, or the M5's per-core neural accelerators through Metal
  4 tensor ops. Neither is reachable through MoltenVK 1.4.x, which has no `VK_KHR_cooperative_matrix`. SPIRV-Cross
  can already emit KHR coopmat as MSL 3.1, so a later MoltenVK may expose it, and then `conv_cm_khr` would apply.
- **Accelerate is 2.9–3.5× the Java kernel and within 1.0–1.3× of the GPU.** That's a good fallback for
  dedicated servers and pre-26.2 clients.
- **Accelerate threading.** With Java-pool tiles (now `auto`'s choice for Accelerate too):
  - coarse is 33% faster and the decoder 18% faster than with Accelerate's own threading;
  - base is 4–10% slower.
  
  A latent tile costs 2 base calls plus 1 decoder call, and coarse runs 20 steps, so Java tiles come out ahead
  overall.
- **Thread count.** An earlier, noisier sweep found 4–6 threads as fast as 8 or faster. The matrix units are
  shared per cluster, so beyond about 6 threads only im2col and the epilogue gain. The default stays as is.

## Linux: unchanged

`nnTest` on the RTX 5070 Ti after the changes (min ms of 5; relRMS vs the ONNX Runtime reference, same as NN_OPT.md):

| case | NV2 (auto) | relRMS | F32 (`coopmat=false`, the MoltenVK selection) | relRMS |
|---|---|---|---|---|
| coarse | 2.0 | 4.9e-4 | 3.4 | 4.9e-6 |
| base_b1 | 10.3 | 6.9e-4 | 26.5 | 2.3e-4 |
| base B=3 | 23.4 | 6.8e-4 | 69.5 | 2.5e-4 |
| base_b4 | 31.2 | 5.1e-4 | 90.9 | 1.7e-4 |
| decoder | 16.9 | 1.5e-3 | 42.7 | 1.5e-5 |

The Linux loader lists `VK_KHR_portability_enumeration`, so it's now enabled there too. The device list and
selection are unchanged. Server smoke test (`mc/verify.py`, 26.4 Fabric): PASS in 16.5 s, `Vulkan: NVIDIA GeForce
RTX 5070 Ti, NV2`.

## Optional: CPU GEMMs through a system BLAS (`inference.cpu_blas`, default `auto`)

This is for when inference runs on the CPU: older Minecraft releases on a Mac, dedicated servers, and machines with
no Vulkan. `nn/cpu/Blas.java` loads a CBLAS with JNA:
- macOS: Accelerate, whose `cblas_sgemm` uses the AMX/SME matrix units;
- elsewhere: OpenBLAS, MKL or BLIS.

`CpuOps` then does its convolutions this way:
- im2col into native memory over the pixels of the whole batch;
- `sgemm` with the folded `[cout][K]` weights as is (row-major, no transposes);
- the fused epilogue in Java.

Values:
- `off` (default): the Java kernel, as before.
- `auto`: use a BLAS if one is found. Under `auto` only a library that identifies as optimized is accepted. The
  reference netlib `libcblas` took 4.8 s for a coarse forward, against 75 ms for the Java kernel.
- `on`: like `auto`, but an error if none is found.
- a path to a CBLAS library.

Each library must pass a small `sgemm` self-test before use. Threading: by default the Java pool runs tiles of
single-threaded calls (OpenBLAS/MKL/BLIS are set to 1 thread; Accelerate can't be, and is still faster this way).
`-Dterraindiffusion.cpu.blasThreading=java|blas` overrides this.

Measured on a Ryzen 9 5950X, 30 threads, OpenBLAS 0.3.34, min of 5 runs, on a shared machine:

| case | Java kernel (ms) | OpenBLAS (ms) | speedup |
|---|---|---|---|
| coarse | 74.9 | 35.9 | 2.1× |
| base_b1 | 619.8 | 350.9 | 1.8× |
| base B=3 | 1663.6 | 836.9 | 2.0× |
| base_b4 | 2564.0 | 1152.2 | 2.2× |
| decoder | 1179.6 | 767.3 | 1.5× |

- Accuracy is identical to the Java kernel: relRMS 5.7e-5 / 2.3e-4 / 2.6e-4 / 1.6e-4 / 2.5e-4.
- MKL 2026.2 (16 threads) was similar to OpenBLAS. The ILP64 build and the explicit netlib path also pass.
- With BLAS's own threading, OpenBLAS was slower than the Java kernel on the loaded machine: its spinning barriers
  stall when cores are oversubscribed. That's why OpenBLAS/MKL/BLIS run single-threaded tiles on the Java pool.
- Accelerate's thread count can't be set, but Java-pool tiles still beat one big call on its own threads on the
  M5 (above), so `auto` uses them there too.

Test with `./gradlew nnTest -Pterraindiffusion.cpu.blas=<auto|path> -PnnArgs="… cpu-blas …"`.

## Mac checklist

Record the chip, macOS version and Minecraft version with each result.

```bash
export JAVA_HOME=$(/usr/libexec/java_home -v 21)       # brew install openjdk@21
brew install shaderc spirv-cross                          # glslc for compileShaders; spirv-cross for step 1
                                                          # (Xcode optional: without it step 1 compiles via Metal at runtime)
D=/tmp/terrain-diffusion-mc                               # weights in $D/st, references in $D/ref (NN_OPT.md "How to test")
```

1. **Metal compile of the shaders** (expected: everything except `conv_cm_*` says "MSL ok, metal ok"):
   ```bash
   ./gradlew compileShaders && tools/apple/spirv_to_msl.sh spirv-cross $D/msl
   ```
2. **MoltenVK from Minecraft's LWJGL jar, no SDK installed** (expected: log `Using MoltenVK from …`, conv path F32,
   all cases OK):
   ```bash
   J=$(find ~/Library/Application\ Support/minecraft/libraries/org/lwjgl/lwjgl-vulkan -name '*natives-macos-arm64.jar' | head -1)
   unzip -o "$J" 'macos/*' -d $D/lwjgl
   ./gradlew nnTest -q -Pterraindiffusion.vulkan.library=$D/lwjgl/macos/arm64/org/lwjgl/vulkan/libMoltenVK.dylib \
     -PnnArgs="$D/st $D/ref vulkan coarse base_b1 base base_b4 decoder --iters 5"
   ```
   If a pipeline fails to create, check the shader's `maxTotalThreadsPerThreadgroup` (above) and the
   `MVK_CONFIG_LOG_LEVEL=3` output.
3. **Through the Khronos loader** (`brew install molten-vk vulkan-loader`, or the LunarG SDK). Expected: the same
   results, with the portability flag enabled. Also run once with
   `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` (SDK) and check that it reports no errors:
   ```bash
   ./gradlew nnTest -q -PnnArgs="$D/st $D/ref vulkan coarse base_b1 base base_b4 decoder --iters 5"
   ./gradlew nnTest -q -Pterraindiffusion.vulkan.profile=true -PnnArgs="$D/st $D/ref vulkan base --iters 3"
   ```
4. **In game**, on a 26.2+ client (Fabric or NeoForge) with no SDK installed:
   - The log must show `Terrain diffusion inference backend: Vulkan: Apple M…, F32`.
   - `terrain-diffusion-vulkan-models/natives/moltenvk/…/libMoltenVK.dylib` must exist, unless LWJGL's extracted copy
     was used. That copy only exists if the game itself uses Vulkan.
   - Create a world and fly around.
   - Then repeat on a pre-26.2 client: expect the CPU fallback warning.
5. **CPU fallback with Accelerate** (expected: OK; compare speeds):
   ```bash
   ./gradlew nnTest -q -PnnArgs="$D/st $D/ref cpu coarse base decoder --iters 4"
   ./gradlew nnTest -q -Pterraindiffusion.cpu.blas=auto -PnnArgs="$D/st $D/ref cpu-blas coarse base decoder --iters 4"
   ./gradlew nnTest -q -Pterraindiffusion.cpu.blas=auto -Pterraindiffusion.cpu.blasThreading=java -PnnArgs="$D/st $D/ref cpu-blas base --iters 4"
   ```
   `inference.cpu_blas=auto` is the default; if Accelerate turns out slower than the Java kernel, use `off` on macOS.
6. Write the numbers into this file.
