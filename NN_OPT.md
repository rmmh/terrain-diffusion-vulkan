# Native inference backends (Vulkan + CPU): state and optimization handoff

Goal: drop the ONNX Runtime / CUDA / DirectML / CoreML dependency entirely. The three
terrain-diffusion UNets run on a **Vulkan compute backend driven through JNA**, with a **pure-Java CPU
fallback**. Both backends need to get close to ONNX Runtime CUDA speed, and the CPU one close to ONNX Runtime CPU.

Status (2026-12-10): both backends are **numerically correct** against ONNX Runtime and wired into the mod.
On the RTX 5070 Ti, the Vulkan `VK_NV_cooperative_matrix2` path is **faster than ORT CUDA on every shape the pipeline uses**
(see the numbers below). The portable `VK_KHR_cooperative_matrix` path (the AMD RDNA3+/Intel route) is now about 1.5× NV2
on NVIDIA (down from 2.3×) and untested on other vendors. The pure-Java CPU backend is now within **1.05–1.6× of ORT CPU**
(down from ~13× slower — an **8.1–9.4× speedup**).

---

## Why

- The `-cuda` build failed on the user's machine (Arch Linux, CUDA 13.5, cuDNN 9, RTX 5070 Ti / Blackwell sm_120):
  ORT 1.20's CUDA EP links `libcublasLt.so.12`, which doesn't exist alongside CUDA 13. Error in log:
  `Failed to load library libonnxruntime_providers_cuda.so ... libcublasLt.so.12: cannot open shared object file`.
- Stopgap applied (uncommitted): `build.gradle` now uses ORT **1.32.0**, whose GPU jar links CUDA 13 and
  ships sm_120a cubins. `OnnxModel` keys its optimized-model cache on `env.getVersion()`. Verified working
  in a dedicated server (`Terrain diffusion inference: CUDA`). This stays in place only until the native backends replace ORT.
- The long-term goal is one jar that works on any GPU vendor or OS with no CUDA/cuDNN install.

## Model facts

All three models are EDM2-style magnitude-preserving UNets (`EDMUnet2D` in the upstream repo
`~/src/terrain-diffusion`, files `terrain_diffusion/models/{edm_unet,unet_block,mp_layers}.py`).
Weights come from HF **`xandergos/terrain-diffusion-30m` @ `9ef8030cb805b433b98ec25c5dddefbac07a9e26`**
(`{coarse,base,decoder}_model/{config.json,diffusion_pytorch_model.safetensors}`, all F32, ~1.14 GB total,
about half the size of the ONNX files). Don't parse weights out of the ONNX files: the exporter mangles
initializer names (`onnx::Div_934`) and stores every weight twice.

| model | config | runtime shape (pipeline) | calls | GFLOP/forward |
|---|---|---|---|---|
| coarse | 128ch, mults [1], 2 layers/block, 5 `float` conds (MPFourier), no attention | 1×11×64×64 | 20 steps per coarse tile (rare) | 21.5 |
| base | 192ch, mults [1,2,3,4], 3 layers/block, 1 `tensor` cond (58), mid-block attention only (12 heads × 64, 8×8 = 64 tokens) | **B×5×64×64, B ≤ 4** | 2 per latent tile | 193/sample (580 at B=3) |
| decoder | 64ch, mults [1,2,3,4], 3 layers/block, no conds, no attention | 1×5×256×256 | 1 per 256² decoder tile | 344 |

Semantics that are easy to get wrong (all handled in `nn/UNet.java`; verified against ORT):
- `mp_layers.normalize(w)` with `dim=None` normalizes over the **whole tensor**, not per output channel (this differs from
  the original EDM2). Folded weight = `w / (1e-4 + ||w||/sqrt(N)) * gain / sqrt(fan_in)`. Gains are `emb_gain` per block
  (on `emb_linear`) and `out_gain` (on `out_conv`).
- `attn_resolutions` [8,16] are relative to `image_size`=512, so base only has attention in `dec.64x64_in0` (the mid block).
- Input gets a constant ones channel appended (acts as bias). Resample "down" = `x[:,:,::2,::2]`, "up" = nearest 2×.
- `noise_fourier` is a positional embedding (`fourier_scale: "pos"`) using stored `freqs`; float conds use MPFourier
  (`cos(x*f+phase)*sqrt2`) with no SiLU after the linear; tensor conds do get mp_silu.
- Everything is clipped to ±256 at block end; `concat_balance` 0.5, `res_balance`/`attn_balance` 0.3.

## Code layout (new, all under `src/main/java/com/github/xandergos/terraindiffusionmc/nn/`)

- `Safetensors.java`: header and tensor reader.
- `UNetConfig.java`: diffusers config parsing; rejects unsupported options.
- `ConvWeight.java`: folded `[cout][cin][k][k]` weight; `backendData` slot (currently unused).
- `UNet.java`: architecture, weight loading/folding, CPU-side embedding network (Fourier features plus a few
  small linears, about 0.5 ms), and the forward pass written against `Ops`. It calls `ops.begin(PlanKey(model,n,h,w))` / `end()`.
- `Modulation.java`: all blocks' `emb_linear` weights stacked into one `[rows][emb]` matrix, with segments padded to
  128 rows (256-byte aligned even for fp16). `ops.modulation(emb)` computes every block's scale `c = W e + 1; c /= rms(c)` in one op (on the GPU in Vulkan);
  `convModSilu` then reads its segment. The per-block CPU computation used to cost 27 ms per base forward.
- `Ops.java`: backend interface. Primitives plus **fused forms** the UNet uses directly:
  `concatView` (virtual concat), `modulation` + `convModSilu` (conv → ×per-(n,c) scale → mp_silu),
  `convResidual` (conv → mp_sum with residual → clip). `conv(..., siluInput)` fuses mp_silu on the input.
- `cpu/CpuOps.java`: pure-Java backend (ForkJoin pool; L1-blocked im2col + 4×2 `Math.fma` micro-kernel using separate 0-offset `float[]` rows so C2 SuperWord emits 256-bit AVX2 FMA; weights lazily packed to `[cout/4][K][4]` via `ConvWeight.backendData`; cross-batch pixel tiling; fused virtual concat, input SiLU, modSilu, and residual+clip; fast minimax `mpSilu`; parallel `pixelNorm`; tensor buffer pooling via `release()`).
- `vk/Struct.java`: native struct builder (natural alignment) for JNA.
- `vk/VulkanDevice.java`: instance (Vulkan 1.3 if the loader has it) and device/queue (prefers a compute-only queue family,
  which is async compute alongside MC rendering), buffers, pipelines (one shared descriptor-set layout of 5 storage buffers
  plus a 64-byte push-constant block; specialization constants supported), descriptor sets, command buffers, submit/wait,
  and timestamp queries. Calls Vulkan through **JNA**, which Minecraft ships on both client and dedicated server (5.17.0).
  LWJGL isn't on the dedicated server, so it wasn't used.
  **Capability detection (`Caps`, logged at startup):** device extensions; a `Features2` chain (16-bit storage, float16,
  Vulkan memory model, `VK_KHR_cooperative_matrix`, `VK_NV_cooperative_matrix2`); a `Properties2` chain (subgroup size,
  subgroup size control min/max, shared memory); `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` (picks the fp16×fp16+fp32
  subgroup shape that tiles 64×64×32, preferring 16×16×16); and `vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV`
  (workgroup-scope fp16/fp32 granularity and the required workgroup size). Only supported features are enabled at device
  creation. On the 5070 Ti: `KHR_coopmat=true(16x8x16) NV_coopmat2=true(wg=256 gran=32x32x16 flex=true)`.
  Struct offsets were verified against the C headers (a small `offsetof` program in `/tmp/terrain-diffusion-mc/c/`).
- `vk/VulkanOps.java`: conv path selection (`ConvPath` NV2 > KHR > F32, chosen automatically from `Caps`, falling back if
  pipeline creation fails), with weight upload in each path's layout and precision. Split-K: convs that would launch fewer than 256
  workgroups split K into up to 16 slices over `gl_WorkGroupID.z` (fp32 partials in the arena) and then run
  `conv_splitk_reduce.comp`, which applies the fused epilogue. Also: plan record/replay. The first forward per `PlanKey` records every op as a dispatch with its own
  descriptor set, allocates activations in a shared device **arena** (first-fit with release-driven reuse), gives
  per-call data (input, modulation scales, output) slots in a host-visible staging buffer, and bakes one command buffer.
  Later forwards with the same key only memcpy into staging slots and submit once. Weights go to one device buffer
  per model, **transposed to `[K][cout]`** for the conv kernel.
- `NnSelfTest.java`: validation and benchmark harness.
- Shaders: `src/main/glsl/*.comp`, compiled by the Gradle task `compileShaders` (needs `glslc` on PATH) to
  `build/generated/shaders/terrain-diffusion-mc/shaders/*.spv` (on the resource path).
  - `conv_f32.comp`: fused implicit-GEMM conv, fp32 SIMT, 64×64 tile (cout × pixels), BK=16, 256 threads, 4×4 per thread.
    Handles virtual concat (two inputs + scales), optional input mp_silu, epilogue 0/1/2 (none / modSilu / residual+clip),
    and split-K (flag bit 3). Weights fp32 `[K][cout]` with K = ci*taps + t.
  - `conv_cm_khr.comp`: `VK_KHR_cooperative_matrix`, subgroup scope. Spec constants: WG size, max subgroup size,
    TM/TN/TK, BM/BN/BK. Tiles are distributed over the runtime `gl_NumSubgroups`, so wave32/wave64 both work. Weights fp16
    `[K][cout]`, A and B staged through shared memory, and the accumulator spilled to shared memory for the epilogue.
  - `conv_cm_nv2.comp`: `VK_NV_cooperative_matrix2`, workgroup-scope 64×64×32 matrices. The A tile is loaded straight from
    global memory with a clamping `tensorLayoutNV` (weights fp16 `[cout][K]`). WG size = the device's
    `workgroupInvocations` for that shape.
  - `conv_common.glsl`: shared im2col stager and epilogue for the coopmat kernels. **K is tap-major there** (k = t*cin + ci):
    when cin and cA are multiples of BK (every layer except the first conv), each BK chunk has one tap and one concat
    source, so the gather is division-free with the pixel decode hoisted. That change alone was about 2× for the coopmat kernels.
  - `conv_cm_nv2t.comp`: the **default NV2 kernel**. Same as `conv_cm_nv2` but the epilogue runs on the accumulator with
    `coopMatPerElementNV` and the result is stored with `coopMatStoreTensorNV` (no shared-memory spill). It needs H·W % BN == 0
    (each pixel tile within one image) and the NV2 `cooperativeMatrixPerElementOperations` feature. BM/BN are spec constants,
    selected per layer by `VulkanOps.convImpl`, with pipelines cached per (BM, BN). `conv_cm_nv2.comp` remains the fallback.
  - `conv_cm_khr_direct.comp`: dedicated **direct-mode** KHR shader (used when cout % 64 == 0, K % 32 == 0 and HW % 64 == 0,
    i.e. >95% of layers). Drops `As`/`Cs` shared memory (~6 KB vs ~26 KB for higher occupancy), pads `Bs` stride to `BN+8`
    to avoid shared-memory bank conflicts, and hoists `B` fragment loads outside the `tm` loop so each subgroup reuses `bm`
    across all output-channel tiles sharing the same `tn` (4× fewer `Bs` loads on NVIDIA/wave64, 2× on wave32/Intel).
    `conv_cm_khr.comp` remains the generic fallback.
  - **fp16 activations end to end** on both `NV2` and `KHR` paths (halving arena VRAM and activation read/write bandwidth):
    `conv_cm_*` and `conv_common.glsl` read/write `float16_t` activations (accumulating and running epilogues in fp32),
    paired with `conv_splitk_reduce_f16.comp`, `modulation_f16.comp`, `pixelnorm_f16.comp`, `resample_f16.comp`, and
    `attention_f16.comp`. The `F32` path keeps the fp32 shaders for GPUs without 16-bit storage.
- `tools/nn/`: `make_reference.py` (ORT reference generator), `flops.py`. `./gradlew exportInt8Weights` writes the shipped weights.
  `src/verify/java/.../OrtCudaBench.java` is the CUDA baseline (`./gradlew ortBench`). `tools/server_smoke_test.sh` runs the end-to-end test.

## How to test and benchmark

Scratch data lives under `/tmp/terrain-diffusion-mc/` (per the user's CLAUDE.md, temp files go there; it may be wiped).

```bash
# 1. Weights (pinned revision)
D=/tmp/terrain-diffusion-mc/st; R=9ef8030cb805b433b98ec25c5dddefbac07a9e26
for f in {coarse,base,decoder}_model/{config.json,diffusion_pytorch_model.safetensors}; do
  mkdir -p $D/$(dirname $f); curl -sfL -o $D/$f https://huggingface.co/xandergos/terrain-diffusion-30m/resolve/$R/$f; done
# 2. Reference outputs from ORT (ONNX models are in the user's Prism instance, or download from
#    HF xandergos/terrain-diffusion-30m-onnx @ ad2df557eca5645f588766101cf3bc3682455c3e)
python -m venv /tmp/terrain-diffusion-mc/venv && /tmp/terrain-diffusion-mc/venv/bin/pip install onnxruntime numpy
/tmp/terrain-diffusion-mc/venv/bin/python -I tools/nn/make_reference.py \
  "$HOME/.local/share/PrismLauncher/instances/Terrain Diffusion/minecraft/terrain-diffusion-models" /tmp/terrain-diffusion-mc/ref
# 3. Validate + time (backend: cpu | vulkan). Use JDK 21 for Gradle/Loom.
JAVA_HOME=/usr/lib/jvm/java-21-openjdk ./gradlew nnTest -q \
  -PnnArgs="/tmp/terrain-diffusion-mc/st /tmp/terrain-diffusion-mc/ref vulkan coarse base decoder --iters 5"
# 4. CUDA baseline (ONNX Runtime GPU 1.32, needs CUDA 13 + cuDNN 9 installed)
./gradlew ortBench -PortArgs=<onnx model dir>
```
Backends: `cpu`, `vulkan` (auto path), `vulkan-nv2`, `vulkan-khr`, `vulkan-f32`. Cases: `coarse`, `base` (B=3),
`base_b1`, `base_b4`, `decoder`. GPU profiling: add `-Pterraindiffusion.vulkan.profile=true`, which prints per-kernel-kind
totals and the top dispatches per plan (timestamp after each dispatch). Note that the split-K "reduce" rows appear to carry
about the same time as their conv slice, which looks like a timestamp-attribution artifact; trust the plan totals.
Other properties: `terraindiffusion.vulkan.device` (name substring), `terraindiffusion.vulkan.conv` (auto|nv2|khr|f32),
`terraindiffusion.vulkan.coopmat=false` (skip coopmat detection and enabling entirely).

Pass criterion in `NnSelfTest`: relative RMS < 1e-2. Errors: fp32 Vulkan 5e-6 / 2.5e-4 / 1.5e-5 (coarse/base/decoder);
CPU (fast minimax SiLU) 5.7e-5 / 2.6e-4 / 2.5e-4; fp16 coopmat + fp16 arena paths 4.9e-4 / 6.8e-4 / 1.5e-3.
Still worth judging visually through the terrain explorer once integrated.
The reference base case is B=3, and the pipeline uses B up to 4. Each distinct B records its own plan.

## Current numbers (RTX 5070 Ti, Ryzen 9 5950X 16C; steady-state wall time per forward, ms; all measured)

| model / shape | ORT CUDA 1.32 | **Vulkan NV2 (default)** | Vulkan KHR | Vulkan fp32 | ORT CPU | Java CPU |
|---|---|---|---|---|---|---|
| coarse 1×11×64² | 1.5 | **1.5** | 2.0 | 3.3 | 42 | **60** |
| base 1×5×64² | 12.6 | **9.6** | 13.7 | 26.4 | – | – |
| base 2×5×64² | 17.7 | **16.4** | 23.5 | 47.4 | – | – |
| base 3×5×64² | 23.8 | **22.4** | 35.0 | 68.7 | 968 | **1 540** |
| base 4×5×64² | 31.0 | **29.0** | 44.8 | 89.6 | – | – |
| decoder 1×5×256² | 18.0 | **13.6** | 20.3 | 41.2 | 901 | **948** |

(ORT CUDA numbers vary by about 5% run to run; earlier measurements were coarse 1.9 and decoder 18.8.)

Where it went (base b4, NV2): 41.8 ms (64×64 tiles with shared-memory spill, split-K under 256 workgroups) → 30.2 ms
(tiled kernel with register epilogue, split-K under 1024 workgroups). Sweep on the 5070 Ti (b1/b2/b3/b4/decoder):
- tileMax=64, split-K under 256: 10.4/19.1/24.1/34.1/15.0
- tileMax=128 (with tileMinWg 128/256/512): consistently worse, 34–45 ms at b4. Large workgroup-scope tiles hurt occupancy.
- tileMax=64, split-K under 512 / 768 / **1024** / 2048: b4 31.4 / 31.5 / **30.7** / 31.3. 1024 is the default for every path
  (KHR and fp32 also improved monotonically up to 1024).
Tunables (system properties, forwarded by `nnTest` via `-P`): `terraindiffusion.vulkan.splitkMinWg` (1024),
`.tileMax` (64), `.tileMinWg` (128, only relevant when tileMax=128), `.tiled` (false = old NV2 kernel),
`.khrSubgroupSize` (forces the KHR kernel's max-subgroup spec constant; 64 on NVIDIA exercises the wave64 tile distribution,
verified correct).

Earlier history (base b3): 149 ms (fp32 v1) → 99 (NV2) → 75 (tap-major division-free im2col) → 65 (split-K) → 36
(batched block scales) → 34 (modulation on the GPU) → 23.6 (tiled kernel + split-K under 1024).

### AMD / Intel (KHR path)
- `VK_KHR_cooperative_matrix` is exposed by RADV and AMDVLK on RDNA3/RDNA4 (WMMA). RDNA2 and older have no matrix units, so
  they get the fp32 kernel. Intel Arc exposes it via ANV. The chooser prefers 16×16×16 fp16→fp32 subgroup shapes (NVIDIA only
  offers 16×8×16 for fp32 accumulation, part of why KHR is slow there).
- AMD reports subgroupSize 64 with size control 32..64. The kernel sizes its per-subgroup tile array for `maxSubgroupSize`
  and distributes tiles over the runtime `gl_NumSubgroups`, so wave32 and wave64 both work. A possible tuning step is
  pinning `requiredSubgroupSize` (`VK_EXT_subgroup_size_control`) and comparing 32 vs 64 on real hardware.
- **Not yet run on AMD or Intel hardware.** For a non-NVIDIA driver check without hardware, Mesa's lavapipe implements
  `VK_KHR_cooperative_matrix` (package `vulkan-swrast` on Arch). It's correctness-only (CPU speed) and is excluded by device
  scoring, so select it with `-Dterraindiffusion.vulkan.device=llvmpipe`. The scoring would need a tweak to allow CPU-type devices when
  explicitly requested.

## Int8 weights (`nn/Int8Weights.java`, `inference.int8_weights`, default on)

Most conv weights are stored as int8 with one fp32 scale per 64 weights (symmetric absmax, groups along each output
channel's tap-major K) and expanded to the conv's working precision just before each conv: Vulkan by `expand_i8.comp`
into a temporary arena block (the largest layer, 21 MB, fits under the decoder's existing arena peak), the CPU into a
reused scratch buffer (BLAS layout or straight into the Java kernel's packed layout). Metal doesn't do it yet.

**What stays full precision**: the coarse model, the full-resolution (`512x512`) level, every `conv_skip`, and
`out_conv`. Chosen by quantizing one layer at a time (`-Dterraindiffusion.weightQuant=int8g64,model=M,only=LAYER`,
`nn/QuantSim.java`) and generating six 512x512 native windows of seed 1 (massif, coast, four others): the full-resolution
skip convs cost up to 4.9 m RMS each (0.07M params), the input conv 4.6 m, `out_conv` 1.8 m, full-resolution residual
convs up to 0.9 m; deep-level convs 0.13-0.26 m each; the whole decoder at most 0.34 m. int8 on the coarse model alone
costs 29 m. Per-channel scales (no groups) and fp8 e4m3 are much worse; int4 (even g32, deepest level only) triples the
error; MSE-optimal clipping makes int4 worse (outlier weights matter).

**Shipped weights**: one bundle, `terrain-diffusion-weights-int8.safetensors` (345 MB, asset of the
`models-int8-v1` release; `./gradlew exportInt8Weights`), holding all three models with conv weights pre-folded:
int8 + scales as above, the other conv weights fp16 (coarse: fp32), `emb_linear` fp16 (int8 there doubles the error to
3.0 m RMS, max 55 m), everything else fp32. The GPU keeps the modulation weights fp16 too (`modulation_w16*.comp`).
GPU weight memory is about 322 MB (was about 570 MB with the modulation weights).

**Result** (vs CPU fp32 over the six windows; 15 m per block at scale 2): fp16 1.153 m RMS, max 19.5 m; int8 1.502 m
RMS, max 13.9 m, no column off by a block. Vulkan weights 512 MB -> 292 MB (base 457 -> 259, decoder 50 -> 28), arena
unchanged at 108 MB. Speed (RTX 5070 Ti, NV2/KHR/F32): within -8..+5% per forward, mostly noise. CPU (5950X, 16
threads, interleaved A/B): MKL base +14% at batch 1, +3% at batch 3, decoder +-0 (~1-2% per chunk; expansion ~38 ms
per base forward); Java kernel base +4..9%, decoder +1..3% (expansion ~50 ms). CPU weight memory ~1.13 GB -> ~0.4 GB.

## Optimization TODO (rough priority)

### Vulkan
1. **KHR path speed** (what AMD/Intel run): cut from ~2.3× NV2 down to ~1.5× NV2 on NVIDIA via dedicated `conv_cm_khr_direct.comp`
   (drops `As`/`Cs` shared memory from 26 KB to 6 KB), `B` fragment reuse across `tm` rows, and `BS_STRIDE = BN + 8`. Next:
   profile on real RDNA3/Intel hardware, try `BN=128` at subgroup scope, and pin `requiredSubgroupSize`.
2. **im2col staging is the inner-loop cost** on every path: each B element is gathered from global memory (9× per input element
   for 3×3), and `exp()` for the input SiLU runs per gather. Note: double-buffering `Bs` regressed NV2/KHR on RTX 5070 Ti due
   to register pressure/occupancy; `BS_STRIDE = BN + 8` single-buffered won on both. Remaining options: have the producing conv
   emit a pre-activated fp16 copy (removes redundant `exp`), or use NV2 `coopMatLoadTensorNV` with a decode function.
3. ~~**fp16 activations end to end.**~~ Done for both `NV2` and `KHR` paths (halved arena VRAM and cut NV2 `base_b4` to 29.0 ms / `decoder` to 13.6 ms; `F32` keeps fp32 shaders).
4. Split-K reduce: fuse it (the last workgroup of each tile reduces, via an atomic counter) to drop the extra dispatch and barrier.
5. Fuse `down2`/`up2` into the following conv's input indexing (and the residual read), and fuse `pixelNorm`.
6. Barriers: there is a full compute→compute barrier between every dispatch. Independent ops (dec `conv_skip` vs `conv_res0`)
   could share one.
7. Submit overlap: one submit plus a fence wait per forward. The 20 coarse steps per tile could be batched into one command
   buffer if `EDMScheduler.step` moved to the GPU.
8. Tile/split thresholds were tuned on one GPU (70-SM class). Consider deriving them from the device (e.g. a short
   autotune on first use, cached per device name).

### CPU (Java)
- Rewritten with L1-blocked im2col + 4×2 `Math.fma` micro-kernel on 0-offset separate `float[]` rows (so HotSpot C2 SuperWord
  emits 256-bit AVX2 FMA — previously C2 fell back to scalar whenever offsets were dynamic or loop bodies exceeded `LoopUnrollLimit`),
  weights packed to `[cout/4][K][4]`, cross-batch pixel tiling, fused virtual concat / input SiLU / modSilu / residual+clip,
  fast minimax `mpSilu`, parallel `pixelNorm`, and `release()`-driven tensor buffer pooling.
- Now ~350–380 GFLOPS sustained end-to-end (8.1–9.4× faster: `coarse` 560 → 60 ms, `base` 13 000 → 1 530 ms, `decoder` 7 700 → ~950–1 070 ms,
  within 1.05–1.6× of ORT CPU).
- `CpuOps.attention` is still naive but tiny (64 tokens).

### Integration (done 2026-12-10)
- `pipeline/InferenceBackend` (process-wide, serialized): Vulkan via `VulkanOps.create`, or `CpuOps` when
  `inference.device=cpu` or Vulkan fails under `auto`. `inference.device=vulkan` makes a Vulkan failure fatal.
  `pipeline/NnModel` replaced `OnnxModel` with the same `runModel` signature. Models are uploaded eagerly at load and the
  host weight copies are then freed (`UNet.releaseHostWeights`), so the JVM heap no longer holds about 1.1 GB of weights.
- Config (`terrain-diffusion-vulkan.properties`): `inference.device=auto|vulkan|cpu`, `inference.vulkan_device`,
  `inference.vulkan_conv=auto|nv2|khr|f32`, `inference.cpu_threads`. `offload_models` is gone.
- Assets: `build.gradle` `modelAssets` maps local file names (`<m>_model.config.json`, `<m>_model.safetensors`,
  `world_pipeline_config.json`, `pipeline_data.json`) to (repo, revision, path), from `gradle.properties` `nn_model_*`
  and `pipeline_data_*`. The JSON assets are fetched at build time and bundled in the jar (`resource` in the manifest);
  the base and decoder weights come from this repo's `nn_int8_release` (WeightExport output, `./gradlew
  exportInt8Weights`, hashes in `gradle.properties`), with the original Hugging Face files as their `fullPrecision`
  alternative (`inference.int8_weights=false`); the coarse weights still come from Hugging Face.
- Build: one variant, `terrain-diffusion-vulkan-<ver>+<mc>.jar` of about 370 KB (was 400 MB with ONNX Runtime). ONNX Runtime is only in the
  `verify` source set (`./gradlew ortBench`). The DirectML jar, `CUDA_INSTALL.md` and the build-variant plumbing were removed.
- End-to-end: `tools/server_smoke_test.sh <server dir> <jar>` (hard 55 s cap). Last run: server ready in 12 s (models loaded
  and uploaded in 3.0 s, spawn found), a 64-chunk forceload in 5 s, PASSED in 19 s. The CPU backend isn't covered end to end
  (it would exceed the 1-minute budget at current Java speed).
- Shipped as a separate mod: id `terrain-diffusion-vulkan` (jar name, user config `config/terrain-diffusion-vulkan.properties`,
  models in `terrain-diffusion-vulkan-models/`, command `/td-explore`, explorer port 19802). The Java package
  (`com.github.xandergos.terraindiffusionmc`), mixin config names, bundled `terrain-diffusion-mc.properties` defaults and the
  data/asset namespace `terrain-diffusion-mc` (world preset `terrain-diffusion-mc:terrain_diffusion`) were deliberately
  kept to avoid git rename noise, so it can't be installed together with the original mod. Nothing migrates from the ONNX versions.
- Still open: macOS (MoltenVK support is in place but untested on hardware, see APPLE.md) and CPU backend speed (optional BLAS path: `inference.cpu_blas`, APPLE.md).

## Gotchas
- Gradle and Loom need **JDK 21** (`JAVA_HOME=/usr/lib/jvm/java-21-openjdk`); the system default is JDK 27.
- `glslc` must be on PATH for the build now (`shaderc` package / Vulkan SDK). Consider committing prebuilt SPIR-V or
  making the task optional for contributors without it.
- No Vulkan validation layers are installed on the dev box (`vulkan-validation-layers` isn't installed). Install them before deep kernel work;
  enable with `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`.
- The `VkPhysicalDeviceLimits` offsets in `VulkanDevice` were hand-computed (limits start at offset 296; maxStorageBufferRange is at +28).
  maxStorageBufferRange reads back correctly as 4095 MB on NVIDIA. Re-verify any additional limit offsets you add.
- Descriptor ranges are per tensor (activations and weights), so `maxStorageBufferRange` (as low as 128 MB on some GPUs)
  only limits single tensors. The largest is the decoder 256² concat input of about 50 MB at batch 1.
