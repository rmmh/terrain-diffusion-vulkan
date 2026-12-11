package com.github.xandergos.terraindiffusionmc.pipeline;

import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig;
import com.github.xandergos.terraindiffusionmc.nn.Ops;
import com.github.xandergos.terraindiffusionmc.nn.UNet;
import com.github.xandergos.terraindiffusionmc.nn.cpu.Blas;
import com.github.xandergos.terraindiffusionmc.nn.cpu.CpuOps;
import com.github.xandergos.terraindiffusionmc.nn.vk.VulkanOps;
import com.github.xandergos.terraindiffusionmc.Logs;
import org.slf4j.Logger;

/**
 * Process-wide neural network backend: Vulkan compute when available, otherwise the CPU backend (Java, with its
 * GEMMs on a system BLAS when one is available: see {@code inference.cpu_blas}).
 * All access is serialized; in practice inference runs on the single terrain-diffusion inference thread.
 */
public final class InferenceBackend {
    private static final Logger LOG = Logs.get(InferenceBackend.class);

    private static Ops ops;
    private static String description = "not initialized";

    private InferenceBackend() {
    }

    private static Ops ops() {
        if (ops == null) init();
        return ops;
    }

    private static void init() {
        String device = TerrainDiffusionConfig.inferenceDevice();
        if (!device.equals("cpu")) {
            try {
                // macOS: a MoltenVK copied out of Minecraft's LWJGL natives jar goes here (see VulkanDevice).
                com.github.xandergos.terraindiffusionmc.nn.vk.VulkanDevice.setNativeCacheDir(
                        ModelAssetManager.resolveAssetPath("natives"));
                VulkanOps.ConvPath path = VulkanOps.parsePath(TerrainDiffusionConfig.vulkanConvPath());
                VulkanOps v = VulkanOps.create(TerrainDiffusionConfig.vulkanDevice(), path);
                ops = v;
                description = "Vulkan: " + v.deviceName() + ", " + v.convPath();
            } catch (Throwable t) {
                if (device.equals("vulkan")) {
                    throw new IllegalStateException("inference.device=vulkan but Vulkan is unavailable: " + t
                            + ". Update your GPU driver, or set inference.device=auto to fall back to the CPU.", t);
                }
                LOG.warn("Vulkan unavailable ({}); falling back to CPU inference. Terrain generation will be much slower.",
                        t.toString());
            }
        }
        if (ops == null) {
            int threads = TerrainDiffusionConfig.cpuThreads();
            Blas blas = null;
            try {
                blas = Blas.load(TerrainDiffusionConfig.cpuBlas());
            } catch (RuntimeException | LinkageError e) {
                // inference.cpu_blas=on or an explicit library that can't be used.
                throw new IllegalStateException("inference.cpu_blas: " + e.getMessage()
                        + ". Set inference.cpu_blas=off to use the built-in CPU code.", e);
            }
            CpuOps cpu = new CpuOps(threads, blas);
            ops = cpu;
            description = "CPU, " + threads + " threads, " + cpu.describeKernel();
        }
        LOG.info("Terrain diffusion inference backend: {}", description);
    }

    /**
     * Where the backend caches a model's prepared weights, or null if it has no such cache (CPU). If the file exists,
     * the model can be loaded without its conv weight data.
     */
    public static synchronized java.nio.file.Path weightCacheFile(String modelName, java.nio.file.Path safetensors) {
        return ops() instanceof VulkanOps v ? v.weightCacheFile(modelName, safetensors) : null;
    }

    /** Human-readable backend description for logs, e.g. "Vulkan: NVIDIA GeForce RTX 5070 Ti, NV2". */
    public static synchronized String describe() {
        return description;
    }

    /**
     * Prepares a freshly loaded model: GPU backends upload its weights now (and the host copies are
     * dropped to save heap), so the first terrain request doesn't pay for it.
     */
    public static synchronized void prepare(UNet model) {
        prepare(model, null);
    }

    /** As {@link #prepare(UNet)}, using or writing a GPU backend's prepared-weight cache ({@link #weightCacheFile}). */
    public static synchronized void prepare(UNet model, java.nio.file.Path weightCache) {
        Ops o = ops();
        if (o instanceof VulkanOps v) {
            v.prepare(model, weightCache);
            model.releaseHostWeights();
        } else if (o instanceof CpuOps c) {
            c.prepare(model);
        }
    }

    public static synchronized float[] forward(UNet model, float[] x, int n, int h, int w,
                                               float[] noiseLabels, float[][] conds) {
        return model.forward(ops(), x, n, h, w, noiseLabels, conds);
    }

    public static synchronized void close() {
        if (ops instanceof AutoCloseable c) {
            try {
                c.close();
            } catch (Exception e) {
                LOG.warn("Error closing inference backend: {}", e.toString());
            }
        }
        ops = null;
        description = "not initialized";
    }
}
