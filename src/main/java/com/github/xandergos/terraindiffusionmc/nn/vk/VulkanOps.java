package com.github.xandergos.terraindiffusionmc.nn.vk;

import com.github.xandergos.terraindiffusionmc.nn.ConvWeight;
import com.github.xandergos.terraindiffusionmc.nn.Half;
import com.github.xandergos.terraindiffusionmc.nn.Int8Weights;
import com.github.xandergos.terraindiffusionmc.nn.Modulation;
import com.github.xandergos.terraindiffusionmc.nn.Ops;
import com.github.xandergos.terraindiffusionmc.nn.Tensor;
import com.github.xandergos.terraindiffusionmc.nn.UNet;
import com.github.xandergos.terraindiffusionmc.Logs;
import org.slf4j.Logger;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * Vulkan implementation of {@link Ops}.
 *
 * <p>The first forward pass for a given {@link UNet.PlanKey} is recorded into a {@link Plan}: every op
 * becomes a dispatch with its own descriptor set, activations are placed in a shared device arena
 * (reusing memory as tensors are released), and per-call data (inputs, modulation scales, outputs)
 * gets a slot in a host-visible staging buffer. The plan is baked into a command buffer once.
 * Subsequent forward passes with the same key replay it: the network code issues the same calls, which
 * only copy new data into the staging slots, and the download submits the command buffer.
 */
public final class VulkanOps implements Ops, AutoCloseable {

    private static final Logger LOG = Logs.get(VulkanOps.class);
    private static final String SHADER_DIR = "/terrain-diffusion-mc/shaders/";
    private static final long ALIGN = 256;

    /** Convolution kernel implementations, fastest first. */
    public enum ConvPath {
        /** VK_NV_cooperative_matrix2 workgroup-scope fp16 tensor cores; weights fp16 [cout][K]. */
        NV2,
        /** VK_KHR_cooperative_matrix subgroup-scope fp16 tensor cores; weights fp16 [K][cout]. */
        KHR,
        /** Portable fp32 SIMT kernel; weights fp32 [K][cout]. */
        F32
    }

    /** Workgroup tile of every conv kernel (output channels x pixels). */
    private static final int CONV_BM = 64, CONV_BN = 64, CONV_BK = 32;

    private final VulkanDevice dev;
    private final ConvPath convPath;
    private final boolean fp16Act;
    private final int actBytes;
    private final long pConv, pConvKhrDirect, pSplitKReduce, pPixelNorm, pResample, pAttention, pModulation, pModulationW16,
            pExpand;

    /** Split-K kicks in when a conv would launch fewer workgroups than this. */
    private static final int SPLITK_MIN_WORKGROUPS = Integer.getInteger("terraindiffusion.vulkan.splitkMinWg", 1024);
    /** Tiled NV2 path: use the largest tile that still launches at least this many workgroups. */
    private static final int TILE_MIN_WORKGROUPS = Integer.getInteger("terraindiffusion.vulkan.tileMinWg", 128);
    /**
     * Tiled NV2 path: largest tile edge. 128-wide tiles were measured slower than 64x64 + split-K on an
     * RTX 5070 Ti (occupancy), so they are opt-in.
     */
    private static final int TILE_MAX = Integer.getInteger("terraindiffusion.vulkan.tileMax", 64);
    private final Map<Long, Long> tiledPipelines = new HashMap<>();
    private boolean tiled;
    private static final int SPLITK_MAX_SLICES = 16;
    /** Split-K slices are multiples of this many K elements (a multiple of every kernel's BK). */
    private static final int SPLITK_GRANULE = 32;
    private final VulkanDevice.Buffer dummy;

    private final Map<UNet, ModelWeights> modelWeights = new IdentityHashMap<>();
    private final Map<Object, Plan> plans = new HashMap<>();

    private VulkanDevice.Buffer arena;
    private int arenaGeneration;

    // Current forward pass.
    private Plan plan;
    private boolean recording;
    private int cursor;

    // =====================================================================================

    private enum Res { ARENA, STAGING, WEIGHTS, MOD_WEIGHTS, MOD_SEGMENTS, DUMMY }

    private record Bind(Res res, long offset, long range, ModelWeights weights) {
        static final Bind NONE = new Bind(Res.DUMMY, 0, ALIGN, null);
    }

    private sealed interface Cmd permits Dispatch, Copy {}

    private record Dispatch(String label, long pipeline, Bind[] binds, byte[] push, int gx, int gy, int gz) implements Cmd {}

    private record Copy(Res src, long srcOffset, Res dst, long dstOffset, long size) implements Cmd {}

    /** Arena allocation. */
    private record Act(long offset, long bytes) {}

    /** A not-yet-materialized channel concatenation. */
    private record ConcatV(Tensor a, float sa, Tensor b, float sb) {}

    private record Slot(long offset, int count, boolean fp16) {}

    private record OpRec(String kind, Object ref, Tensor result, Slot slot) {}

    private final class ModelWeights {
        final VulkanDevice.Buffer buffer;
        final Map<ConvWeight, long[]> ranges = new IdentityHashMap<>(); // {offset, bytes}
        /** Int8 weights (Int8Weights): {offset of the fp32 scales within the range}; the int8 values come first. */
        final Map<ConvWeight, long[]> quant = new IdentityHashMap<>();
        final Modulation modulation;
        final VulkanDevice.Buffer modWeights;  // [E][rows], fp32 or (modHalf) fp16
        final boolean modHalf;
        final VulkanDevice.Buffer modSegments; // int [segments][2]

        ModelWeights(UNet model, Path cacheFile) {
            modulation = model.modulation();
            Modulation m = modulation;
            float[] wt = new float[m.weight.length];
            for (int r = 0; r < m.rows; r++)
                for (int k = 0; k < m.emb; k++) wt[k * m.rows + r] = m.weight[r * m.emb + k];
            modHalf = Int8Weights.halfModulation(model.name());
            if (modHalf) {
                short[] h = toHalf(wt);
                long bytes = align(2L * h.length);
                modWeights = dev.createDeviceBuffer(bytes);
                try (VulkanDevice.Buffer staging = dev.createHostBuffer(bytes)) {
                    staging.mapped.write(0, h, 0, h.length);
                    dev.runOnce(rec -> rec.copy(staging.handle, 0, modWeights.handle, 0, bytes));
                }
            } else {
                modWeights = uploadFloats(wt);
            }
            int[] segs = new int[2 * m.segments()];
            for (int i = 0; i < m.segments(); i++) {
                segs[2 * i] = m.segStart[i];
                segs[2 * i + 1] = m.segLen[i];
            }
            modSegments = dev.createDeviceBuffer(4L * segs.length);
            try (VulkanDevice.Buffer staging = dev.createHostBuffer(4L * segs.length)) {
                staging.mapped.write(0, segs, 0, segs.length);
                dev.runOnce(rec -> rec.copy(staging.handle, 0, modSegments.handle, 0, 4L * segs.length));
            }

            List<ConvWeight> ws = model.convWeights();
            int elem = convPath == ConvPath.F32 ? 4 : 2;
            long total = 0;
            for (ConvWeight w : ws) {
                long bytes = (long) elem * w.numel();
                if (Int8Weights.applies(model.name(), w)) {
                    long qBytes = align(w.numel());
                    quant.put(w, new long[]{qBytes});
                    bytes = qBytes + 4L * w.cout * (w.cin * w.k * w.k / Int8Weights.GROUP);
                }
                ranges.put(w, new long[]{total, bytes});
                total += align(bytes);
            }
            buffer = dev.createDeviceBuffer(total);
            // Upload in chunks through a host-visible staging buffer, in the layout the conv path expects.
            long chunk = Math.min(total, 64L << 20);
            for (ConvWeight w : ws) chunk = Math.max(chunk, align(ranges.get(w)[1]));
            boolean fromCache = ws.stream().anyMatch(w -> w.data == null);
            if (fromCache) {
                uploadFromCache(cacheFile, total, chunk);
                return;
            }
            FileChannel cacheOut = null;
            Path cacheTmp = null;
            if (cacheFile != null) {
                try {
                    Files.createDirectories(cacheFile.getParent());
                    cacheTmp = Files.createTempFile(cacheFile.getParent(), cacheFile.getFileName().toString(), ".tmp");
                    cacheOut = FileChannel.open(cacheTmp, StandardOpenOption.WRITE);
                } catch (IOException e) {
                    LOG.warn("Can't write the weight cache {}: {}", cacheFile, e.toString());
                    cacheTmp = null;
                }
            }
            try (VulkanDevice.Buffer staging = dev.createHostBuffer(chunk)) {
                int i = 0;
                while (i < ws.size()) {
                    long used = 0;
                    long dstStart = ranges.get(ws.get(i))[0];
                    int j = i;
                    while (j < ws.size() && used + align(ranges.get(ws.get(j))[1]) <= chunk) {
                        ConvWeight w = ws.get(j);
                        long[] qr = quant.get(w);
                        if (qr != null) {
                            Int8Weights.Quantized q = Int8Weights.quantize(w);
                            byte[] b = layoutBytes(q.q, w);
                            staging.mapped.write(used, b, 0, b.length);
                            staging.mapped.write(used + qr[0], q.scales, 0, q.scales.length);
                        } else switch (convPath) {
                            case F32 -> {
                                float[] t = transposeKxCout(w);
                                staging.mapped.write(used, t, 0, t.length);
                            }
                            case KHR -> {
                                short[] t = toHalf(tapMajorKxCout(w));
                                staging.mapped.write(used, t, 0, t.length);
                            }
                            case NV2 -> {
                                short[] t = toHalf(tapMajorCoutxK(w));
                                staging.mapped.write(used, t, 0, t.length);
                            }
                        }
                        used += align(ranges.get(w)[1]);
                        j++;
                    }
                    long size = used;
                    dev.runOnce(rec -> rec.copy(staging.handle, 0, buffer.handle, dstStart, size));
                    if (cacheOut != null) {
                        try {
                            ByteBuffer bytes = staging.mapped.getByteBuffer(0, size);
                            long pos = dstStart;
                            while (bytes.hasRemaining()) pos += cacheOut.write(bytes, pos);
                        } catch (IOException e) {
                            LOG.warn("Can't write the weight cache {}: {}", cacheFile, e.toString());
                            closeQuietly(cacheOut);
                            cacheOut = null;
                        }
                    }
                    i = j;
                }
            }
            if (cacheOut != null) {
                try {
                    cacheOut.truncate(total);
                    cacheOut.force(false);
                    cacheOut.close();
                    // Atomic, so servers starting together never read a half-written cache.
                    Files.move(cacheTmp, cacheFile, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
                    LOG.info("Wrote prepared weight cache {}", cacheFile.getFileName());
                    cacheTmp = null;
                    deleteStaleCaches(cacheFile, model.name());
                } catch (IOException e) {
                    LOG.warn("Can't write the weight cache {}: {}", cacheFile, e.toString());
                    closeQuietly(cacheOut);
                }
            }
            if (cacheTmp != null) {
                try {
                    Files.deleteIfExists(cacheTmp);
                } catch (IOException ignored) {
                    // best effort
                }
            }
        }

        /** Streams a prepared-weight cache file (the device buffer's exact image) into the device buffer. */
        private void uploadFromCache(Path file, long total, long chunk) {
            try (FileChannel in = FileChannel.open(file, StandardOpenOption.READ);
                 VulkanDevice.Buffer staging = dev.createHostBuffer(chunk)) {
                if (in.size() != total) throw new IOException("size " + in.size() + ", expected " + total);
                for (long off = 0; off < total; off += chunk) {
                    long size = Math.min(chunk, total - off);
                    ByteBuffer dst = staging.mapped.getByteBuffer(0, size);
                    long pos = off;
                    while (dst.hasRemaining()) {
                        int n = in.read(dst, pos);
                        if (n < 0) throw new IOException("unexpected end of file");
                        pos += n;
                    }
                    long o = off;
                    dev.runOnce(rec -> rec.copy(staging.handle, 0, buffer.handle, o, size));
                }
            } catch (IOException e) {
                buffer.close();
                modWeights.close();
                modSegments.close();
                throw new UncheckedIOException("Bad weight cache " + file, e);
            }
        }

        void close() {
            buffer.close();
            modWeights.close();
            modSegments.close();
        }

        Bind bind(ConvWeight w) {
            long[] r = ranges.get(w);
            if (r == null) throw new IllegalStateException("Weight not uploaded: " + w.name);
            return new Bind(Res.WEIGHTS, r[0], r[1], this);
        }
    }

    /** Int8 values in canonical [cout][cin][taps] order -> the conv path's layout (as the fp16/fp32 converters). */
    private byte[] layoutBytes(byte[] src, ConvWeight w) {
        int taps = w.k * w.k, K = w.cin * taps;
        byte[] t = new byte[src.length];
        for (int co = 0; co < w.cout; co++)
            for (int ci = 0; ci < w.cin; ci++)
                for (int tp = 0; tp < taps; tp++) {
                    int d = switch (convPath) {
                        case NV2 -> co * K + tp * w.cin + ci;
                        case KHR -> (tp * w.cin + ci) * w.cout + co;
                        case F32 -> (ci * taps + tp) * w.cout + co;
                    };
                    t[d] = src[(co * w.cin + ci) * taps + tp];
                }
        return t;
    }

    private VulkanDevice.Buffer uploadFloats(float[] data) {
        VulkanDevice.Buffer buf = dev.createDeviceBuffer(4L * data.length);
        try (VulkanDevice.Buffer staging = dev.createHostBuffer(4L * data.length)) {
            staging.mapped.write(0, data, 0, data.length);
            dev.runOnce(rec -> rec.copy(staging.handle, 0, buf.handle, 0, 4L * data.length));
        }
        return buf;
    }

    private static float[] transposeKxCout(ConvWeight w) {
        int K = w.cin * w.k * w.k;
        float[] t = new float[w.data.length];
        for (int co = 0; co < w.cout; co++) {
            for (int kk = 0; kk < K; kk++) t[kk * w.cout + co] = w.data[co * K + kk];
        }
        return t;
    }

    /** [cout][cin][taps] -> [cout][taps*cin] with K index t*cin + ci (see conv_common.glsl). */
    private static float[] tapMajorCoutxK(ConvWeight w) {
        int taps = w.k * w.k, K = w.cin * taps;
        float[] t = new float[w.data.length];
        for (int co = 0; co < w.cout; co++)
            for (int ci = 0; ci < w.cin; ci++)
                for (int tp = 0; tp < taps; tp++)
                    t[co * K + tp * w.cin + ci] = w.data[(co * w.cin + ci) * taps + tp];
        return t;
    }

    /** [cout][cin][taps] -> [taps*cin][cout] with K index t*cin + ci. */
    private static float[] tapMajorKxCout(ConvWeight w) {
        int taps = w.k * w.k;
        float[] t = new float[w.data.length];
        for (int co = 0; co < w.cout; co++)
            for (int ci = 0; ci < w.cin; ci++)
                for (int tp = 0; tp < taps; tp++)
                    t[(tp * w.cin + ci) * w.cout + co] = w.data[(co * w.cin + ci) * taps + tp];
        return t;
    }

    private static short[] toHalf(float[] v) {
        short[] h = new short[v.length];
        for (int i = 0; i < v.length; i++) h[i] = Half.fromFloat(v[i]);
        return h;
    }

    private static float[] fromHalf(short[] h) {
        float[] v = new float[h.length];
        for (int i = 0; i < h.length; i++) v[i] = Half.toFloat(h[i]);
        return v;
    }

    private final class Plan {
        final Object key;
        final List<OpRec> ops = new ArrayList<>();
        final List<Cmd> cmds = new ArrayList<>();
        final List<float[]> initialData = new ArrayList<>();
        final List<Slot> initialSlots = new ArrayList<>();
        // Arena allocator state (record time only).
        final TreeMap<Long, Long> free = new TreeMap<>(); // offset -> size
        long arenaTop;
        long stagingTop;
        // Built state.
        VulkanDevice.Buffer staging;
        long descriptorPool;
        long commandBuffer;
        int builtGeneration = -1;
        long queryPool;
        int queryCount;
        String[] queryLabels;

        Plan(Object key) {
            this.key = key;
        }

        Act alloc(long bytes) {
            bytes = align(bytes);
            for (var e : free.entrySet()) {
                if (e.getValue() >= bytes) {
                    long off = e.getKey(), size = e.getValue();
                    free.remove(off);
                    if (size > bytes) free.put(off + bytes, size - bytes);
                    return new Act(off, bytes);
                }
            }
            // Extend the top, merging with a free block that ends at the top.
            var last = free.lastEntry();
            if (last != null && last.getKey() + last.getValue() == arenaTop) {
                free.remove(last.getKey());
                arenaTop = last.getKey();
            }
            Act a = new Act(arenaTop, bytes);
            arenaTop += bytes;
            return a;
        }

        void freeAct(Act a) {
            long off = a.offset, size = a.bytes;
            var lower = free.floorEntry(off);
            if (lower != null && lower.getKey() + lower.getValue() == off) {
                off = lower.getKey();
                size += lower.getValue();
                free.remove(lower.getKey());
            }
            var higher = free.get(off + size);
            if (higher != null) {
                free.remove(off + size);
                size += higher;
            }
            free.put(off, size);
        }

        Slot slot(int count, boolean fp16) {
            Slot s = new Slot(stagingTop, count, fp16);
            stagingTop += align((fp16 ? 2L : 4L) * count);
            return s;
        }

        void destroy() {
            if (commandBuffer != 0) dev.freeCommandBuffer(commandBuffer);
            if (descriptorPool != 0) dev.destroyDescriptorPool(descriptorPool);
            if (staging != null) staging.close();
            if (queryPool != 0) dev.destroyQueryPool(queryPool);
            queryPool = 0;
            commandBuffer = 0;
            descriptorPool = 0;
            staging = null;
        }
    }

    // =====================================================================================

    private VulkanOps(VulkanDevice dev, ConvPath requested) {
        this.dev = dev;
        try {
            VulkanDevice.Caps caps = dev.caps();
            ConvPath path = requested;
            if (path == ConvPath.NV2 && !caps.nv2Usable()) {
                LOG.warn("VK_NV_cooperative_matrix2 conv path requested but unsupported; falling back");
                path = null;
            }
            if (path == ConvPath.KHR && !khrPipelineUsable(caps)) {
                LOG.warn("VK_KHR_cooperative_matrix conv path requested but unsupported; falling back");
                path = null;
            }
            if (path == null) {
                path = caps.nv2Usable() ? ConvPath.NV2 : khrPipelineUsable(caps) ? ConvPath.KHR : ConvPath.F32;
            }
            long conv;
            try {
                conv = createConvPipeline(path, caps);
            } catch (RuntimeException e) {
                if (path == ConvPath.F32) throw e;
                LOG.warn("Failed to create {} conv pipeline ({}); using fp32 kernel", path, e.getMessage());
                path = ConvPath.F32;
                conv = createConvPipeline(path, caps);
            }
            convPath = path;
            fp16Act = path != ConvPath.F32;
            actBytes = fp16Act ? 2 : 4;
            pConv = conv;
            pConvKhrDirect = path == ConvPath.KHR ? dev.createPipeline(SHADER_DIR + "conv_cm_khr_direct.spv", new int[]{
                    256, Integer.getInteger("terraindiffusion.vulkan.khrSubgroupSize", caps.maxSubgroupSize()),
                    caps.khrM(), caps.khrN(), caps.khrK(), CONV_BM, CONV_BN, CONV_BK}) : 0;
            tiled = path == ConvPath.NV2 && caps.nv2TiledUsable()
                    && !"false".equalsIgnoreCase(System.getProperty("terraindiffusion.vulkan.tiled"));
            LOG.info("Vulkan conv path: {}{} (activations: {})", convPath,
                    tiled ? " (tiled, register epilogue)" : "", fp16Act ? "fp16" : "fp32");
            String sfx = fp16Act ? "_f16.spv" : ".spv";
            pSplitKReduce = dev.createPipeline(SHADER_DIR + "conv_splitk_reduce" + sfx);
            pPixelNorm = dev.createPipeline(SHADER_DIR + "pixelnorm" + sfx);
            pResample = dev.createPipeline(SHADER_DIR + "resample" + sfx);
            pAttention = dev.createPipeline(SHADER_DIR + "attention" + sfx);
            pModulation = dev.createPipeline(SHADER_DIR + "modulation" + sfx);
            pModulationW16 = dev.createPipeline(SHADER_DIR + "modulation_w16" + sfx);
            pExpand = dev.createPipeline(SHADER_DIR + "expand_i8" + sfx);
            dummy = dev.createDeviceBuffer(ALIGN);
        } catch (RuntimeException e) {
            dev.close();
            throw e;
        }
    }

    private static boolean khrPipelineUsable(VulkanDevice.Caps caps) {
        int sg = caps.maxSubgroupSize();
        return caps.khrUsable() && sg > 0 && 256 % sg == 0;
    }

    private long createConvPipeline(ConvPath path, VulkanDevice.Caps caps) {
        return switch (path) {
            case F32 -> dev.createPipeline(SHADER_DIR + "conv_f32.spv");
            // Spec constant 1 is the largest subgroup size the pipeline may run with (sizes the per-subgroup tile
            // array); terraindiffusion.vulkan.khrSubgroupSize overrides it for testing wave64 logic on wave32 GPUs.
            case KHR -> dev.createPipeline(SHADER_DIR + "conv_cm_khr.spv", new int[]{
                    256, Integer.getInteger("terraindiffusion.vulkan.khrSubgroupSize", caps.maxSubgroupSize()),
                    caps.khrM(), caps.khrN(), caps.khrK(), CONV_BM, CONV_BN, CONV_BK});
            case NV2 -> dev.createPipeline(SHADER_DIR + "conv_cm_nv2.spv", new int[]{
                    caps.nv2Workgroup(), CONV_BM, CONV_BN, CONV_BK});
        };
    }

    /**
     * Creates a Vulkan backend on the best available GPU, or throws if there is none.
     * System properties: {@code terraindiffusion.vulkan.device} (device name substring),
     * {@code terraindiffusion.vulkan.conv} (auto|nv2|khr|f32), {@code terraindiffusion.vulkan.coopmat=false}
     * (disables cooperative-matrix detection entirely).
     */
    public static VulkanOps create() {
        return create(System.getProperty("terraindiffusion.vulkan.device"),
                parsePath(System.getProperty("terraindiffusion.vulkan.conv")));
    }

    /** @param path conv path to use, or null for the fastest supported */
    public static VulkanOps create(String preferredDevice, ConvPath path) {
        return new VulkanOps(VulkanDevice.create(preferredDevice), path);
    }

    public static ConvPath parsePath(String s) {
        if (s == null || s.isBlank() || s.equalsIgnoreCase("auto")) return null;
        return ConvPath.valueOf(s.trim().toUpperCase());
    }

    public ConvPath convPath() {
        return convPath;
    }

    public String deviceName() {
        return dev.deviceName();
    }

    /** Bump when the prepared layout or its conversion changes. */
    private static final int WEIGHT_CACHE_VERSION = 2;

    /**
     * Where this backend caches a model's prepared (converted, device-layout) conv weights: next to the source in
     * {@code prepared/}, keyed by model, conv path, alignment and the source file's size and modification time.
     */
    public Path weightCacheFile(String modelName, Path safetensors) {
        try {
            long size = Files.size(safetensors);
            long mtime = Files.getLastModifiedTime(safetensors).toMillis();
            String key = String.format("%s-%s-a%d-v%d%s-%x-%x.bin", modelName, convPath.name().toLowerCase(), ALIGN,
                    WEIGHT_CACHE_VERSION, Int8Weights.enabled() ? "-i8" : "", size, mtime);
            return safetensors.toAbsolutePath().getParent().resolve("prepared").resolve(key);
        } catch (IOException e) {
            return null;
        }
    }

    /** Deletes the model's other prepared caches (older versions, other paths or settings) next to {@code keep}. */
    private static void deleteStaleCaches(Path keep, String modelName) {
        try (var files = Files.list(keep.getParent())) {
            for (Path f : (Iterable<Path>) files::iterator) {
                String n = f.getFileName().toString();
                if (!f.equals(keep) && n.startsWith(modelName + "-") && n.endsWith(".bin")) Files.deleteIfExists(f);
            }
        } catch (IOException e) {
            LOG.debug("Couldn't clean up old weight caches: {}", e.toString());
        }
    }

    private static void closeQuietly(AutoCloseable c) {
        try {
            c.close();
        } catch (Exception ignored) {
            // best effort
        }
    }

    private static long align(long v) {
        return (v + ALIGN - 1) / ALIGN * ALIGN;
    }

    // =====================================================================================
    // Plan lifecycle
    // =====================================================================================

    /** Uploads a model's weights to the device (done lazily on first use otherwise). */
    public void prepare(UNet model) {
        prepare(model, null);
    }

    /**
     * As {@link #prepare(UNet)}, with a prepared-weight cache: if the model was loaded without conv weight data, they
     * are read from {@code cacheFile} (see {@link #weightCacheFile}); otherwise they are converted and the cache is
     * written there. {@code null} disables caching.
     */
    public void prepare(UNet model, Path cacheFile) {
        if (modelWeights.containsKey(model)) return;
        long t = System.nanoTime();
        ModelWeights mw = new ModelWeights(model, cacheFile);
        modelWeights.put(model, mw);
        LOG.info("Uploaded '{}' weights to Vulkan device in {} ms ({} MB: {} of {} convs int8; modulation {} MB{})",
                model.name(), (System.nanoTime() - t) / 1_000_000, mw.buffer.size >> 20, mw.quant.size(), mw.ranges.size(),
                mw.modWeights.size >> 20, mw.modHalf ? " fp16" : "");
    }

    @Override
    public void begin(Object key) {
        if (plan != null) throw new IllegalStateException("begin() without end()");
        if (key instanceof UNet.PlanKey pk) prepare(pk.model());
        Plan p = plans.get(key);
        if (p != null) {
            plan = p;
            recording = false;
        } else {
            plan = new Plan(key);
            recording = true;
        }
        cursor = 0;
    }

    @Override
    public void end() {
        Plan p = plan;
        boolean wasRecording = recording;
        plan = null;
        recording = false;
        if (p != null && wasRecording && !plans.containsKey(p.key)) {
            // Recording did not complete (exception before download): discard.
            p.destroy();
        }
    }

    private Plan requirePlan() {
        if (plan == null) throw new IllegalStateException("Vulkan ops used outside begin()/end()");
        return plan;
    }

    /** In replay mode, returns the recorded op at the cursor after validating it matches. */
    private OpRec replay(String kind, Object ref) {
        Plan p = requirePlan();
        if (cursor >= p.ops.size()) throw new IllegalStateException("Replay diverged: extra op " + kind);
        OpRec r = p.ops.get(cursor++);
        if (!r.kind.equals(kind) || r.ref != ref) {
            throw new IllegalStateException("Replay diverged at op " + (cursor - 1) + ": expected " + r.kind + ", got " + kind);
        }
        return r;
    }

    private Tensor record(String kind, Object ref, Tensor result, Slot slot) {
        requirePlan().ops.add(new OpRec(kind, ref, result, slot));
        return result;
    }

    private Tensor newAct(int n, int c, int h, int w) {
        Act a = requirePlan().alloc((long) actBytes * n * c * h * w);
        return new Tensor(n, c, h, w, a);
    }

    private static Act act(Tensor t) {
        if (t.payload instanceof Act a) return a;
        throw new IllegalArgumentException("Expected a materialized tensor, got " + t.payload.getClass().getSimpleName());
    }

    private static Bind arenaBind(Tensor t) {
        Act a = act(t);
        return new Bind(Res.ARENA, a.offset, a.bytes, null);
    }

    private void build(Plan p) {
        // Arena: grow if this plan needs more than is allocated. Growing invalidates other plans.
        long need = Math.max(ALIGN, p.arenaTop);
        if (arena == null || arena.size < need) {
            if (arena != null) arena.close();
            long size = align(need + need / 8);
            arena = dev.createDeviceBuffer(size);
            arenaGeneration++;
            LOG.info("Vulkan activation arena: {} MB", size >> 20);
        }
        if (p.staging == null) {
            p.staging = dev.createHostBuffer(Math.max(ALIGN, p.stagingTop));
            for (int i = 0; i < p.initialSlots.size(); i++) {
                Slot sl = p.initialSlots.get(i);
                float[] d = p.initialData.get(i);
                if (sl.fp16) {
                    short[] h = toHalf(d);
                    p.staging.mapped.write(sl.offset, h, 0, h.length);
                } else {
                    p.staging.mapped.write(sl.offset, d, 0, d.length);
                }
            }
            p.initialData.clear();
            p.initialSlots.clear();
        }
        if (p.commandBuffer != 0) dev.freeCommandBuffer(p.commandBuffer);
        if (p.descriptorPool != 0) dev.destroyDescriptorPool(p.descriptorPool);

        List<Dispatch> dispatches = new ArrayList<>();
        for (Cmd c : p.cmds) if (c instanceof Dispatch d) dispatches.add(d);
        p.descriptorPool = dev.createDescriptorPool(Math.max(1, dispatches.size()));
        long[] sets = dispatches.isEmpty() ? new long[0] : dev.allocateDescriptorSets(p.descriptorPool, dispatches.size());
        VulkanDevice.Binding[][] bindings = new VulkanDevice.Binding[dispatches.size()][];
        for (int i = 0; i < dispatches.size(); i++) {
            Bind[] bs = dispatches.get(i).binds;
            VulkanDevice.Binding[] row = new VulkanDevice.Binding[VulkanDevice.BINDINGS];
            for (int b = 0; b < VulkanDevice.BINDINGS; b++) {
                Bind bd = b < bs.length && bs[b] != null ? bs[b] : Bind.NONE;
                row[b] = new VulkanDevice.Binding(buffer(p, bd.res, bd.weights), bd.offset, bd.range);
            }
            bindings[i] = row;
        }
        dev.writeDescriptorSets(sets, bindings);

        p.commandBuffer = dev.allocateCommandBuffer();
        VulkanDevice.Recorder rec = dev.begin(p.commandBuffer);
        boolean profile = PROFILE && dev.timestampPeriodNs() > 0;
        if (profile) {
            if (p.queryPool != 0) dev.destroyQueryPool(p.queryPool);
            p.queryCount = dispatches.size() + 1;
            p.queryPool = dev.createTimestampPool(p.queryCount);
            p.queryLabels = new String[dispatches.size()];
            for (int i = 0; i < dispatches.size(); i++) p.queryLabels[i] = dispatches.get(i).label;
            rec.resetQueries(p.queryPool, p.queryCount);
        }
        int di = 0;
        boolean lastWasDispatch = false;
        for (Cmd c : p.cmds) {
            if (c instanceof Dispatch d) {
                if (lastWasDispatch) rec.computeBarrier();
                if (profile && di == 0) rec.timestamp(p.queryPool, 0);
                rec.dispatch(d.pipeline, sets[di++], d.push, d.gx, d.gy, d.gz);
                if (profile) rec.timestamp(p.queryPool, di);
                lastWasDispatch = true;
            } else if (c instanceof Copy cp) {
                rec.barrier(VulkanDevice.STAGE_COMPUTE | VulkanDevice.STAGE_TRANSFER,
                        VulkanDevice.ACCESS_SHADER_WRITE | VulkanDevice.ACCESS_TRANSFER_WRITE,
                        VulkanDevice.STAGE_TRANSFER, VulkanDevice.ACCESS_TRANSFER_READ | VulkanDevice.ACCESS_TRANSFER_WRITE);
                rec.copy(buffer(p, cp.src, null), cp.srcOffset, buffer(p, cp.dst, null), cp.dstOffset, cp.size);
                rec.barrier(VulkanDevice.STAGE_TRANSFER, VulkanDevice.ACCESS_TRANSFER_WRITE,
                        VulkanDevice.STAGE_COMPUTE | VulkanDevice.STAGE_HOST,
                        VulkanDevice.ACCESS_SHADER_READ | VulkanDevice.ACCESS_SHADER_WRITE | VulkanDevice.ACCESS_HOST_READ);
                lastWasDispatch = false;
            }
        }
        dev.end(p.commandBuffer);
        p.builtGeneration = arenaGeneration;
    }

    // =====================================================================================
    // Profiling (-Dterraindiffusion.vulkan.profile=true): GPU time per dispatch label
    // =====================================================================================

    private static final boolean PROFILE = Boolean.getBoolean("terraindiffusion.vulkan.profile");
    private final Map<Object, Map<String, double[]>> profile = new HashMap<>(); // plan key -> label -> {ms, count}
    private final Map<Object, double[]> profileTotals = new HashMap<>();         // plan key -> {ms, runs}

    private void recordProfile(Plan p) {
        long[] ts = dev.queryResults(p.queryPool, p.queryCount);
        double toMs = dev.timestampPeriodNs() / 1e6;
        Map<String, double[]> byLabel = profile.computeIfAbsent(p.key, k -> new java.util.LinkedHashMap<>());
        for (int i = 0; i < p.queryLabels.length; i++) {
            double ms = (ts[i + 1] - ts[i]) * toMs;
            double[] acc = byLabel.computeIfAbsent(p.queryLabels[i], k -> new double[2]);
            acc[0] += ms;
            acc[1] += 1;
        }
        double[] tot = profileTotals.computeIfAbsent(p.key, k -> new double[2]);
        tot[0] += (ts[p.queryCount - 1] - ts[0]) * toMs;
        tot[1] += 1;
    }

    /** Per-plan GPU time breakdown collected so far (empty unless profiling is enabled). */
    public String profileReport(int topN) {
        StringBuilder sb = new StringBuilder();
        for (var e : profile.entrySet()) {
            double[] tot = profileTotals.get(e.getKey());
            double runs = tot[1];
            sb.append(String.format("Plan %s: %.2f ms GPU per run (%d runs)%n", e.getKey(), tot[0] / runs, (int) runs));
            Map<String, Double> byKind = new java.util.TreeMap<>();
            List<Map.Entry<String, double[]>> rows = new ArrayList<>(e.getValue().entrySet());
            for (var r : rows) {
                String kind = r.getKey().contains("splitK") ? "conv(splitK)" : r.getKey().contains("reduce") ? "splitK-reduce"
                        : r.getKey().startsWith("conv1x1") ? "conv1x1" : r.getKey().startsWith("conv3x3") ? "conv3x3"
                        : r.getKey().split(" ")[0];
                byKind.merge(kind, r.getValue()[0] / runs, Double::sum);
            }
            byKind.forEach((k, v) -> sb.append(String.format("    %-14s %7.2f ms%n", k, v)));
            rows.sort((x, y) -> Double.compare(y.getValue()[0], x.getValue()[0]));
            for (int i = 0; i < Math.min(topN, rows.size()); i++) {
                var r = rows.get(i);
                sb.append(String.format("    %7.3f ms  %s%n", r.getValue()[0] / runs, r.getKey()));
            }
        }
        return sb.toString();
    }

    private long buffer(Plan p, Res res, ModelWeights w) {
        return switch (res) {
            case ARENA -> arena.handle;
            case STAGING -> p.staging.handle;
            case WEIGHTS -> w.buffer.handle;
            case MOD_WEIGHTS -> w.modWeights.handle;
            case MOD_SEGMENTS -> w.modSegments.handle;
            case DUMMY -> dummy.handle;
        };
    }

    // =====================================================================================
    // Ops
    // =====================================================================================

    @Override
    public Tensor upload(float[] data, int n, int c, int h, int w) {
        if (data.length != n * c * h * w) throw new IllegalArgumentException("upload size mismatch");
        if (!recording) {
            OpRec r = replay("upload", null);
            if (fp16Act) {
                short[] h16 = toHalf(data);
                plan.staging.mapped.write(r.slot.offset, h16, 0, h16.length);
            } else {
                plan.staging.mapped.write(r.slot.offset, data, 0, data.length);
            }
            return r.result;
        }
        Plan p = requirePlan();
        Slot s = p.slot(data.length, fp16Act);
        p.initialSlots.add(s);
        p.initialData.add(data.clone());
        Tensor t = newAct(n, c, h, w);
        p.cmds.add(new Copy(Res.STAGING, s.offset, Res.ARENA, act(t).offset, (long) actBytes * data.length));
        return record("upload", null, t, s);
    }

    @Override
    public float[] download(Tensor t) {
        Plan p = requirePlan();
        Slot slot;
        if (!recording) {
            slot = replay("download", t).slot;
        } else {
            slot = p.slot(t.numel(), fp16Act);
            p.cmds.add(new Copy(Res.ARENA, act(t).offset, Res.STAGING, slot.offset, (long) actBytes * t.numel()));
            record("download", t, t, slot);
            build(p);
            plans.put(p.key, p);
            recording = false;
            LOG.debug("Recorded Vulkan plan {} ({} commands, arena {} MB, staging {} KB)", p.key, p.cmds.size(),
                    p.arenaTop >> 20, p.stagingTop >> 10);
        }
        if (p.builtGeneration != arenaGeneration) build(p);
        dev.submitAndWait(p.commandBuffer);
        if (p.queryPool != 0) recordProfile(p);
        if (fp16Act) {
            short[] h16 = new short[slot.count];
            p.staging.mapped.read(slot.offset, h16, 0, h16.length);
            return fromHalf(h16);
        }
        float[] out = new float[slot.count];
        p.staging.mapped.read(slot.offset, out, 0, out.length);
        return out;
    }

    @Override
    public void release(Tensor t) {
        if (!recording) return;
        if (t.payload instanceof Act a) requirePlan().freeAct(a);
    }

    @Override
    public Tensor concatView(Tensor a, float sa, Tensor b, float sb) {
        if (a.n != b.n || a.h != b.h || a.w != b.w) throw new IllegalArgumentException("concat shape mismatch");
        if (!recording) return replay("concatView", null).result;
        return record("concatView", null, new Tensor(a.n, a.c + b.c, a.h, a.w, new ConcatV(a, sa, b, sb)), null);
    }

    @Override
    public Tensor conv(Tensor x, ConvWeight w, boolean siluInput) {
        return convImpl("conv", x, w, siluInput, 0, null, null, 0, 0);
    }

    @Override
    public Tensor modulation(float[] emb, int n, Modulation m) {
        if (emb.length != n * m.emb) throw new IllegalArgumentException("embedding size mismatch");
        if (!recording) {
            OpRec r = replay("modulation", m);
            plan.staging.mapped.write(r.slot.offset, emb, 0, emb.length);
            return r.result;
        }
        if (m.emb > 2048) throw new IllegalArgumentException("modulation.comp supports emb <= 2048");
        for (int len : m.segLen) if (len > 1024) throw new IllegalArgumentException("modulation.comp supports cout <= 1024");
        Plan p = requirePlan();
        ModelWeights mw = null;
        for (ModelWeights x : modelWeights.values()) if (x.modulation == m) mw = x;
        if (mw == null) throw new IllegalStateException("Modulation belongs to no uploaded model");
        Slot slot = p.slot(emb.length, false);
        p.initialSlots.add(slot);
        p.initialData.add(emb.clone());
        Tensor out = newAct(1, m.rows * n, 1, 1);
        byte[] push = push().putInt(n).putInt(m.emb).putInt(m.rows).array();
        p.cmds.add(new Dispatch("modulation [" + n + "x" + m.emb + "->" + m.rows + "]",
                mw.modHalf ? pModulationW16 : pModulation, new Bind[]{
                new Bind(Res.STAGING, slot.offset, align(4L * emb.length), null),
                new Bind(Res.MOD_SEGMENTS, 0, mw.modSegments.size, mw),
                new Bind(Res.MOD_WEIGHTS, 0, mw.modWeights.size, mw),
                arenaBind(out), null}, push, m.segments(), n, 1));
        return record("modulation", m, out, slot);
    }

    @Override
    public Tensor convModSilu(Tensor x, ConvWeight w, boolean siluInput, Tensor scales, Modulation m, int segment) {
        if (m.segLen[segment] != w.cout) throw new IllegalArgumentException("modulation segment size mismatch");
        if (!recording) return replay("convModSilu", w).result;
        Act sa = act(scales);
        long off = sa.offset() + (long) actBytes * m.segStart[segment] * x.n;
        Bind aux = new Bind(Res.ARENA, off, align((long) actBytes * w.cout * x.n), null);
        return convImpl("convModSilu", x, w, siluInput, 1, aux, null, 0, 0);
    }

    @Override
    public Tensor convResidual(Tensor x, ConvWeight w, boolean siluInput, Tensor residual, float t, float clip) {
        return convImpl("convResidual", x, w, siluInput, 2, null, residual, t, clip);
    }

    private Tensor convImpl(String kind, Tensor x, ConvWeight w, boolean siluInput, int epilogue, Bind scaleBind,
                            Tensor residual, float t, float clip) {
        if (x.c != w.cin) throw new IllegalArgumentException("conv " + w.name + ": cin " + x.c + " != " + w.cin);
        if (!recording) return replay(kind, w).result;
        Plan p = requirePlan();
        ModelWeights mw = weightsFor(w);
        Tensor a, b;
        float sa, sb;
        if (x.payload instanceof ConcatV cv) {
            a = cv.a;
            b = cv.b;
            sa = cv.sa;
            sb = cv.sb;
        } else {
            a = x;
            b = null;
            sa = 1;
            sb = 0;
        }
        Bind aux = Bind.NONE;
        Slot slot = null;
        if (epilogue == 1) {
            aux = scaleBind;
        } else if (epilogue == 2) {
            if (residual.numel() != x.n * w.cout * x.h * x.w) throw new IllegalArgumentException("residual shape mismatch");
            aux = arenaBind(residual);
        }
        Tensor out = newAct(x.n, w.cout, x.h, x.w);
        float norm = (float) Math.sqrt((1 - t) * (1 - t) + t * t);
        int np = x.n * x.h * x.w;
        int hw = x.h * x.w;
        long pipeline = pConv;
        int bm = CONV_BM, bn = CONV_BN;
        if (tiled && hw % 64 == 0) {
            // Largest tile that still fills the GPU; requires each pixel tile to stay inside one image.
            int[][] candidates = {{128, 128}, {128, 64}, {64, 128}, {64, 64}};
            for (int[] c : candidates) {
                if (c[0] > TILE_MAX || c[1] > TILE_MAX) continue;
                if (hw % c[1] != 0 || (c[0] == 128 && w.cout < 128)) continue;
                int wg = ceilDiv(np, c[1]) * ceilDiv(w.cout, c[0]);
                if (wg >= TILE_MIN_WORKGROUPS || (c[0] == 64 && c[1] == 64)) {
                    bm = c[0];
                    bn = c[1];
                    break;
                }
            }
            pipeline = tiledPipeline(bm, bn);
        }
        int gx = ceilDiv(np, bn), gy = ceilDiv(w.cout, bm);

        // Split-K for convs that would underfill the GPU (low resolution, many input channels).
        int K = w.cin * w.k * w.k;
        int granules = ceilDiv(K, SPLITK_GRANULE);
        int slices = 1, kSplit = 0;
        int wgs = gx * gy;
        if (wgs < SPLITK_MIN_WORKGROUPS && granules >= 8) {
            int want = Math.min(SPLITK_MAX_SLICES, Math.min(ceilDiv(SPLITK_MIN_WORKGROUPS, wgs), granules / 4));
            if (want > 1) {
                kSplit = ceilDiv(granules, want) * SPLITK_GRANULE;
                slices = ceilDiv(K, kSplit);
            }
        }
        int flags = (siluInput ? 1 : 0) | (epilogue << 1);
        // KHR "direct" mode: dedicated shader without As/Cs shared memory (~11 KB vs ~26 KB for higher occupancy).
        if (convPath == ConvPath.KHR && pConvKhrDirect != 0 && w.cout % CONV_BM == 0 && K % CONV_BK == 0 && hw % CONV_BN == 0) {
            pipeline = pConvKhrDirect;
            flags |= 16;
        }
        String label = "conv" + w.k + "x" + w.k + " " + w.name.replace(".weight", "") + " [" + x.n + "x" + x.c + "x" + x.h + "x" + x.w
                + "->" + w.cout + "] tile=" + bm + "x" + bn;
        float wa = epilogue == 2 ? (1 - t) / norm : 0, wb = epilogue == 2 ? t / norm : 0;
        int cB = b == null ? 0 : b.c;
        Bind inB = b == null ? Bind.NONE : arenaBind(b);
        // Int8 weights: expand into a temporary arena block first; the conv reads that.
        Bind wB = mw.bind(w);
        Act wTmp = null;
        long[] qr = mw.quant.get(w);
        if (qr != null) {
            wTmp = p.alloc((long) actBytes * w.numel());
            Bind tmpB = new Bind(Res.ARENA, wTmp.offset(), wTmp.bytes(), null);
            int words = w.numel() / 4;
            int layout = convPath == ConvPath.NV2 ? 0 : convPath == ConvPath.KHR ? 1 : 2;
            byte[] push = push().putInt(words).putInt((int) (qr[0] / 4)).putInt(w.cin * w.k * w.k).putInt(w.cout)
                    .putInt(w.cin).putInt(w.k * w.k).putInt(layout).array();
            p.cmds.add(new Dispatch("expand " + label, pExpand, new Bind[]{Bind.NONE, Bind.NONE, wB, tmpB, Bind.NONE},
                    push, ceilDiv(words, 256), 1, 1));
            wB = tmpB;
        }
        if (slices <= 1) {
            p.cmds.add(new Dispatch(label, pipeline, new Bind[]{arenaBind(a), inB, wB, arenaBind(out), aux},
                    convPush(x, a.c, cB, w, flags, sa, sb, wa, wb, clip, 0), gx, gy, 1));
        } else {
            Act partial = p.alloc((long) actBytes * slices * out.numel());
            Bind partialBind = new Bind(Res.ARENA, partial.offset(), partial.bytes(), null);
            // Pass 1: raw partial sums, one K slice per gl_WorkGroupID.z (flag bit 3); last field = slice length.
            p.cmds.add(new Dispatch(label + " splitK=" + slices, pipeline, new Bind[]{arenaBind(a), inB, wB, partialBind, Bind.NONE},
                    convPush(x, a.c, cB, w, flags | 8, sa, sb, 0, 0, 0, kSplit), gx, gy, slices));
            // Pass 2: sum slices + fused epilogue; last field = slice count.
            p.cmds.add(new Dispatch(label + " reduce", pSplitKReduce, new Bind[]{partialBind, null, null, arenaBind(out), aux},
                    convPush(x, a.c, cB, w, flags, sa, sb, wa, wb, clip, slices), ceilDiv(out.numel(), 256), 1, 1));
            p.freeAct(partial);
        }
        if (wTmp != null) p.freeAct(wTmp);
        return record(kind, w, out, slot);
    }

    private long tiledPipeline(int bm, int bn) {
        long key = ((long) bm << 32) | bn;
        Long p = tiledPipelines.get(key);
        if (p == null) {
            p = dev.createPipeline(SHADER_DIR + "conv_cm_nv2t.spv",
                    new int[]{dev.caps().nv2Workgroup(), bm, bn, CONV_BK});
            tiledPipelines.put(key, p);
        }
        return p;
    }

    /** Push constants shared by the conv kernels and the split-K reduce (see conv_f32.comp). */
    private static byte[] convPush(Tensor x, int cA, int cB, ConvWeight w, int flags, float sa, float sb,
                                   float wa, float wb, float clip, int last) {
        return push()
                .putInt(x.n).putInt(x.h).putInt(x.w).putInt(cA).putInt(cB).putInt(w.cout).putInt(w.k).putInt(flags)
                .putFloat(sa).putFloat(sb).putFloat(wa).putFloat(wb).putFloat(clip).putInt(last).array();
    }

    private ModelWeights weightsFor(ConvWeight w) {
        for (ModelWeights mw : modelWeights.values()) if (mw.ranges.containsKey(w)) return mw;
        throw new IllegalStateException("Weight " + w.name + " belongs to no uploaded model");
    }

    @Override
    public Tensor pixelNorm(Tensor x) {
        if (!recording) return replay("pixelNorm", null).result;
        Tensor out = newAct(x.n, x.c, x.h, x.w);
        byte[] push = push().putInt(x.n).putInt(x.c).putInt(x.plane()).array();
        requirePlan().cmds.add(new Dispatch("pixelNorm " + x, pPixelNorm, new Bind[]{arenaBind(x), null, null, arenaBind(out), null},
                push, ceilDiv(x.n * x.plane(), 256), 1, 1));
        return record("pixelNorm", null, out, null);
    }

    private Tensor resample(Tensor x, int mode) {
        String kind = mode == 0 ? "down2" : "up2";
        if (!recording) return replay(kind, null).result;
        int ho = mode == 0 ? x.h / 2 : x.h * 2, wo = mode == 0 ? x.w / 2 : x.w * 2;
        Tensor out = newAct(x.n, x.c, ho, wo);
        byte[] push = push().putInt(x.n * x.c).putInt(x.h).putInt(x.w).putInt(mode).array();
        requirePlan().cmds.add(new Dispatch(kind + " " + x, pResample, new Bind[]{arenaBind(x), null, null, arenaBind(out), null},
                push, ceilDiv(out.numel(), 256), 1, 1));
        return record(kind, null, out, null);
    }

    @Override
    public Tensor down2(Tensor x) {
        return resample(x, 0);
    }

    @Override
    public Tensor up2(Tensor x) {
        return resample(x, 1);
    }

    @Override
    public Tensor attention(Tensor qkv, int heads) {
        if (!recording) return replay("attention", null).result;
        int C = qkv.c / 3;
        if (C / heads != 64 || C % heads != 0) throw new IllegalArgumentException("attention requires 64 channels per head");
        Tensor out = newAct(qkv.n, C, qkv.h, qkv.w);
        int P = qkv.plane();
        byte[] push = push().putInt(qkv.n).putInt(heads).putInt(P).array();
        requirePlan().cmds.add(new Dispatch("attention " + qkv, pAttention, new Bind[]{arenaBind(qkv), null, null, arenaBind(out), null},
                push, ceilDiv(P, 64), heads, qkv.n));
        return record("attention", null, out, null);
    }

    // Unfused primitives: the UNet only uses the fused forms on this backend.

    @Override
    public Tensor modSilu(Tensor x, float[] scale) {
        throw new UnsupportedOperationException("Use convModSilu on the Vulkan backend");
    }

    @Override
    public Tensor mpSum(Tensor a, Tensor b, float t, float clip) {
        throw new UnsupportedOperationException("Use convResidual on the Vulkan backend");
    }

    @Override
    public Tensor concat(Tensor a, float sa, Tensor b, float sb) {
        throw new UnsupportedOperationException("Use concatView on the Vulkan backend");
    }

    // =====================================================================================

    private static ByteBuffer push() {
        return ByteBuffer.allocate(VulkanDevice.PUSH_CONSTANT_BYTES).order(ByteOrder.LITTLE_ENDIAN);
    }

    private static int ceilDiv(int a, int b) {
        return (a + b - 1) / b;
    }

    @Override
    public void close() {
        for (Plan p : plans.values()) p.destroy();
        plans.clear();
        for (ModelWeights mw : modelWeights.values()) mw.close();
        modelWeights.clear();
        if (arena != null) arena.close();
        dummy.close();
        dev.close();
    }
}
