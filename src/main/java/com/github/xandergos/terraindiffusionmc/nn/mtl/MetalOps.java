package com.github.xandergos.terraindiffusionmc.nn.mtl;

import com.github.xandergos.terraindiffusionmc.Logs;
import com.github.xandergos.terraindiffusionmc.nn.ConvWeight;
import com.github.xandergos.terraindiffusionmc.nn.Half;
import com.github.xandergos.terraindiffusionmc.nn.Modulation;
import com.github.xandergos.terraindiffusionmc.nn.Ops;
import com.github.xandergos.terraindiffusionmc.nn.Tensor;
import com.github.xandergos.terraindiffusionmc.nn.UNet;
import com.sun.jna.Memory;
import com.sun.jna.Platform;
import com.sun.jna.Pointer;
import com.sun.jna.ptr.PointerByReference;
import org.slf4j.Logger;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * Native Metal implementation of {@link Ops} for macOS, driven through the Objective-C runtime with JNA (nothing
 * bundled: the kernels in {@code metal/ops.metal} are compiled at runtime by the Metal framework).
 *
 * <p>Same plan model as the Vulkan backend: the first forward pass for a {@link UNet.PlanKey} records every op as a
 * dispatch, with activations in a shared arena; later passes with the same key replay the recorded dispatches. Apple
 * GPUs share memory with the CPU, so inputs are written straight into a host-visible buffer and outputs read back
 * from the arena, with no copies.
 *
 * <p>Convolutions are im2col (fp16) followed by a GEMM with fp32 accumulation and a fused epilogue. The GEMM uses
 * Metal 4's {@code matmul2d} (the GPU's matrix units, e.g. the M5's neural accelerators) when the OS supports
 * MSL 4.0, else {@code simdgroup_matrix}.
 */
public final class MetalOps implements Ops, AutoCloseable {

    private static final Logger LOG = Logs.get(MetalOps.class);
    private static final String SOURCE = "/terrain-diffusion-mc/metal/ops.metal";
    private static final long ALIGN = 256;
    private static final int PARAM_INDEX = 7;
    private static final long MTL_LANGUAGE_VERSION_3_0 = 0x30000, MTL_LANGUAGE_VERSION_4_0 = 0x40000;
    private static final long MTL_GPU_FAMILY_METAL4 = 5002;
    private static final long MTL_COMMAND_BUFFER_STATUS_COMPLETED = 4;
    private static final boolean PROFILE = Boolean.getBoolean("terraindiffusion.metal.profile");
    /** Max bytes of im2col + GEMM output scratch per conv; larger convs are split into pixel chunks. */
    private static final long SCRATCH_BYTES = Long.getLong("terraindiffusion.metal.scratchMB", 128) << 20;

    private final Pointer device, queue;
    private final String deviceName;
    private final boolean msl4;
    private final Pointer pIm2col, pGemm, pEpilogue, pPixelNorm, pResample, pModulation, pAttention;
    private final List<Pointer> pipelines = new ArrayList<>();
    private final Buf dummy;

    private final Map<UNet, ModelWeights> modelWeights = new IdentityHashMap<>();
    private final Map<Object, Plan> plans = new HashMap<>();
    private Buf arena;

    private Plan plan;
    private boolean recording;
    private int cursor;

    // =====================================================================================

    /** A shared-storage MTLBuffer and its CPU mapping. */
    private static final class Buf implements AutoCloseable {
        final Pointer obj, contents;
        final long size;

        Buf(Pointer device, long size) {
            this.size = size;
            obj = Objc.send(device, "newBufferWithLength:options:", size, 0L); // MTLResourceStorageModeShared
            if (obj == null) throw new IllegalStateException("Metal buffer allocation failed (" + (size >> 20) + " MB)");
            contents = Objc.send(obj, "contents");
        }

        @Override
        public void close() {
            Objc.release(obj);
        }
    }

    private enum Res { ARENA, STAGING, WEIGHTS, MOD_WEIGHTS, MOD_SEGMENTS, DUMMY }

    private record Bind(Res res, long offset, ModelWeights weights) {
        static final Bind NONE = new Bind(Res.DUMMY, 0, null);
    }

    /** {@code threads}: dispatchThreads (grid in threads); otherwise dispatchThreadgroups (grid in threadgroups). */
    private record Dispatch(String label, Pointer pipeline, Bind[] binds, Memory params, long paramBytes,
                            Objc.MTLSize grid, Objc.MTLSize group, boolean threads) {}

    private record Act(Res res, long offset, long bytes) {}

    private record ConcatV(Tensor a, float sa, Tensor b, float sb) {}

    private record OpRec(String kind, Object ref, Tensor result, long slot) {}

    private final class ModelWeights {
        final Buf conv;
        final Map<ConvWeight, long[]> layout = new IdentityHashMap<>(); // {offset, Mpad, Kpad}
        final Modulation modulation;
        final Buf modWeights;  // fp32 [E][rows]
        final Buf modSegments; // int [segments][2]

        ModelWeights(UNet model) {
            modulation = model.modulation();
            Modulation m = modulation;
            modWeights = new Buf(device, 4L * m.weight.length);
            for (int r = 0; r < m.rows; r++)
                for (int k = 0; k < m.emb; k++)
                    modWeights.contents.setFloat(4L * ((long) k * m.rows + r), m.weight[r * m.emb + k]);
            modSegments = new Buf(device, 8L * m.segments());
            for (int i = 0; i < m.segments(); i++) {
                modSegments.contents.setInt(8L * i, m.segStart[i]);
                modSegments.contents.setInt(8L * i + 4, m.segLen[i]);
            }
            List<ConvWeight> ws = model.convWeights();
            long total = 0;
            for (ConvWeight w : ws) {
                int mpad = roundUp(w.cout, 64), kpad = roundUp(w.cin * w.k * w.k, 32);
                layout.put(w, new long[]{total, mpad, kpad});
                total += align(2L * mpad * kpad);
            }
            conv = new Buf(device, Math.max(ALIGN, total));
            // fp16 [Mpad][Kpad], K index ci * taps + tap (the source layout), zero padding. Converted in parallel.
            ws.parallelStream().forEach(w -> {
                if (w.data == null) throw new IllegalStateException("Weight " + w.name + " has no host data to upload");
                long[] l = layout.get(w);
                int kpad = (int) l[2], K = w.cin * w.k * w.k;
                short[] h = new short[(int) l[1] * kpad];
                for (int co = 0; co < w.cout; co++)
                    for (int kk = 0; kk < K; kk++) h[co * kpad + kk] = Half.fromFloat(w.data[co * K + kk]);
                conv.contents.write(l[0], h, 0, h.length);
            });
        }

        void close() {
            conv.close();
            modWeights.close();
            modSegments.close();
        }
    }

    private final class Plan {
        final Object key;
        final List<OpRec> ops = new ArrayList<>();
        final List<Dispatch> cmds = new ArrayList<>();
        final List<long[]> initialSlots = new ArrayList<>(); // {offset}
        final List<float[]> initialData = new ArrayList<>();
        final TreeMap<Long, Long> free = new TreeMap<>();
        long arenaTop, stagingTop;
        Buf staging;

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
                    return new Act(Res.ARENA, off, bytes);
                }
            }
            var last = free.lastEntry();
            if (last != null && last.getKey() + last.getValue() == arenaTop) {
                free.remove(last.getKey());
                arenaTop = last.getKey();
            }
            Act a = new Act(Res.ARENA, arenaTop, bytes);
            arenaTop += bytes;
            return a;
        }

        void freeAct(Act a) {
            if (a.res != Res.ARENA) return;
            long off = a.offset, size = a.bytes;
            var lower = free.floorEntry(off);
            if (lower != null && lower.getKey() + lower.getValue() == off) {
                off = lower.getKey();
                size += lower.getValue();
                free.remove(lower.getKey());
            }
            Long higher = free.get(off + size);
            if (higher != null) {
                free.remove(off + size);
                size += higher;
            }
            free.put(off, size);
        }

        long slot(int floats) {
            long s = stagingTop;
            stagingTop += align(4L * floats);
            return s;
        }

        void destroy() {
            if (staging != null) staging.close();
            staging = null;
        }
    }

    // =====================================================================================

    private MetalOps() {
        if (!Platform.isMac()) throw new UnsupportedOperationException("Metal is only available on macOS");
        Pointer pool = Objc.poolPush();
        Pointer dev = null, q = null;
        try {
            dev = Objc.METAL.getFunction("MTLCreateSystemDefaultDevice").invokePointer(new Object[0]);
            if (dev == null) throw new UnsupportedOperationException("No Metal device");
            device = dev;
            deviceName = Objc.str(Objc.send(dev, "name"));
            q = Objc.send(dev, "newCommandQueue");
            queue = q;
            boolean want4 = !"false".equalsIgnoreCase(System.getProperty("terraindiffusion.metal.msl4"))
                    && Objc.sendBool(dev, "supportsFamily:", MTL_GPU_FAMILY_METAL4);
            Pointer lib = null;
            boolean is4 = false;
            String src = readSource();
            if (want4) {
                try {
                    lib = compile(src, MTL_LANGUAGE_VERSION_4_0);
                    is4 = true;
                } catch (RuntimeException e) {
                    LOG.warn("MSL 4.0 compile failed ({}); using simdgroup_matrix", e.getMessage());
                }
            }
            if (lib == null) lib = compile(src, MTL_LANGUAGE_VERSION_3_0);
            msl4 = is4;
            try {
                pIm2col = pipeline(lib, "im2col");
                pGemm = pipeline(lib, "gemm");
                pEpilogue = pipeline(lib, "conv_epilogue");
                pPixelNorm = pipeline(lib, "pixelnorm");
                pResample = pipeline(lib, "resample");
                pModulation = pipeline(lib, "modulation");
                pAttention = pipeline(lib, "attention");
            } finally {
                Objc.release(lib);
            }
            dummy = new Buf(dev, ALIGN);
            LOG.info("Metal device: {}, GEMM: {}", deviceName, gemmKind());
        } catch (RuntimeException | Error e) {
            for (Pointer p : pipelines) Objc.release(p);
            Objc.release(q);
            Objc.release(dev);
            throw e;
        } finally {
            Objc.poolPop(pool);
        }
    }

    /** Creates the Metal backend on the system's default GPU, or throws if Metal is unavailable. */
    public static MetalOps create() {
        return new MetalOps();
    }

    public String deviceName() {
        return deviceName;
    }

    /** "matmul2d (MSL 4)" or "simdgroup_matrix (MSL 3)". */
    public String gemmKind() {
        return msl4 ? "matmul2d (MSL 4)" : "simdgroup_matrix (MSL 3)";
    }

    private static String readSource() {
        try (InputStream in = MetalOps.class.getResourceAsStream(SOURCE)) {
            if (in == null) throw new IllegalStateException("Missing " + SOURCE);
            return new String(in.readAllBytes(), StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new IllegalStateException("Can't read " + SOURCE, e);
        }
    }

    private Pointer compile(String src, long version) {
        Pointer opts = Objc.send(Objc.send(Objc.cls("MTLCompileOptions"), "alloc"), "init");
        try {
            Objc.sendVoid(opts, "setLanguageVersion:", version);
            PointerByReference err = new PointerByReference();
            long t = System.nanoTime();
            Pointer lib = Objc.send(device, "newLibraryWithSource:options:error:", Objc.nsString(src), opts, err);
            if (lib == null) throw new IllegalStateException("Metal compile failed: " + Objc.error(err));
            LOG.debug("Compiled Metal kernels (MSL {}.0) in {} ms", version >> 16, (System.nanoTime() - t) / 1_000_000);
            return lib;
        } finally {
            Objc.release(opts);
        }
    }

    private Pointer pipeline(Pointer lib, String name) {
        Pointer fn = Objc.send(lib, "newFunctionWithName:", Objc.nsString(name));
        if (fn == null) throw new IllegalStateException("Metal function missing: " + name);
        try {
            PointerByReference err = new PointerByReference();
            Pointer p = Objc.send(device, "newComputePipelineStateWithFunction:error:", fn, err);
            if (p == null) throw new IllegalStateException("Metal pipeline " + name + ": " + Objc.error(err));
            pipelines.add(p);
            return p;
        } finally {
            Objc.release(fn);
        }
    }

    private static long align(long v) {
        return (v + ALIGN - 1) / ALIGN * ALIGN;
    }

    private static int roundUp(int v, int m) {
        return (v + m - 1) / m * m;
    }

    private static int ceilDiv(int a, int b) {
        return (a + b - 1) / b;
    }

    // =====================================================================================
    // Plan lifecycle
    // =====================================================================================

    /** Uploads a model's weights to the GPU (done lazily on first use otherwise). */
    public void prepare(UNet model) {
        if (modelWeights.containsKey(model)) return;
        long t = System.nanoTime();
        modelWeights.put(model, new ModelWeights(model));
        LOG.info("Uploaded '{}' weights to Metal device in {} ms", model.name(), (System.nanoTime() - t) / 1_000_000);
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
        if (p != null && wasRecording && !plans.containsKey(p.key)) p.destroy();
    }

    private Plan requirePlan() {
        if (plan == null) throw new IllegalStateException("Metal ops used outside begin()/end()");
        return plan;
    }

    private OpRec replay(String kind, Object ref) {
        Plan p = requirePlan();
        if (cursor >= p.ops.size()) throw new IllegalStateException("Replay diverged: extra op " + kind);
        OpRec r = p.ops.get(cursor++);
        if (!r.kind.equals(kind) || r.ref != ref) {
            throw new IllegalStateException("Replay diverged at op " + (cursor - 1) + ": expected " + r.kind + ", got " + kind);
        }
        return r;
    }

    private Tensor record(String kind, Object ref, Tensor result, long slot) {
        requirePlan().ops.add(new OpRec(kind, ref, result, slot));
        return result;
    }

    private Tensor newAct(int n, int c, int h, int w) {
        return new Tensor(n, c, h, w, requirePlan().alloc(4L * n * c * h * w));
    }

    private static Act act(Tensor t) {
        if (t.payload instanceof Act a) return a;
        throw new IllegalArgumentException("Expected a materialized tensor, got " + t.payload.getClass().getSimpleName());
    }

    private static Bind bind(Tensor t) {
        Act a = act(t);
        return new Bind(a.res, a.offset, null);
    }

    private void build(Plan p) {
        long need = Math.max(ALIGN, p.arenaTop);
        if (arena == null || arena.size < need) {
            if (arena != null) arena.close();
            arena = new Buf(device, align(need + need / 8));
            LOG.info("Metal activation arena: {} MB", arena.size >> 20);
        }
        if (p.staging == null) {
            p.staging = new Buf(device, Math.max(ALIGN, p.stagingTop));
            for (int i = 0; i < p.initialSlots.size(); i++) {
                float[] d = p.initialData.get(i);
                p.staging.contents.write(p.initialSlots.get(i)[0], d, 0, d.length);
            }
            p.initialData.clear();
            p.initialSlots.clear();
        }
    }

    private Pointer buffer(Plan p, Bind b) {
        return switch (b.res) {
            case ARENA -> arena.obj;
            case STAGING -> p.staging.obj;
            case WEIGHTS -> b.weights.conv.obj;
            case MOD_WEIGHTS -> b.weights.modWeights.obj;
            case MOD_SEGMENTS -> b.weights.modSegments.obj;
            case DUMMY -> dummy.obj;
        };
    }

    /** Encodes the plan's dispatches into one command buffer (one per dispatch when profiling) and waits. */
    private void run(Plan p) {
        Pointer pool = Objc.poolPush();
        try {
            if (PROFILE) {
                for (Dispatch d : p.cmds) {
                    double ms = submit(p, List.of(d));
                    profile.computeIfAbsent(p.key, k -> new LinkedHashMap<>())
                            .computeIfAbsent(d.label, k -> new double[2])[0] += ms;
                    profile.get(p.key).get(d.label)[1] += 1;
                }
                profileRuns.merge(p.key, 1, Integer::sum);
            } else {
                submit(p, p.cmds);
            }
        } finally {
            Objc.poolPop(pool);
        }
    }

    private double submit(Plan p, List<Dispatch> ds) {
        Pointer cb = Objc.send(queue, "commandBuffer");
        Pointer enc = Objc.send(cb, "computeCommandEncoder");
        for (Dispatch d : ds) {
            Objc.sendVoid(enc, "setComputePipelineState:", d.pipeline);
            for (int i = 0; i < d.binds.length; i++) {
                Bind b = d.binds[i];
                if (b != null) Objc.sendVoid(enc, "setBuffer:offset:atIndex:", buffer(p, b), b.offset, (long) i);
            }
            Objc.sendVoid(enc, "setBytes:length:atIndex:", d.params, d.paramBytes, (long) PARAM_INDEX);
            Objc.sendVoid(enc, d.threads ? "dispatchThreads:threadsPerThreadgroup:" : "dispatchThreadgroups:threadsPerThreadgroup:",
                    d.grid, d.group);
        }
        Objc.sendVoid(enc, "endEncoding");
        Objc.sendVoid(cb, "commit");
        Objc.sendVoid(cb, "waitUntilCompleted");
        long status = Objc.sendLong(cb, "status");
        if (status != MTL_COMMAND_BUFFER_STATUS_COMPLETED) {
            Pointer err = Objc.send(cb, "error");
            throw new IllegalStateException("Metal command buffer failed (status " + status + "): "
                    + (err == null ? "no error" : Objc.str(Objc.send(err, "localizedDescription"))));
        }
        return (Objc.sendDouble(cb, "GPUEndTime") - Objc.sendDouble(cb, "GPUStartTime")) * 1e3;
    }

    // =====================================================================================
    // Profiling (-Dterraindiffusion.metal.profile=true): one command buffer per dispatch, GPU time per label.
    // =====================================================================================

    private final Map<Object, Map<String, double[]>> profile = new HashMap<>();
    private final Map<Object, Integer> profileRuns = new HashMap<>();

    /** Per-plan GPU time breakdown (empty unless profiling). Times include per-command-buffer overhead. */
    public String profileReport(int topN) {
        StringBuilder sb = new StringBuilder();
        for (var e : profile.entrySet()) {
            int runs = profileRuns.getOrDefault(e.getKey(), 1);
            double total = 0;
            Map<String, Double> byKind = new TreeMap<>();
            for (var r : e.getValue().entrySet()) {
                total += r.getValue()[0];
                byKind.merge(r.getKey().split(" ")[0], r.getValue()[0] / runs, Double::sum);
            }
            sb.append(String.format("Plan %s: %.2f ms GPU per run (%d runs)%n", e.getKey(), total / runs, runs));
            byKind.forEach((k, v) -> sb.append(String.format("    %-14s %7.2f ms%n", k, v)));
            List<Map.Entry<String, double[]>> rows = new ArrayList<>(e.getValue().entrySet());
            rows.sort((x, y) -> Double.compare(y.getValue()[0], x.getValue()[0]));
            for (int i = 0; i < Math.min(topN, rows.size()); i++) {
                sb.append(String.format("    %7.3f ms  %s%n", rows.get(i).getValue()[0] / runs, rows.get(i).getKey()));
            }
        }
        return sb.toString();
    }

    // =====================================================================================
    // Ops
    // =====================================================================================

    private static ByteBuffer params(int bytes) {
        return ByteBuffer.allocate(bytes).order(ByteOrder.LITTLE_ENDIAN);
    }

    private void dispatch(String label, Pointer pipeline, Bind[] binds, ByteBuffer params, int[] grid, int[] group,
                          boolean threads) {
        byte[] bytes = params.array();
        Memory m = new Memory(Math.max(4, bytes.length));
        m.write(0, bytes, 0, bytes.length);
        requirePlan().cmds.add(new Dispatch(label, pipeline, binds, m, bytes.length,
                new Objc.MTLSize(grid[0], grid[1], grid[2]), new Objc.MTLSize(group[0], group[1], group[2]), threads));
    }

    @Override
    public Tensor upload(float[] data, int n, int c, int h, int w) {
        if (data.length != n * c * h * w) throw new IllegalArgumentException("upload size mismatch");
        if (!recording) {
            OpRec r = replay("upload", null);
            plan.staging.contents.write(r.slot, data, 0, data.length);
            return r.result;
        }
        Plan p = requirePlan();
        long s = p.slot(data.length);
        p.initialSlots.add(new long[]{s});
        p.initialData.add(data.clone());
        return record("upload", null, new Tensor(n, c, h, w, new Act(Res.STAGING, s, align(4L * data.length))), s);
    }

    @Override
    public float[] download(Tensor t) {
        Plan p = requirePlan();
        if (!recording) {
            replay("download", t);
        } else {
            record("download", t, t, -1);
            plans.put(p.key, p);
            recording = false;
            LOG.debug("Recorded Metal plan {} ({} dispatches, arena {} MB)", p.key, p.cmds.size(), p.arenaTop >> 20);
        }
        build(p);
        run(p);
        Act a = act(t);
        float[] out = new float[t.numel()];
        (a.res == Res.STAGING ? p.staging : arena).contents.read(a.offset, out, 0, out.length);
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
        return record("concatView", null, new Tensor(a.n, a.c + b.c, a.h, a.w, new ConcatV(a, sa, b, sb)), -1);
    }

    @Override
    public Tensor modulation(float[] emb, int n, Modulation m) {
        if (emb.length != n * m.emb) throw new IllegalArgumentException("embedding size mismatch");
        if (!recording) {
            OpRec r = replay("modulation", m);
            plan.staging.contents.write(r.slot, emb, 0, emb.length);
            return r.result;
        }
        if (m.emb > 2048) throw new IllegalArgumentException("modulation kernel supports emb <= 2048");
        for (int len : m.segLen) if (len > 1024) throw new IllegalArgumentException("modulation kernel supports cout <= 1024");
        Plan p = requirePlan();
        ModelWeights mw = null;
        for (ModelWeights x : modelWeights.values()) if (x.modulation == m) mw = x;
        if (mw == null) throw new IllegalStateException("Modulation belongs to no uploaded model");
        long s = p.slot(emb.length);
        p.initialSlots.add(new long[]{s});
        p.initialData.add(emb.clone());
        Tensor out = newAct(1, m.rows * n, 1, 1);
        dispatch("modulation [" + n + "x" + m.emb + "->" + m.rows + "]", pModulation, new Bind[]{
                        new Bind(Res.STAGING, s, null), new Bind(Res.MOD_SEGMENTS, 0, mw), new Bind(Res.MOD_WEIGHTS, 0, mw),
                        bind(out)},
                params(12).putInt(n).putInt(m.emb).putInt(m.rows), new int[]{m.segments(), n, 1}, new int[]{256, 1, 1}, false);
        return record("modulation", m, out, s);
    }

    @Override
    public Tensor conv(Tensor x, ConvWeight w, boolean siluInput) {
        return convImpl("conv", x, w, siluInput, 0, null, null, 0, 0);
    }

    @Override
    public Tensor convModSilu(Tensor x, ConvWeight w, boolean siluInput, Tensor scales, Modulation m, int segment) {
        if (m.segLen[segment] != w.cout) throw new IllegalArgumentException("modulation segment size mismatch");
        if (!recording) return replay("convModSilu", w).result;
        Act sa = act(scales);
        Bind aux = new Bind(sa.res, sa.offset + 4L * m.segStart[segment] * x.n, null);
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
        long[] lay = mw.layout.get(w);
        int mpad = (int) lay[1], kpad = (int) lay[2], K = w.cin * w.k * w.k;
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
        if (epilogue == 1) {
            aux = scaleBind;
        } else if (epilogue == 2) {
            if (residual.numel() != x.n * w.cout * x.h * x.w) throw new IllegalArgumentException("residual shape mismatch");
            aux = bind(residual);
        }
        Tensor out = newAct(x.n, w.cout, x.h, x.w);
        float norm = (float) Math.sqrt((1 - t) * (1 - t) + t * t);
        float wa = epilogue == 2 ? (1 - t) / norm : 0, wb = epilogue == 2 ? t / norm : 0;
        int flags = (siluInput ? 1 : 0) | (epilogue << 1);
        int np = x.n * x.h * x.w;
        // Pixel chunk so that im2col (fp16 [Kpad][chunk]) + GEMM output (fp32 [Mpad][chunk]) fit the scratch budget.
        long perPixel = 2L * kpad + 4L * mpad;
        int chunk = (int) Math.max(64, Math.min(roundUp(np, 64), SCRATCH_BYTES / perPixel / 64 * 64));
        Act bm = p.alloc(2L * kpad * chunk), cm = p.alloc(4L * mpad * chunk);
        Bind inA = bind(a), inB = b == null ? Bind.NONE : bind(b);
        Bind bmB = new Bind(Res.ARENA, bm.offset, null), cmB = new Bind(Res.ARENA, cm.offset, null);
        String label = "conv" + w.k + "x" + w.k + " " + w.name.replace(".weight", "") + " [" + x.n + "x" + x.c + "x" + x.h
                + "x" + x.w + "->" + w.cout + "]";
        for (int p0 = 0; p0 < np; p0 += chunk) {
            int pc = Math.min(chunk, np - p0), ppad = roundUp(pc, 64);
            ByteBuffer prm = params(76)
                    .putInt(x.n).putInt(x.h).putInt(x.w).putInt(a.c).putInt(b == null ? 0 : b.c).putInt(w.cout).putInt(w.k)
                    .putInt(flags).putFloat(sa).putFloat(sb).putFloat(wa).putFloat(wb).putFloat(clip)
                    .putInt(K).putInt(kpad).putInt(p0).putInt(pc).putInt(ppad).putInt(mpad);
            dispatch("im2col " + label, pIm2col, new Bind[]{inA, inB, null, bmB}, prm,
                    new int[]{ppad, ceilDiv(kpad, w.k * w.k), 1}, new int[]{64, 4, 1}, true);
            dispatch("gemm " + label, pGemm, new Bind[]{bmB, null, new Bind(Res.WEIGHTS, lay[0], mw), cmB}, prm,
                    new int[]{ppad / 64, mpad / 64, 1}, new int[]{128, 1, 1}, false);
            dispatch("epilogue " + label, pEpilogue, new Bind[]{cmB, null, null, bind(out), aux}, prm,
                    new int[]{pc, w.cout, 1}, new int[]{64, 4, 1}, true);
        }
        p.freeAct(bm);
        p.freeAct(cm);
        return record(kind, w, out, -1);
    }

    private ModelWeights weightsFor(ConvWeight w) {
        for (ModelWeights mw : modelWeights.values()) if (mw.layout.containsKey(w)) return mw;
        throw new IllegalStateException("Weight " + w.name + " belongs to no uploaded model");
    }

    @Override
    public Tensor pixelNorm(Tensor x) {
        if (!recording) return replay("pixelNorm", null).result;
        Tensor out = newAct(x.n, x.c, x.h, x.w);
        dispatch("pixelNorm " + x, pPixelNorm, new Bind[]{bind(x), null, null, bind(out)},
                params(12).putInt(x.n).putInt(x.c).putInt(x.plane()), new int[]{x.n * x.plane(), 1, 1}, new int[]{256, 1, 1}, true);
        return record("pixelNorm", null, out, -1);
    }

    private Tensor resample(Tensor x, int mode) {
        String kind = mode == 0 ? "down2" : "up2";
        if (!recording) return replay(kind, null).result;
        int ho = mode == 0 ? x.h / 2 : x.h * 2, wo = mode == 0 ? x.w / 2 : x.w * 2;
        Tensor out = newAct(x.n, x.c, ho, wo);
        dispatch(kind + " " + x, pResample, new Bind[]{bind(x), null, null, bind(out)},
                params(16).putInt(x.n * x.c).putInt(x.h).putInt(x.w).putInt(mode), new int[]{out.numel(), 1, 1},
                new int[]{256, 1, 1}, true);
        return record(kind, null, out, -1);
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
        if (C % heads != 0 || C / heads != 64) throw new IllegalArgumentException("attention requires 64 channels per head");
        Tensor out = newAct(qkv.n, C, qkv.h, qkv.w);
        int P = qkv.plane();
        dispatch("attention " + qkv, pAttention, new Bind[]{bind(qkv), null, null, bind(out)},
                params(12).putInt(qkv.n).putInt(heads).putInt(P), new int[]{ceilDiv(P, 64), heads, qkv.n},
                new int[]{64, 1, 1}, false);
        return record("attention", null, out, -1);
    }

    // Unfused primitives: the UNet only uses the fused forms on GPU backends.

    @Override
    public Tensor modSilu(Tensor x, float[] scale) {
        throw new UnsupportedOperationException("Use convModSilu on the Metal backend");
    }

    @Override
    public Tensor mpSum(Tensor a, Tensor b, float t, float clip) {
        throw new UnsupportedOperationException("Use convResidual on the Metal backend");
    }

    @Override
    public Tensor concat(Tensor a, float sa, Tensor b, float sb) {
        throw new UnsupportedOperationException("Use concatView on the Metal backend");
    }

    @Override
    public void close() {
        for (Plan p : plans.values()) p.destroy();
        plans.clear();
        for (ModelWeights mw : modelWeights.values()) mw.close();
        modelWeights.clear();
        if (arena != null) arena.close();
        arena = null;
        dummy.close();
        for (Pointer p : pipelines) Objc.release(p);
        pipelines.clear();
        Objc.release(queue);
        Objc.release(device);
    }
}
