package com.github.xandergos.terraindiffusionmc.nn;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;

/**
 * Inference-only port of terrain_diffusion's {@code EDMUnet2D} (EDM2-style magnitude-preserving UNet).
 *
 * <p>Weights are loaded from the diffusers safetensors checkpoint with the MP weight normalization and
 * learned gains folded in. The (tiny) embedding network runs on the CPU in plain Java; the spatial
 * network is expressed in terms of {@link Ops} so it can run on any backend.
 */
public final class UNet {

    private static final float SILU_SCALE = 1f / 0.596f;

    private final String name;
    private final UNetConfig cfg;

    // Embedding network (CPU).
    private final float[] noiseFreqs;
    private final float[] noisePhases; // null for positional embedding
    private final float[] noiseLinear; // [emb][noiseDims]
    private final List<CondLayer> condLayers = new ArrayList<>();
    private final float[] embWeights;

    // Spatial network.
    private ConvWeight encConv;
    private final List<Block> enc = new ArrayList<>();
    private final List<Block> dec = new ArrayList<>();
    private final ConvWeight outConv;

    private record CondLayer(UNetConfig.CondType type, int dim, float[] freqs, float[] phases, float[] linear) {}

    private static final class Block {
        String name;
        boolean enc;
        int resample; // -1 down, 0 keep, +1 up
        boolean takesSkip;
        int cin, cout, heads;
        ConvWeight res0, res1, skip, qkv, proj;
        float[] embLinear; // [cout][emb], gain folded
        int index;         // segment index in the modulation
    }

    // All blocks' emb_linear weights, stacked so the backend computes every block's scale in one pass.
    private final List<Block> allBlocks = new ArrayList<>();
    private final Modulation modulation;

    private UNet(String name, UNetConfig cfg, Safetensors st) throws IOException {
        this.name = name;
        this.cfg = cfg;
        int emb = cfg.embChannels;

        // --- Embeddings ---
        if (cfg.noiseEmbDims <= 0) throw new IOException("noise_emb_dims must be > 0");
        noiseFreqs = st.read("noise_fourier.freqs");
        noisePhases = cfg.positionalNoiseEmbedding ? null : st.read("noise_fourier.phases");
        noiseLinear = linear(st, "noise_linear.weight", emb, cfg.noiseEmbDims, 1f);
        List<Float> weights = new ArrayList<>();
        weights.add(1f);
        for (int i = 0; i < cfg.condInputs.size(); i++) {
            UNetConfig.CondInput ci = cfg.condInputs.get(i);
            String p = "conditional_layers." + i;
            if (ci.type() == UNetConfig.CondType.FLOAT) {
                condLayers.add(new CondLayer(ci.type(), ci.dim(), st.read(p + ".0.freqs"), st.read(p + ".0.phases"),
                        linear(st, p + ".1.weight", emb, ci.dim(), 1f)));
            } else {
                condLayers.add(new CondLayer(ci.type(), ci.dim(), null, null,
                        linear(st, p + ".weight", emb, ci.dim(), 1f)));
            }
            weights.add(ci.weight());
        }
        embWeights = new float[weights.size()];
        for (int i = 0; i < embWeights.length; i++) embWeights[i] = weights.get(i);

        // --- Encoder ---
        int levels = cfg.channelMults.length;
        int cout = cfg.inChannels + 1;
        List<Integer> skipChannels = new ArrayList<>();
        for (int level = 0; level < levels; level++) {
            int channels = cfg.modelChannels * cfg.channelMults[level];
            String res = resName(level);
            if (level == 0) {
                int cin = cout;
                cout = channels;
                encConv = conv(st, "enc." + res + "_conv.weight", cout, cin, 3, 1f);
                skipChannels.add(cout);
            } else {
                enc.add(block(st, "enc." + res + "_down", cout, cout, true, -1, false));
                skipChannels.add(cout);
            }
            for (int idx = 0; idx < cfg.layersPerBlock[level]; idx++) {
                int cin = cout;
                cout = channels;
                enc.add(block(st, "enc." + res + "_block" + idx, cin, cout, true, 0, hasAttention(level)));
                skipChannels.add(cout);
            }
        }

        // --- Decoder ---
        for (int level = levels - 1; level >= 0; level--) {
            int channels = cfg.modelChannels * cfg.channelMults[level];
            String res = resName(level);
            if (level == levels - 1) {
                dec.add(block(st, "dec." + res + "_in0", cout, cout, false, 0, cfg.midblockAttention));
                dec.add(block(st, "dec." + res + "_in1", cout, cout, false, 0, false));
            } else {
                dec.add(block(st, "dec." + res + "_up", cout, cout, false, +1, false));
            }
            for (int idx = 0; idx < cfg.layersPerBlock[level] + 1; idx++) {
                int cin = cout + skipChannels.remove(skipChannels.size() - 1);
                cout = channels;
                Block b = block(st, "dec." + res + "_block" + idx, cin, cout, false, 0, hasAttention(level));
                b.takesSkip = true;
                dec.add(b);
            }
        }
        allBlocks.addAll(enc);
        allBlocks.addAll(dec);
        int[] segLen = new int[allBlocks.size()];
        float[][] segW = new float[allBlocks.size()][];
        for (int i = 0; i < allBlocks.size(); i++) {
            Block b = allBlocks.get(i);
            b.index = i;
            segLen[i] = b.cout;
            segW[i] = b.embLinear;
            b.embLinear = null;
        }
        modulation = new Modulation(emb, segLen, segW);
        float outGain = cfg.disableOutGain ? 1f : scalar(st, "out_gain");
        outConv = conv(st, "out_conv.weight", cfg.outChannels, cout, 3, outGain);
    }

    /** Loads a model from a diffusers model folder (config.json + diffusion_pytorch_model.safetensors). */
    public static UNet load(String name, Path configJson, Path safetensors) throws IOException {
        return load(name, configJson, safetensors, true);
    }

    /**
     * @param convData false to skip reading conv weights (they get shapes only, {@code data == null}): for a GPU
     *                 backend that uploads them from its own prepared-weight cache.
     */
    public static UNet load(String name, Path configJson, Path safetensors, boolean convData) throws IOException {
        return load(name, configJson, Safetensors.open(safetensors), convData);
    }

    /** As {@link #load(String, Path, Path, boolean)}, from an open file (or one model's view of a bundle). */
    public static UNet load(String name, Path configJson, Safetensors st, boolean convData) throws IOException {
        SKIP_CONV_DATA.set(!convData);
        QuantSim.MODEL.set(name);
        try {
            return new UNet(name, UNetConfig.load(configJson), st);
        } finally {
            QuantSim.MODEL.remove();
            SKIP_CONV_DATA.remove();
        }
    }

    public String name() {
        return name;
    }

    public UNetConfig config() {
        return cfg;
    }

    /**
     * Frees the host copies of the large weights (conv kernels and modulation) after a GPU backend has
     * uploaded them. The model can then only run on that backend.
     */
    public void releaseHostWeights() {
        for (ConvWeight w : convWeights()) w.releaseHostData();
        modulation.releaseHostData();
    }

    public Modulation modulation() {
        return modulation;
    }

    /** All conv weights, for backends that want to prepare them up front. */
    public List<ConvWeight> convWeights() {
        List<ConvWeight> r = new ArrayList<>();
        r.add(encConv);
        for (List<Block> list : List.of(enc, dec)) {
            for (Block b : list) {
                for (ConvWeight w : new ConvWeight[]{b.res0, b.res1, b.skip, b.qkv, b.proj}) {
                    if (w != null) r.add(w);
                }
            }
        }
        r.add(outConv);
        return r;
    }

    private boolean hasAttention(int level) {
        return cfg.attnResolutions.contains(cfg.imageSize >> level);
    }

    private String resName(int level) {
        int r = cfg.imageSize >> level;
        return r + "x" + r;
    }

    private Block block(Safetensors st, String p, int cin, int cout, boolean encMode, int resample, boolean attention)
            throws IOException {
        Block b = new Block();
        b.name = p;
        b.enc = encMode;
        b.resample = resample;
        b.cin = cin;
        b.cout = cout;
        b.res0 = conv(st, p + ".conv_res0.weight", cout, encMode ? cout : cin, 3, 1f);
        b.res1 = conv(st, p + ".conv_res1.weight", cout, cout, 3, 1f);
        if (cin != cout) b.skip = conv(st, p + ".conv_skip.weight", cout, cin, 1, 1f);
        b.embLinear = linear(st, p + ".emb_linear.weight", cout, cfg.embChannels, scalar(st, p + ".emb_gain"));
        if (attention) {
            b.heads = cout / cfg.channelsPerHead;
            b.qkv = conv(st, p + ".attn_qkv.weight", cout * 3, cout, 1, 1f);
            b.proj = conv(st, p + ".attn_proj.weight", cout, cout, 1, 1f);
        }
        return b;
    }

    private static final ThreadLocal<Boolean> SKIP_CONV_DATA = ThreadLocal.withInitial(() -> false);

    private static ConvWeight conv(Safetensors st, String key, int cout, int cin, int k, float gain) throws IOException {
        int[] expected = k == 0 ? new int[]{cout, cin} : new int[]{cout, cin, k, k};
        checkShape(st, key, expected);
        if (SKIP_CONV_DATA.get()) return new ConvWeight(key, cout, cin, k, null);
        if (Int8Weights.isExported(st)) {
            // Already folded: int8 with per-group scales, or plain (fp16) for the layers kept at full precision.
            float[] data = st.has(key + Int8Weights.SCALE_SUFFIX)
                    ? Int8Weights.dequantize(cout, cin, k * k, st.readInt8(key), st.read(key + Int8Weights.SCALE_SUFFIX))
                    : st.read(key);
            return new ConvWeight(key, cout, cin, k, data);
        }
        float[] raw = st.read(key);
        return new ConvWeight(key, cout, cin, k, ConvWeight.foldMp(raw, cin * k * k, gain));
    }

    private static float[] linear(Safetensors st, String key, int out, int in, float gain) throws IOException {
        checkShape(st, key, new int[]{out, in});
        return ConvWeight.foldMp(st.read(key), in, gain);
    }

    private static float scalar(Safetensors st, String key) throws IOException {
        checkShape(st, key, new int[0]);
        return st.read(key)[0];
    }

    private static void checkShape(Safetensors st, String key, int[] expected) throws IOException {
        int[] actual = st.entry(key).shape();
        if (!java.util.Arrays.equals(actual, expected)) {
            throw new IOException("Tensor '" + key + "' has shape " + java.util.Arrays.toString(actual)
                    + ", expected " + java.util.Arrays.toString(expected));
        }
    }

    // =====================================================================================
    // Embedding network (CPU)
    // =====================================================================================

    /**
     * Computes the conditioning embedding for each batch element.
     *
     * @param noiseLabels length n
     * @param conds       one array per conditional input: FLOAT inputs have length n, TENSOR inputs n * dim
     * @return [n][embChannels]
     */
    float[][] computeEmbedding(float[] noiseLabels, float[][] conds) {
        int n = noiseLabels.length;
        int nCond = condLayers.size();
        if ((conds == null ? 0 : conds.length) != nCond) {
            throw new IllegalArgumentException(name + ": expected " + nCond + " conditional inputs");
        }
        int emb = cfg.embChannels;
        double wNorm = 0;
        for (float w : embWeights) wNorm += w * w;
        wNorm = Math.sqrt(wNorm);

        float[][] out = new float[n][emb];
        for (int b = 0; b < n; b++) {
            double[] acc = new double[emb];
            float[] f = fourier(noiseLabels[b], noiseFreqs, noisePhases);
            addMatVec(acc, noiseLinear, f, embWeights[0]);
            for (int i = 0; i < nCond; i++) {
                CondLayer cl = condLayers.get(i);
                float w = embWeights[i + 1];
                if (cl.type == UNetConfig.CondType.FLOAT) {
                    float[] ff = fourier(conds[i][b], cl.freqs, cl.phases);
                    addMatVec(acc, cl.linear, ff, w);
                } else {
                    float[] v = new float[cl.dim];
                    System.arraycopy(conds[i], b * cl.dim, v, 0, cl.dim);
                    double[] tmp = new double[emb];
                    addMatVec(tmp, cl.linear, v, 1f);
                    for (int j = 0; j < emb; j++) acc[j] += w * mpSilu(tmp[j]);
                }
            }
            for (int j = 0; j < emb; j++) out[b][j] = (float) mpSilu(acc[j] / wNorm);
        }
        return out;
    }

    /** MPFourier (with phases) or MPPositionalEmbedding (phases == null). */
    private static float[] fourier(float x, float[] freqs, float[] phases) {
        if (phases == null) {
            int half = freqs.length;
            float[] y = new float[2 * half];
            for (int i = 0; i < half; i++) {
                double a = (double) x * freqs[i];
                // Match float32 evaluation in the reference implementation.
                float af = (float) a;
                y[i] = (float) (Math.sin(af) * Math.sqrt(2));
                y[half + i] = (float) (Math.cos(af) * Math.sqrt(2));
            }
            return y;
        }
        float[] y = new float[freqs.length];
        for (int i = 0; i < freqs.length; i++) {
            float a = x * freqs[i] + phases[i];
            y[i] = (float) (Math.cos(a) * Math.sqrt(2));
        }
        return y;
    }

    private static void addMatVec(double[] acc, float[] m, float[] v, float scale) {
        int rows = acc.length, cols = v.length;
        for (int r = 0; r < rows; r++) {
            double s = 0;
            int base = r * cols;
            for (int c = 0; c < cols; c++) s += (double) m[base + c] * v[c];
            acc[r] += scale * s;
        }
    }

    private static double mpSilu(double x) {
        return x / (1 + Math.exp(-x)) / 0.596;
    }

    // =====================================================================================
    // Forward
    // =====================================================================================

    /**
     * Runs the model.
     *
     * @param x           input, [n][inChannels][h][w] flattened
     * @param noiseLabels length n
     * @param conds       conditional inputs (see {@link #computeEmbedding})
     * @return output, [n][outChannels][h][w] flattened
     */
    public float[] forward(Ops ops, float[] x, int n, int h, int w, float[] noiseLabels, float[][] conds) {
        int levels = cfg.channelMults.length;
        int div = 1 << (levels - 1);
        if (h % div != 0 || w % div != 0) {
            throw new IllegalArgumentException(name + ": spatial size must be divisible by " + div);
        }
        if (x.length != n * cfg.inChannels * h * w) {
            throw new IllegalArgumentException(name + ": input size mismatch");
        }
        if (noiseLabels.length != n) {
            throw new IllegalArgumentException(name + ": noise label count mismatch");
        }
        float[][] emb = computeEmbedding(noiseLabels, conds);
        float[] embFlat = new float[n * cfg.embChannels];
        for (int b = 0; b < n; b++) System.arraycopy(emb[b], 0, embFlat, b * cfg.embChannels, cfg.embChannels);

        // Append the constant ones channel (acts as a bias for the first conv).
        int cin = cfg.inChannels, hw = h * w;
        float[] xin = new float[n * (cin + 1) * hw];
        for (int b = 0; b < n; b++) {
            System.arraycopy(x, b * cin * hw, xin, b * (cin + 1) * hw, cin * hw);
            java.util.Arrays.fill(xin, (b * (cin + 1) + cin) * hw, (b * (cin + 1) + cin + 1) * hw, 1f);
        }

        ops.begin(new PlanKey(this, n, h, w));
        try {
            Tensor scales = ops.modulation(embFlat, n, modulation);
            Tensor input = ops.upload(xin, n, cin + 1, h, w);
            Deque<Tensor> skips = new ArrayDeque<>();
            Tensor cur = ops.conv(input, encConv, false);
            ops.release(input);
            skips.push(cur);
            for (Block b : enc) {
                cur = runBlock(ops, b, cur, scales);
                skips.push(cur);
            }
            // Encoder outputs are owned by the skip stack and released when popped.
            boolean curOwned = false;
            for (Block b : dec) {
                Tensor in = cur;
                boolean inOwned = curOwned;
                if (b.takesSkip) {
                    Tensor skip = skips.pop();
                    float wa = 1 - cfg.concatBalance, wb = cfg.concatBalance;
                    double c = Math.sqrt((cur.c + skip.c) / (double) (wa * wa + wb * wb));
                    float sa = (float) (c / Math.sqrt(cur.c) * wa);
                    float sb = (float) (c / Math.sqrt(skip.c) * wb);
                    in = ops.concatView(cur, sa, skip, sb);
                    Tensor out = runBlock(ops, b, in, scales);
                    ops.release(in);
                    if (curOwned) ops.release(cur);
                    ops.release(skip);
                    cur = out;
                    curOwned = true;
                    continue;
                }
                Tensor out = runBlock(ops, b, in, scales);
                if (inOwned) ops.release(in);
                cur = out;
                curOwned = true;
            }
            while (!skips.isEmpty()) {
                Tensor s = skips.pop();
                if (s != cur) ops.release(s);
            }
            Tensor y = ops.conv(cur, outConv, false);
            if (curOwned) ops.release(cur);
            ops.release(scales);
            float[] result = ops.download(y);
            ops.release(y);
            return result;
        } finally {
            ops.end();
        }
    }

    /** Runs one UNetBlock. Never releases {@code x}. */
    private Tensor runBlock(Ops ops, Block b, Tensor x, Tensor scales) {
        Tensor h = x;
        boolean own = false;
        if (b.resample != 0) {
            h = b.resample < 0 ? ops.down2(x) : ops.up2(x);
            own = true;
        }
        if (b.enc) {
            if (b.skip != null) {
                Tensor t = ops.conv(h, b.skip, false);
                if (own) ops.release(h);
                h = t;
                own = true;
            }
            Tensor t = ops.pixelNorm(h);
            if (own) ops.release(h);
            h = t;
            own = true;
        }
        Tensor y1 = ops.convModSilu(h, b.res0, true, scales, modulation, b.index);
        if (!b.enc && b.skip != null) {
            Tensor t = ops.conv(h, b.skip, false);
            if (own) ops.release(h);
            h = t;
            own = true;
        }
        float clip = cfg.clipAct;
        Tensor out = ops.convResidual(y1, b.res1, false, h, cfg.resBalance, b.qkv == null ? clip : 0f);
        ops.release(y1);
        if (own) ops.release(h);
        if (b.qkv != null) {
            Tensor qkv = ops.conv(out, b.qkv, false);
            Tensor a = ops.attention(qkv, b.heads);
            ops.release(qkv);
            Tensor o2 = ops.convResidual(a, b.proj, false, out, cfg.attnBalance, clip);
            ops.release(a);
            ops.release(out);
            out = o2;
        }
        return out;
    }

    /** Identifies a forward call sequence: same model and input shape means the same op sequence. */
    public record PlanKey(UNet model, int n, int h, int w) {}

    /** Convenience to load {@code <dir>/<sub>/config.json} and its safetensors. */
    public static UNet loadDiffusersFolder(String name, Path folder) throws IOException {
        return load(name, folder.resolve("config.json"), folder.resolve("diffusion_pytorch_model.safetensors"));
    }
}
