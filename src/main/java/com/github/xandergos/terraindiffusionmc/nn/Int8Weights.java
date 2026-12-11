package com.github.xandergos.terraindiffusionmc.nn;

/**
 * Int8 weight storage: most conv weights are kept as int8 with one fp32 scale per {@link #GROUP} weights and expanded
 * to the backend's working precision just before each conv, roughly halving GPU weight memory against fp16.
 *
 * <p>Groups run along each output channel in tap-major K order ({@code k = tap * cin + ci}); scales are symmetric
 * absmax / 127. Every backend quantizes the same canonical {@code [cout][cin][k][k]} weights, so all store identical
 * values. Which layers are quantized ({@link #applies}) was chosen by measuring each layer's effect on generated
 * terrain against fp32 (see NN_OPT.md, "Int8 weights"): the coarse model, the full-resolution level, the skip convs
 * and the output conv stay at full precision.
 */
public final class Int8Weights {
    public static final int GROUP = 64;
    /** Exported files (WeightExport): {@code <key>.scale} holds an int8 conv weight's scales. */
    public static final String SCALE_SUFFIX = ".scale";
    /** {@code __metadata__} "format" of exported files, whose conv weights are already folded. */
    public static final String EXPORT_FORMAT = "terrain-diffusion-vulkan/folded-int8-v1";
    private static volatile boolean enabled = !"false".equals(System.getProperty("terraindiffusion.int8Weights"));

    private Int8Weights() {}

    /** inference.int8_weights; set before the models are prepared. */
    public static void setEnabled(boolean on) {
        enabled = on;
    }

    public static boolean enabled() {
        return enabled;
    }

    /** Whether {@code w} of model {@code model} is stored as int8. */
    public static boolean applies(String model, ConvWeight w) {
        if (!enabled || "coarse".equals(model)) return false;
        int kdim = w.cin * w.k * w.k;
        if (kdim % GROUP != 0 || w.numel() < 4096) return false;
        String n = w.name;
        return !n.contains("512x512") && !n.contains("conv_skip") && !n.startsWith("out_conv");
    }

    /** A quantized weight: {@code q} in canonical {@code [cout][cin][k][k]} order, {@code scales[co * groups + g]}. */
    public static final class Quantized {
        public final int cout, cin, taps;
        public final byte[] q;
        public final float[] scales;

        Quantized(int cout, int cin, int taps, byte[] q, float[] scales) {
            this.cout = cout;
            this.cin = cin;
            this.taps = taps;
            this.q = q;
            this.scales = scales;
        }

        public int groupsPerRow() {
            return cin * taps / GROUP;
        }

        /** Scale index of canonical element (co, ci, tap). */
        public int scaleIndex(int co, int ci, int tap) {
            return co * groupsPerRow() + (tap * cin + ci) / GROUP;
        }

        /** Expands output channel {@code co}'s row ({@code cin * taps} weights, canonical order) into {@code dst}. */
        public void expandRow(int co, float[] dst, int dstOff) {
            int row = co * cin * taps, sBase = co * groupsPerRow();
            // Tap-major groups: for each tap, runs of channels share one scale.
            for (int t = 0; t < taps; t++) {
                int kt0 = t * cin;
                for (int ci = 0; ci < cin; ) {
                    int g = (kt0 + ci) / GROUP;
                    int end = Math.min(cin, (g + 1) * GROUP - kt0);
                    float s = scales[sBase + g];
                    for (; ci < end; ci++) {
                        int i = ci * taps + t;
                        dst[dstOff + i] = q[row + i] * s;
                    }
                }
            }
        }
    }

    /** Whether {@code st} was written by WeightExport (conv weights folded, mostly int8). */
    public static boolean isExported(Safetensors st) {
        return EXPORT_FORMAT.equals(st.metadata().get("format"));
    }

    /** Canonical-order floats from exported int8 values and scales ({@code [cout][groups]}). */
    public static float[] dequantize(int cout, int cin, int taps, byte[] q, float[] scales) {
        Quantized qz = new Quantized(cout, cin, taps, q, scales);
        int kdim = cin * taps;
        if (q.length != cout * kdim || scales.length != cout * qz.groupsPerRow()) {
            throw new IllegalArgumentException("int8 weight size mismatch");
        }
        float[] out = new float[q.length];
        for (int co = 0; co < cout; co++) qz.expandRow(co, out, co * kdim);
        return out;
    }

    /** Quantizes {@code w}'s host data. */
    public static Quantized quantize(ConvWeight w) {
        return quantize(w.data, w.cout, w.cin, w.k * w.k);
    }

    /** Quantizes canonical {@code [cout][cin][taps]} weights. */
    public static Quantized quantize(float[] d, int cout, int cin, int taps) {
        int kdim = cin * taps, groups = kdim / GROUP;
        byte[] q = new byte[d.length];
        float[] scales = new float[cout * groups];
        float[] amax = new float[groups];
        for (int co = 0; co < cout; co++) {
            int row = co * kdim;
            java.util.Arrays.fill(amax, 0f);
            for (int ci = 0; ci < cin; ci++)
                for (int t = 0; t < taps; t++) {
                    int g = (t * cin + ci) / GROUP;
                    amax[g] = Math.max(amax[g], Math.abs(d[row + ci * taps + t]));
                }
            for (int g = 0; g < groups; g++) scales[co * groups + g] = amax[g] / 127f;
            for (int ci = 0; ci < cin; ci++)
                for (int t = 0; t < taps; t++) {
                    float s = scales[co * groups + (t * cin + ci) / GROUP];
                    int v = s == 0 ? 0 : Math.round(d[row + ci * taps + t] / s);
                    q[row + ci * taps + t] = (byte) Math.max(-127, Math.min(127, v));
                }
        }
        return new Quantized(cout, cin, taps, q, scales);
    }

    /**
     * Whether model {@code model}'s per-block modulation weights ({@code emb_linear}) are kept as fp16 (on the GPU and
     * in exported files). Not int8: that roughly doubles the terrain error.
     */
    public static boolean halfModulation(String model) {
        return enabled && !"coarse".equals(model);
    }
}
