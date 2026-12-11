package com.github.xandergos.terraindiffusionmc.nn;

/**
 * A convolution (or linear, when {@code k == 1} and applied to 1x1 maps) weight with the
 * magnitude-preserving normalization and gain already folded in, laid out as
 * {@code [cout][cin][k][k]}. Padding is always {@code k / 2} (zero padding).
 */
public final class ConvWeight {
    public final String name;
    public final int cout, cin, k;
    /** Host copy; null after {@link #releaseHostData()} (GPU backends keep their own copy). */
    public volatile float[] data;

    /** Backend-specific prepared copy (e.g. a device buffer), set lazily by the backend. */
    public volatile Object backendData;

    public ConvWeight(String name, int cout, int cin, int k, float[] data) {
        if (data != null && data.length != cout * cin * k * k) {
            throw new IllegalArgumentException("Weight '" + name + "' size mismatch");
        }
        this.name = name;
        this.cout = cout;
        this.cin = cin;
        this.k = k;
        QuantSim.apply(name, cout, cin, k, data);
        this.data = data;
    }

    /** Number of weights. */
    public int numel() {
        return cout * cin * k * k;
    }

    /** Drops the host copy once a GPU backend has uploaded it. */
    public void releaseHostData() {
        data = null;
    }

    /**
     * Folds MPConv weight normalization: {@code w / (eps + ||w|| / sqrt(N)) * gain / sqrt(fanIn)}.
     * Note the norm is over the whole tensor, as in terrain_diffusion's mp_layers.normalize(dim=None).
     */
    public static float[] foldMp(float[] raw, int fanIn, float gain) {
        double sq = 0;
        for (float v : raw) sq += (double) v * v;
        double norm = 1e-4 + Math.sqrt(sq) * Math.sqrt(1.0 / raw.length);
        double scale = gain / Math.sqrt(fanIn) / norm;
        float[] out = new float[raw.length];
        for (int i = 0; i < raw.length; i++) out[i] = (float) (raw[i] * scale);
        return out;
    }
}
