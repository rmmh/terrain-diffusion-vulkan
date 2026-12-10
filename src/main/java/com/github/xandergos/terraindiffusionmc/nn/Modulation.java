package com.github.xandergos.terraindiffusionmc.nn;

/**
 * The per-block embedding modulation of a UNet: every block's {@code emb_linear} weight (gain folded)
 * stacked into one {@code [rows][emb]} matrix. For block segment {@code s} and sample {@code b} the scale is
 * {@code c = W_s emb_b + 1; c /= sqrt(mean(c^2) + 1e-8)}.
 *
 * <p>Segments start at multiples of {@link #SEGMENT_ALIGN} rows so that a backend can lay the result out as
 * {@code [segStart * n + b * segLen + r]} and bind each segment at an aligned offset (64 floats * n is
 * always a multiple of 256 bytes).
 */
public final class Modulation {
    public static final int SEGMENT_ALIGN = 128;

    public final int emb;
    /** Total rows including alignment padding. */
    public final int rows;
    public final int[] segStart;
    public final int[] segLen;
    /** [rows][emb], padding rows are zero. Null after {@link #releaseHostData()}. */
    public volatile float[] weight;

    /** Backend-specific prepared copy, set lazily by the backend. */
    public volatile Object backendData;

    Modulation(int emb, int[] segLen, float[][] segWeights) {
        this.emb = emb;
        this.segLen = segLen.clone();
        this.segStart = new int[segLen.length];
        int r = 0;
        for (int i = 0; i < segLen.length; i++) {
            segStart[i] = r;
            r += (segLen[i] + SEGMENT_ALIGN - 1) / SEGMENT_ALIGN * SEGMENT_ALIGN;
        }
        this.rows = r;
        this.weight = new float[rows * emb];
        for (int i = 0; i < segLen.length; i++) {
            System.arraycopy(segWeights[i], 0, weight, segStart[i] * emb, segLen[i] * emb);
        }
    }

    /** Drops the host copy once a GPU backend has uploaded it. */
    public void releaseHostData() {
        weight = null;
    }

    public int segments() {
        return segLen.length;
    }

    /** Index of scale (segment, sample b, row r) in the {@code rows * n} result. */
    public int index(int segment, int n, int b, int r) {
        return segStart[segment] * n + b * segLen[segment] + r;
    }

    /** Reference CPU implementation. Returns {@code rows * n} floats laid out per {@link #index}. */
    public float[] computeCpu(float[] embFlat, int n) {
        float[] weight = this.weight;
        if (weight == null) throw new IllegalStateException("Modulation host weights were released");
        float[] out = new float[rows * n];
        java.util.stream.IntStream.range(0, segments() * n).parallel().forEach(task -> {
            int s = task / n, b = task % n;
            int len = segLen[s], start = segStart[s];
            float[] c = new float[len];
            double ms = 0;
            int eb = b * emb;
            for (int r = 0; r < len; r++) {
                int base = (start + r) * emb;
                float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
                int k = 0;
                for (; k + 8 <= emb; k += 8) {
                    s0 += weight[base + k] * embFlat[eb + k];
                    s1 += weight[base + k + 1] * embFlat[eb + k + 1];
                    s2 += weight[base + k + 2] * embFlat[eb + k + 2];
                    s3 += weight[base + k + 3] * embFlat[eb + k + 3];
                    s4 += weight[base + k + 4] * embFlat[eb + k + 4];
                    s5 += weight[base + k + 5] * embFlat[eb + k + 5];
                    s6 += weight[base + k + 6] * embFlat[eb + k + 6];
                    s7 += weight[base + k + 7] * embFlat[eb + k + 7];
                }
                float sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
                for (; k < emb; k++) sum += weight[base + k] * embFlat[eb + k];
                c[r] = sum + 1;
                ms += (double) c[r] * c[r];
            }
            float inv = (float) (1 / Math.sqrt(ms / len + 1e-8));
            int o = start * n + b * len;
            for (int r = 0; r < len; r++) out[o + r] = c[r] * inv;
        });
        return out;
    }
}
