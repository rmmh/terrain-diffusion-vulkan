package com.github.xandergos.terraindiffusionmc.nn;

import java.util.Locale;

/**
 * Research hook: simulates weight-only quantization by rounding each conv weight to a quantized grid at load time
 * ({@code -Dterraindiffusion.weightQuant=<scheme>}), so any backend runs the quantized model unchanged. Groups run
 * along each output channel in tap-major K order (k = tap * cin + ci), as a dequantizing kernel would read them.
 *
 * <p>Schemes: {@code int8} (per output channel), {@code int8g<N>}, {@code int4g<N>} (symmetric absmax per group of
 * N), {@code int4g<N>mse} (clipping chosen per group to minimize squared error), {@code fp8} (e4m3 with a per output
 * channel scale), {@code fp8g<N>}. Optional {@code ,skip=<substring>} keeps matching layers at full precision
 * (repeatable), and {@code ,min=<numel>} keeps layers smaller than that.
 */
public final class QuantSim {
    private static final String SPEC = System.getProperty("terraindiffusion.weightQuant");

    /** The model being loaded (for {@code ,model=<name>}). */
    static final ThreadLocal<String> MODEL = new ThreadLocal<>();

    private QuantSim() {}

    public static boolean enabled() {
        return SPEC != null && !SPEC.isBlank();
    }

    /** Applies the configured scheme to {@code data} ({@code [cout][cin][k][k]}) in place. */
    public static void apply(String name, int cout, int cin, int k, float[] data) {
        if (!enabled() || data == null) return;
        String[] parts = SPEC.toLowerCase(Locale.ROOT).split(",");
        String scheme = parts[0];
        long min = 0;
        for (int i = 1; i < parts.length; i++) {
            if (parts[i].startsWith("skip=") && name.toLowerCase(Locale.ROOT).contains(parts[i].substring(5))) return;
            if (parts[i].startsWith("min=")) min = Long.parseLong(parts[i].substring(4));
            if (parts[i].startsWith("model=") && !parts[i].substring(6).equals(MODEL.get())) return;
            if (parts[i].startsWith("only=") && !name.toLowerCase(Locale.ROOT).contains(parts[i].substring(5))) return;
        }
        if (data.length < min) return;
        boolean fp8 = scheme.startsWith("fp8");
        boolean mse = scheme.endsWith("mse");
        String s = mse ? scheme.substring(0, scheme.length() - 3) : scheme;
        int bits = fp8 ? 8 : s.startsWith("int4") ? 4 : s.startsWith("int8") ? 8 : -1;
        if (bits < 0) throw new IllegalArgumentException("Unknown weightQuant scheme " + SPEC);
        int gi = s.indexOf('g');
        int taps = k * k, kdim = cin * taps;
        int group = gi >= 0 ? Integer.parseInt(s.substring(gi + 1)) : kdim;
        float[] g = new float[group];
        int[] idx = new int[group];
        for (int co = 0; co < cout; co++) {
            int base = co * kdim;
            // Tap-major K: position p -> (tap = p / cin, ci = p % cin) -> data[base + ci * taps + tap].
            for (int p0 = 0; p0 < kdim; p0 += group) {
                int n = Math.min(group, kdim - p0);
                for (int j = 0; j < n; j++) {
                    int p = p0 + j, tap = p / cin, ci = p % cin;
                    idx[j] = base + ci * taps + tap;
                    g[j] = data[idx[j]];
                }
                if (fp8) quantFp8(g, n);
                else quantInt(g, n, bits, mse);
                for (int j = 0; j < n; j++) data[idx[j]] = g[j];
            }
        }
    }

    private static void quantInt(float[] g, int n, int bits, boolean mse) {
        float amax = 0;
        for (int j = 0; j < n; j++) amax = Math.max(amax, Math.abs(g[j]));
        if (amax == 0) return;
        int qmax = (1 << (bits - 1)) - 1;
        float best = amax;
        if (mse) {
            double bestErr = Double.MAX_VALUE;
            for (int c = 0; c <= 40; c++) {
                float clip = amax * (1f - 0.0125f * c);
                double err = 0;
                float sc = clip / qmax;
                for (int j = 0; j < n; j++) {
                    float q = Math.max(-qmax, Math.min(qmax, Math.round(g[j] / sc))) * sc;
                    err += (double) (q - g[j]) * (q - g[j]);
                }
                if (err < bestErr) {
                    bestErr = err;
                    best = clip;
                }
            }
        }
        float sc = best / qmax;
        for (int j = 0; j < n; j++) g[j] = Math.max(-qmax, Math.min(qmax, Math.round(g[j] / sc))) * sc;
    }

    /** e4m3 (max 448, 3 mantissa bits, subnormals) with the group's absmax mapped to 448. */
    private static void quantFp8(float[] g, int n) {
        float amax = 0;
        for (int j = 0; j < n; j++) amax = Math.max(amax, Math.abs(g[j]));
        if (amax == 0) return;
        float sc = amax / 448f;
        for (int j = 0; j < n; j++) g[j] = e4m3(g[j] / sc) * sc;
    }

    private static float e4m3(float v) {
        float a = Math.abs(v);
        if (a == 0) return 0;
        int e = Math.max(-6, Math.getExponent(a)); // min normal exponent -6; below it subnormals share 2^-6
        float step = (float) Math.scalb(1.0, e - 3);
        float q = Math.min(448f, Math.round(a / step) * step);
        return Math.copySign(q, v);
    }
}
