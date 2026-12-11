package com.github.xandergos.terraindiffusionmc.world;

import com.github.xandergos.terraindiffusionmc.infinitetensor.FloatTensor;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider;
import com.github.xandergos.terraindiffusionmc.pipeline.WorldPipelineModelConfig;

import java.util.concurrent.ConcurrentHashMap;

/**
 * Vanilla climate parameters from the coarse model only: cheap anywhere in the world, so biome searches (stronghold
 * placement, /locate biome, explorer maps) need not run the full-resolution terrain model across the map.
 *
 * <p>Coarse pixels are bilinearly interpolated. The values approximate (do not equal) those used for chunk
 * generation, which come from the full-resolution tiles; searches only need to find roughly the right area.
 */
public final class CoarseClimate {
    /** Coarse pixels per cached window side. One coarse pixel covers 32 x latentCompression native pixels. */
    private static final int WINDOW = 32;
    private static final ConcurrentHashMap<Long, Window> WINDOWS = new ConcurrentHashMap<>();
    private static volatile long epoch = -1;

    private CoarseClimate() {
    }

    private record Window(long epoch, float[][] channels) {
    }

    /** Vanilla parameter {@code param} (see VanillaClimate) at block (x, z). */
    public static float parameter(int param, int x, int z) {
        int scale = WorldScaleManager.getCurrentScale();
        int stride = 32 * WorldPipelineModelConfig.latentCompression();
        // Block -> native pixel -> continuous coarse coordinate (pixel centres at integer + 0.5).
        double ci = (Math.floorDiv(z, scale) + 0.5) / stride - 0.5;
        double cj = (Math.floorDiv(x, scale) + 0.5) / stride - 0.5;
        int i0 = (int) Math.floor(ci), j0 = (int) Math.floor(cj);
        float fi = (float) (ci - i0), fj = (float) (cj - j0);
        float[] corners = new float[4];
        float[] p = new float[VanillaClimate.COUNT];
        for (int k = 0; k < 4; k++) {
            int ii = i0 + (k >> 1), jj = j0 + (k & 1);
            float[] c = pixel(ii, jj);
            VanillaClimate.compute(c[1], c[2], c[3], c[0], p);
            corners[k] = p[param];
        }
        float top = corners[0] + fj * (corners[1] - corners[0]);
        float bottom = corners[2] + fj * (corners[3] - corners[2]);
        return top + fi * (bottom - top);
    }

    /** Approximate surface Y at block (x, z) from bilinearly interpolated coarse elevation. */
    public static int surfaceY(int x, int z) {
        float metres = elevation(x, z);
        return HeightConverter.convertToMinecraftHeight((short) Math.max(-32768, Math.min(32767, Math.round(metres))));
    }

    /** Bilinearly interpolated coarse elevation at block (x, z), metres (negative below sea level). */
    public static float elevation(int x, int z) {
        int scale = WorldScaleManager.getCurrentScale();
        int stride = 32 * WorldPipelineModelConfig.latentCompression();
        double ci = (Math.floorDiv(z, scale) + 0.5) / stride - 0.5;
        double cj = (Math.floorDiv(x, scale) + 0.5) / stride - 0.5;
        int i0 = (int) Math.floor(ci), j0 = (int) Math.floor(cj);
        float fi = (float) (ci - i0), fj = (float) (cj - j0);
        float e00 = pixel(i0, j0)[0], e01 = pixel(i0, j0 + 1)[0], e10 = pixel(i0 + 1, j0)[0], e11 = pixel(i0 + 1, j0 + 1)[0];
        float top = e00 + fj * (e01 - e00), bottom = e10 + fj * (e11 - e10);
        return top + fi * (bottom - top);
    }

    /** {elevation m, temperature C, seasonality, precipitation mm} of one coarse pixel. */
    private static float[] pixel(int ci, int cj) {
        com.github.xandergos.terraindiffusionmc.Lifecycle.awaitWorld();
        long current = LocalTerrainProvider.cacheEpoch();
        if (current != epoch) {
            WINDOWS.clear();
            epoch = current;
        }
        int wi = Math.floorDiv(ci, WINDOW), wj = Math.floorDiv(cj, WINDOW);
        long key = ((long) wi << 32) ^ (wj & 0xffffffffL);
        Window w = WINDOWS.get(key);
        if (w == null || w.epoch != current) {
            w = new Window(current, load(wi * WINDOW, wj * WINDOW));
            WINDOWS.put(key, w);
        }
        int idx = (ci - wi * WINDOW) * WINDOW + (cj - wj * WINDOW);
        return new float[]{w.channels[0][idx], w.channels[1][idx], w.channels[2][idx], w.channels[3][idx]};
    }

    private static float[][] load(int ci0, int cj0) {
        FloatTensor slice;
        try {
            slice = LocalTerrainProvider.getPipelineCoarse(ci0, cj0, ci0 + WINDOW, cj0 + WINDOW);
        } catch (Exception e) {
            throw new IllegalStateException("coarse climate unavailable", e);
        }
        int n = WINDOW * WINDOW;
        float[][] out = new float[4][n];
        for (int px = 0; px < n; px++) {
            float weight = slice.data[6 * n + px];
            float[] raw = new float[6];
            for (int ch = 0; ch < 6; ch++) raw[ch] = weight > 1e-6f ? slice.data[ch * n + px] / weight : 0f;
            out[0][px] = Math.signum(raw[0]) * raw[0] * raw[0]; // signed-sqrt elevation -> metres
            out[1][px] = raw[2]; // temperature
            out[2][px] = raw[3]; // temperature seasonality
            out[3][px] = raw[4]; // precipitation
        }
        return out;
    }
}
