package com.github.xandergos.terraindiffusionmc.world;

/**
 * Converts the model's physical climate (degrees C, mm/year, metres) into the parameters vanilla's multi-noise
 * biome source reads (temperature, humidity, continentalness, erosion; each about -1..1), so vanilla chooses every
 * biome, including cave biomes, from Terrain Diffusion's terrain and climate.
 *
 * <p>The knots place vanilla's own band boundaries (Climate parameter quantiles used by
 * OverworldBiomeBuilder) at physically sensible values:
 * <ul>
 *   <li>temperature bands -0.45 / -0.15 / 0.2 / 0.55 at 0 / 8 / 18 / 24 degrees C (snowy / cold / temperate / warm /
 *       hot);</li>
 *   <li>humidity bands -0.35 / -0.1 / 0.1 / 0.3 at moisture index (precipitation over potential evaporation) 0.2 /
 *       0.5 / 0.8 / 1.3 (the classifier's tree-cover thresholds);</li>
 *   <li>continentalness: deep ocean below -0.455 (deeper than 400 m), ocean below -0.19 (below sea level), coast up
 *       to -0.11 (the first 4 m above sea level, where vanilla puts beaches), then inland;</li>
 *   <li>erosion: flat, wet lowlands near +0.6 (swamps possible), falling with elevation to -1 on the highest
 *       mountains (peaks).</li>
 * </ul>
 */
public final class VanillaClimate {
    public static final int TEMPERATURE = 0, HUMIDITY = 1, CONTINENTALNESS = 2, EROSION = 3, COUNT = 4;

    private static final float[] TEMP_C = {-15f, 0f, 8f, 18f, 24f, 32f};
    private static final float[] TEMP_P = {-1f, -0.45f, -0.15f, 0.2f, 0.55f, 1f};
    private static final float[] MOIST = {0f, 0.2f, 0.5f, 0.8f, 1.3f, 2.5f};
    private static final float[] MOIST_P = {-1f, -0.35f, -0.1f, 0.1f, 0.3f, 1f};
    private static final float[] ELEV_C = {-3000f, -400f, -1f, 0f, 4f, 120f, 700f, 2000f};
    private static final float[] ELEV_CP = {-1f, -0.455f, -0.2f, -0.19f, -0.11f, 0.03f, 0.3f, 1f};
    private static final float[] ELEV_E = {0f, 40f, 300f, 1000f, 2500f, 4000f};
    private static final float[] ELEV_EP = {0.6f, 0.45f, 0.05f, -0.375f, -0.78f, -1f};

    private VanillaClimate() {
    }

    /**
     * Fills {@code out[0..3]} from mean temperature (C), temperature seasonality (std x 100), precipitation (mm/year)
     * and elevation (m above sea level, negative below).
     */
    public static void compute(float tempC, float tSeason, float precipMm, float elevM, float[] out) {
        float tStd = tSeason / 100f;
        float tEff = Math.max(0f, tempC + 0.5f * tStd);
        float pet = Math.max(250f, 250f + 25f * tEff + 0.7f * tEff * tEff);
        float moisture = Math.max(0f, precipMm) / pet;
        out[TEMPERATURE] = piecewise(tempC, TEMP_C, TEMP_P);
        out[HUMIDITY] = piecewise(moisture, MOIST, MOIST_P);
        out[CONTINENTALNESS] = piecewise(elevM, ELEV_C, ELEV_CP);
        out[EROSION] = piecewise(Math.max(0f, elevM), ELEV_E, ELEV_EP);
    }

    static float piecewise(float x, float[] xs, float[] ys) {
        if (x <= xs[0]) return ys[0];
        for (int i = 1; i < xs.length; i++) {
            if (x <= xs[i]) {
                float t = (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
                return ys[i - 1] + t * (ys[i] - ys[i - 1]);
            }
        }
        return ys[ys.length - 1];
    }

    /** Parameters are stored per block as shorts (vanilla itself quantizes them to 1/10000). */
    public static short pack(float v) {
        return (short) Math.round(Math.max(-3.2f, Math.min(3.2f, v)) * 10000f);
    }

    public static float unpack(short v) {
        return v / 10000f;
    }
}
