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
 *       to -0.11 (land whose top block is the first above the water, where vanilla puts beaches), then
 *       inland; remote islands rising from deep ocean get vanilla's mushroom-fields band;</li>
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
    private static final float[] ELEV_C = {-3000f, -400f, -1f, 0f, 15f, 120f, 700f, 2000f};
    private static final int BEACH_KNOT = 4;
    private static final float BEACH_EROSION = 0.2f;
    // Land at sea level starts mid-way into vanilla's coast band [-0.19, -0.11], not on its ocean edge, so the
    // nearest biome to a shoreline is coastal rather than ocean.
    private static final float[] ELEV_CP = {-1f, -0.455f, -0.2f, -0.15f, -0.115f, 0.03f, 0.3f, 1f};
    private static final float[] ELEV_E = {0f, 40f, 300f, 1000f, 2500f, 4000f};
    private static final float[] ELEV_EP = {0.6f, 0.45f, 0.05f, -0.375f, -0.78f, -1f};

    private VanillaClimate() {
    }

    /**
     * Fills {@code out[0..3]} from mean temperature (C), temperature seasonality (std x 100), precipitation (mm/year)
     * and elevation (m above sea level, negative below).
     */
    /**
     * Regional elevation (all surrounding coarse pixels) below which land is a remote ocean island: vanilla's mushroom
     * fields. The model puts no land in water deeper than about 2000 m, and occasional small islands above that.
     */
    static final float REMOTE_OCEAN_M = -800f;
    /** Island shelf depth still counted as the island (vanilla's mushroom biome reaches into the shallows). */
    static final float ISLAND_SHELF_M = -40f;
    /** Inside vanilla's mushroom_fields continentalness span [-1.2, -1.05]. */
    static final float MUSHROOM_CONTINENTALNESS = -1.12f;

    private static volatile float[] coastKnots = ELEV_C;

    /**
     * Elevation knots with the coast band (where vanilla puts beaches) ending one block above the waterline at the
     * current scale: land whose top block is the first above the water.
     */
    private static float[] coastKnots() {
        float metresPerBlock = com.github.xandergos.terraindiffusionmc.pipeline.WorldPipelineModelConfig.nativeResolution()
                / WorldScaleManager.getVerticalScale();
        float[] k = coastKnots;
        if (k[BEACH_KNOT] != metresPerBlock) {
            k = ELEV_C.clone();
            k[BEACH_KNOT] = Math.min(metresPerBlock, ELEV_C[BEACH_KNOT + 1] - 1f);
            coastKnots = k;
        }
        return k;
    }

    public static void compute(float tempC, float tSeason, float precipMm, float elevM, float[] out) {
        compute(tempC, tSeason, precipMm, elevM, 0f, out);
    }

    /** As above, with the regional (coarse-model) elevation: land rising from the deep ocean becomes mushroom island. */
    public static void compute(float tempC, float tSeason, float precipMm, float elevM, float regionalM, float[] out) {
        float tStd = tSeason / 100f;
        float tEff = Math.max(0f, tempC + 0.5f * tStd);
        float pet = Math.max(250f, 250f + 25f * tEff + 0.7f * tEff * tEff);
        float moisture = Math.max(0f, precipMm) / pet;
        out[TEMPERATURE] = piecewise(tempC, TEMP_C, TEMP_P);
        out[HUMIDITY] = piecewise(moisture, MOIST, MOIST_P);
        out[CONTINENTALNESS] = regionalM < REMOTE_OCEAN_M && elevM > ISLAND_SHELF_M
                ? MUSHROOM_CONTINENTALNESS : piecewise(elevM, coastKnots(), ELEV_CP);
        // The first block above the water is beach country: vanilla only puts beaches at moderate erosion
        // (-0.2225 to 0.45); the wetland value just inland would make the nearest biome an ocean or swamp.
        float[] coast = coastKnots();
        out[EROSION] = elevM >= 0f && elevM < coast[BEACH_KNOT]
                ? BEACH_EROSION : piecewise(Math.max(0f, elevM), ELEV_E, ELEV_EP);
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
    /** Inverse of the temperature mapping: degrees C for a vanilla temperature parameter (clamped to -15..32 C). */
    public static float temperatureC(float param) {
        if (param <= TEMP_P[0]) return TEMP_C[0];
        for (int i = 1; i < TEMP_P.length; i++) {
            if (param <= TEMP_P[i]) {
                float t = (param - TEMP_P[i - 1]) / (TEMP_P[i] - TEMP_P[i - 1]);
                return TEMP_C[i - 1] + t * (TEMP_C[i] - TEMP_C[i - 1]);
            }
        }
        return TEMP_C[TEMP_C.length - 1];
    }

    public static short pack(float v) {
        return (short) Math.round(Math.max(-3.2f, Math.min(3.2f, v)) * 10000f);
    }

    public static float unpack(short v) {
        return v / 10000f;
    }
}
