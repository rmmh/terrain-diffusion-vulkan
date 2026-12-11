package com.github.xandergos.terraindiffusionmc.world;

/**
 * How deep generated snow lies, from the terrain model's temperature (from derekvawdrey/terrain-diffusion-plus,
 * after Alesrr/terra-diffusion). Vanilla's freeze-and-snow pass puts one layer wherever it snows; here the depth
 * follows the column's mean annual temperature: one layer down to -3 C, then 1 to 7 layers down to -7 C, then a snow
 * block with 1 to 7 layers on top down to -12 C. Counts above 8 mean a snow block plus {@code count - 8} layers.
 */
public final class SnowDepth {
    private static final float TIER1_START_C = -3.0f;
    private static final float TIER1_END_C = -7.0f;
    private static final float TIER2_END_C = -12.0f;
    private static final int LAYERS_PER_TIER = 7;
    public static final int SNOW_BLOCK_LAYERS = 8;
    public static final int MAX_LAYERS = SNOW_BLOCK_LAYERS + LAYERS_PER_TIER;

    private SnowDepth() {
    }

    /** Layer count for a mean annual temperature; 1 where it is not cold. */
    public static int layersFor(float temperatureC) {
        if (!(temperatureC <= TIER1_START_C)) return 1;
        if (temperatureC > TIER1_END_C) {
            float step = (TIER1_START_C - TIER1_END_C) / LAYERS_PER_TIER;
            return Math.max(1, Math.min(LAYERS_PER_TIER, 1 + (int) ((TIER1_START_C - temperatureC) / step)));
        }
        float step = (TIER1_END_C - TIER2_END_C) / LAYERS_PER_TIER;
        int stacked = 1 + (int) ((TIER1_END_C - temperatureC) / step);
        return Math.min(MAX_LAYERS, SNOW_BLOCK_LAYERS + Math.max(1, Math.min(LAYERS_PER_TIER, stacked)));
    }

    /** Layer count at block column (x, z). */
    public static int layers(int x, int z) {
        return layersFor(VanillaClimate.temperatureC(TerrainQuery.parameter(VanillaClimate.TEMPERATURE, x, z)));
    }
}
