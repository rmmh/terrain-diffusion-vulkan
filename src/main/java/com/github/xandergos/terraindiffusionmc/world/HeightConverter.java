package com.github.xandergos.terraindiffusionmc.world;

import com.github.xandergos.terraindiffusionmc.pipeline.WorldPipelineModelConfig;

public class HeightConverter {
    public static final int SEA_LEVEL = 63;
    private static final short MAX_PIPELINE_METERS = 10_000;

    public static int convertToMinecraftHeight(short meters) {
        return convertToMinecraftHeight(meters, WorldScaleManager.getVerticalScale());
    }

    /** @param verticalScale blocks per native pixel vertically (the scale times the vertical exaggeration) */
    public static int convertToMinecraftHeight(short meters, float verticalScale) {
        int baseY;
        float resolution = WorldPipelineModelConfig.nativeResolution() / verticalScale;

        if (meters >= 0) {
            // Land starts one block above the water surface (sea level 63: water fills up to y 62), like vanilla
            // shores, rather than flush with it.
            baseY = 1 + (int) (meters / resolution);
        } else {
            baseY = (int) (-Math.sqrt(Math.abs(meters) + 10) + Math.sqrt(10.0)) - 1;
        }

        return baseY + SEA_LEVEL;
    }

    /**
     * Returns the highest generated block Y expected from pipeline output for a given scale.
     */
    public static int getMaxGeneratedYForScale(int configuredScale) {
        return convertToMinecraftHeight(MAX_PIPELINE_METERS, (float) WorldScaleManager.clampScale(configuredScale));
    }
}
