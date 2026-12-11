package com.github.xandergos.terraindiffusionmc.world;

/**
 * Runtime access for world-scoped terrain scale.
 */
public final class WorldScaleManager {
    public static final int DEFAULT_SCALE = 2;
    private static final int MIN_SCALE = 1;
    public static final int MAX_SCALE = 6;

    private static volatile int currentScale = DEFAULT_SCALE;
    private static volatile float currentVerticalScale = DEFAULT_SCALE;

    private WorldScaleManager() {
    }

    /**
     * Returns the currently active world scale.
     */
    public static int getCurrentScale() {
        return currentScale;
    }

    /**
     * Sets the active world scale (the Minecraft side persists it per world; see the adapter's WorldScaleData).
     */
    public static void setCurrentScale(int configuredScale) {
        setCurrentScale(configuredScale, 1f);
    }

    /** Sets the active world scale and the vertical exaggeration on top of it. */
    public static void setCurrentScale(int configuredScale, float verticalExaggeration) {
        currentScale = clampScale(configuredScale);
        currentVerticalScale = currentScale * verticalExaggeration;
    }

    /** Blocks per native pixel vertically: the scale times the world's vertical exaggeration. */
    public static float getVerticalScale() {
        return currentVerticalScale;
    }

    /**
     * Clamps world scale to supported runtime bounds.
     */
    public static int clampScale(int configuredScale) {
        return Math.max(MIN_SCALE, Math.min(MAX_SCALE, configuredScale));
    }
}
