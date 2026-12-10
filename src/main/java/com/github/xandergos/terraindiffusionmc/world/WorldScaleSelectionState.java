package com.github.xandergos.terraindiffusionmc.world;

/** Scale-only view of {@link WorldSettings}' creation-screen hand-off, for older screens that only pick a scale. */
public final class WorldScaleSelectionState {
    private WorldScaleSelectionState() {
    }

    public static void setPendingScale(int selectedScale) {
        WorldSettings.setPending(WorldSettings.pendingOrDefaults().withScale(selectedScale));
    }

    /** Returns and clears the pending scale, if any. */
    public static Integer consumePendingScale() {
        return WorldSettings.consumeForNewWorld().scale();
    }

    public static int getPendingScaleOrDefault() {
        return WorldSettings.pendingOrDefaults().scale();
    }
}
