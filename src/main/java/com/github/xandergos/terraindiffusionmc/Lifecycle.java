package com.github.xandergos.terraindiffusionmc;

import com.github.xandergos.terraindiffusionmc.explorer.ExplorerServer;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider;
import com.github.xandergos.terraindiffusionmc.pipeline.PipelineModels;
import com.github.xandergos.terraindiffusionmc.world.WorldScaleManager;
import com.github.xandergos.terraindiffusionmc.world.WorldSettings;
import org.slf4j.Logger;

import java.util.Map;

/**
 * The mod's lifecycle, independent of loader and Minecraft version. Each version adapter forwards the game's
 * events here.
 */
public final class Lifecycle {
    public static final String MOD_ID = "terrain-diffusion-mc";
    private static final Logger LOG = Logs.get(Lifecycle.class);
    private static boolean started;
    /** The overworld (a Minecraft level) whose seed and settings are loaded, or null. */
    private static Object overworld;

    /**
     * Classifier biome ids (see BiomeClassifier) to biome registry names. Ids missing from a version's registry fall
     * back to plains.
     */
    public static final Map<Short, String> BIOMES = Map.ofEntries(
            Map.entry((short) 1, "minecraft:plains"),
            Map.entry((short) 3, "minecraft:snowy_plains"),
            Map.entry((short) 5, "minecraft:desert"),
            Map.entry((short) 6, "minecraft:swamp"),
            Map.entry((short) 8, "minecraft:forest"),
            Map.entry((short) 15, "minecraft:taiga"),
            Map.entry((short) 16, "minecraft:snowy_taiga"),
            Map.entry((short) 17, "minecraft:savanna"),
            Map.entry((short) 19, "minecraft:windswept_hills"),
            Map.entry((short) 23, "minecraft:jungle"),
            Map.entry((short) 26, "minecraft:badlands"),
            Map.entry((short) 29, "minecraft:meadow"),
            Map.entry((short) 31, "minecraft:grove"),
            Map.entry((short) 32, "minecraft:snowy_slopes"),
            Map.entry((short) 33, "minecraft:frozen_peaks"),
            Map.entry((short) 35, "minecraft:stony_peaks"),
            Map.entry((short) 41, "minecraft:warm_ocean"),
            Map.entry((short) 44, "minecraft:ocean"),
            Map.entry((short) 46, "minecraft:cold_ocean"),
            Map.entry((short) 48, "minecraft:frozen_ocean"),
            Map.entry((short) 108, MOD_ID + ":forest_sparse"),
            Map.entry((short) 115, MOD_ID + ":taiga_sparse"),
            Map.entry((short) 116, MOD_ID + ":snowy_taiga_sparse"));
    public static final short DEFAULT_BIOME = 1;

    private Lifecycle() {
    }

    /** Game start: begin loading (and if needed downloading) the models in the background. */
    public static synchronized void start() {
        if (started) return;
        started = true;
        LOG.info("Initializing terrain diffusion (game directory {})", Platform.gameDir());
        PipelineModels.load();
    }

    /**
     * Released once the world's seed and scale are known. The game starts biome lookups (stronghold placement) on
     * worker threads while the overworld is still loading; they must not compute terrain for the wrong seed.
     */
    private static volatile java.util.concurrent.CountDownLatch worldReady = new java.util.concurrent.CountDownLatch(1);

    /** A server is starting: forget terrain from any previous world. */
    public static void serverStarting() {
        overworld = null;
        if (worldReady.getCount() == 0) worldReady = new java.util.concurrent.CountDownLatch(1);
        LocalTerrainProvider.clearCache();
    }

    /** The overworld is loaded, with its seed and saved generation settings. */
    public static void overworldLoaded(long seed, WorldSettings settings) {
        WorldScaleManager.setCurrentScale(settings.scale(), settings.verticalExaggeration());
        LocalTerrainProvider.init(seed, settings);
        LOG.info("Terrain Diffusion world settings: {}", settings.describe());
        worldReady.countDown();
    }

    /** Whether {@link #overworldLoaded(Object, long, WorldSettings)} already ran for this overworld (level object). */
    public static boolean isLoaded(Object level) {
        return overworld == level;
    }

    /** The overworld {@code level} (a Minecraft level) is loaded; later calls for the same level are skipped. */
    public static void overworldLoaded(Object level, long seed, WorldSettings settings) {
        overworld = level;
        overworldLoaded(seed, settings);
    }

    /** Older adapters: only a scale was saved. */
    public static void overworldLoaded(long seed, int scale) {
        overworldLoaded(seed, WorldSettings.DEFAULT.withScale(scale));
    }

    /** Waits (bounded) until the world's seed and scale are set; terrain queries call this first. */
    public static void awaitWorld() {
        java.util.concurrent.CountDownLatch latch = worldReady;
        if (latch.getCount() == 0) return;
        try {
            if (!latch.await(60, java.util.concurrent.TimeUnit.SECONDS)) {
                LOG.warn("Terrain queried before the world finished loading; continuing with the current seed");
                latch.countDown();
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    public static void serverStopping() {
        ExplorerServer.stop();
    }

    /** Starts the explorer (if needed) and returns the URL to show the player. */
    public static String startExplorer() throws java.io.IOException {
        int port = ExplorerServer.startIfNotRunning();
        return "http://localhost:" + port;
    }

    /** Text before the explorer link in the td-explore command's reply. */
    public static final String EXPLORER_REPLY = "Terrain Explorer: ";

    /** Logs a failed td-explore command and returns the message for the player. */
    public static String explorerFailed(Exception e) {
        LOG.error("Failed to start terrain explorer", e);
        return "Failed to start terrain explorer: " + e.getMessage();
    }
}
