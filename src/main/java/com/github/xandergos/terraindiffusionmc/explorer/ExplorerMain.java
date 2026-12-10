package com.github.xandergos.terraindiffusionmc.explorer;

import com.github.xandergos.terraindiffusionmc.Platform;
import com.github.xandergos.terraindiffusionmc.pipeline.InferenceBackend;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider;
import com.github.xandergos.terraindiffusionmc.pipeline.ModelAssetManager;
import com.github.xandergos.terraindiffusionmc.pipeline.PipelineModels;
import com.github.xandergos.terraindiffusionmc.world.WorldScaleManager;

import java.nio.file.Path;
import java.util.concurrent.CountDownLatch;

/**
 * Runs the terrain explorer without Minecraft: {@code ./gradlew explorer}.
 *
 * <p>Options: {@code --seed N} (default random), {@code --scale 1..6} (default 2), {@code --bind ADDRESS}
 * (default {@code ::}, every interface), {@code --port N} (default from config), {@code --dir PATH} (game directory
 * holding {@code terrain-diffusion-vulkan-models/} and {@code config/}; default the current directory). Missing
 * models are downloaded on first run.
 */
public final class ExplorerMain {
    private ExplorerMain() {
    }

    public static void main(String[] args) throws Exception {
        Long seed = null;
        int scale = WorldScaleManager.DEFAULT_SCALE;
        String bind = "::";
        Integer port = null;
        Path dir = Path.of("");
        for (int i = 0; i < args.length; i++) {
            String value = i + 1 < args.length ? args[i + 1] : null;
            switch (args[i]) {
                case "--seed" -> { seed = Long.parseUnsignedLong(value); i++; }
                case "--scale" -> { scale = Integer.parseInt(value); i++; }
                case "--bind" -> { bind = value; i++; }
                case "--port" -> { port = Integer.parseInt(value); i++; }
                case "--dir" -> { dir = Path.of(value); i++; }
                default -> throw new IllegalArgumentException("Unknown option " + args[i]
                        + " (expected --seed, --scale, --bind, --port, --dir)");
            }
        }
        Platform.init(dir, dir.resolve("config"));
        // Static config is read on first use, so this must come after Platform.init.
        int listenPort = port != null ? port
                : com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig.explorerPort();

        ModelAssetManager.ensureAssetsReady();
        PipelineModels.load();
        WorldScaleManager.setCurrentScale(scale);
        LocalTerrainProvider.init(seed != null ? seed : new java.security.SecureRandom().nextLong());

        ExplorerServer.startIfNotRunning(bind, listenPort);
        System.out.println("Terrain explorer: " + InferenceBackend.describe() + ", seed "
                + Long.toUnsignedString(LocalTerrainProvider.getSeed()) + ", scale " + WorldScaleManager.getCurrentScale());
        System.out.println("Open http://localhost:" + listenPort + "/ (listening on " + bind + "; Ctrl+C to stop)");
        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            ExplorerServer.stop();
            PipelineModels.getInstance().close();
        }));
        new CountDownLatch(1).await();
    }
}
