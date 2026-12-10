package com.github.xandergos.terraindiffusionmc;

import java.nio.file.Path;

/**
 * Directories the loader-independent core reads and writes. Each entry point (a mod loader adapter or the
 * standalone explorer) sets them before touching config or model assets; the defaults suit a standalone run.
 */
public final class Platform {
    private static volatile Path gameDir = Path.of("").toAbsolutePath();
    private static volatile Path configDir = gameDir.resolve("config");

    private Platform() {
    }

    public static void init(Path gameDirectory, Path configDirectory) {
        gameDir = gameDirectory.toAbsolutePath();
        configDir = configDirectory.toAbsolutePath();
    }

    /** The game (or server) directory; model assets live below it. */
    public static Path gameDir() {
        return gameDir;
    }

    public static Path configDir() {
        return configDir;
    }
}
