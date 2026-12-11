package com.github.xandergos.terraindiffusionmc.config;

import com.github.xandergos.terraindiffusionmc.Platform;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Properties;

public final class TerrainDiffusionConfig {
    /** User config file in the config directory (separate from the original mod's terrain-diffusion-mc.properties). */
    private static final String FILE_NAME = "terrain-diffusion-vulkan.properties";
    /** Bundled defaults, copied to FILE_NAME on first launch. */
    private static final String RESOURCE_PATH = "/terrain-diffusion-mc.properties";
    private static final Properties PROPERTIES = new Properties();
    private static final boolean DEFAULT_VALIDATE_MODEL = true;
    private static final int DEFAULT_EXPLORER_PORT = 19802;
    private static final int DEFAULT_TILE_SIZE = 256;

    static {
        loadDefaults();
        Path configPath = resolveConfigPath();
        if (configPath != null) {
            loadOverrides(configPath);
        }
    }

    private TerrainDiffusionConfig() {
    }

    /**
     * Inference device: "auto" (Metal on macOS, else Vulkan, falling back to CPU), "metal" / "vulkan" (fail if
     * unusable)
     * or "cpu". Any other value is treated as "auto".
     */
    public static String inferenceDevice() {
        String device = readString("inference.device", "auto");
        return switch (device) {
            case "metal", "vulkan", "cpu" -> device;
            default -> "auto";
        };
    }

    /** Optional substring of the Vulkan device name to prefer (e.g. "nvidia", "radeon"); empty = best GPU. */
    public static String vulkanDevice() {
        String v = PROPERTIES.getProperty("inference.vulkan_device");
        return v == null || v.isBlank() ? null : v.trim();
    }

    /** Vulkan convolution kernel: "auto" (fastest supported), "nv2", "khr" or "f32". */
    public static String vulkanConvPath() {
        return readString("inference.vulkan_conv", "auto");
    }

    /** Worker threads for CPU inference (default: half the logical cores, leaving the rest to Minecraft). */
    public static int cpuThreads() {
        int def = Math.max(1, Runtime.getRuntime().availableProcessors() / 2);
        int n = readInt("inference.cpu_threads", 0);
        return n > 0 ? n : def;
    }

    /**
     * Optional: CPU inference GEMMs through a system BLAS. "off" (default: the built-in Java kernel), "auto"
     * (Accelerate on macOS, an installed OpenBLAS / MKL / BLIS elsewhere, else the Java kernel), "on" (same as auto,
     * but an error if none is found), or the path of a CBLAS library to load.
     */
    public static String cpuBlas() {
        return readString("inference.cpu_blas", "auto");
    }

    /** Store most model weights as int8 (expanded just before each conv): about 210 MB less GPU memory. */
    public static boolean int8Weights() {
        return readBoolean("inference.int8_weights", true);
    }

    /** TCP port for the local terrain explorer HTTP server. */
    public static int explorerPort() {
        return readInt("explorer.port", DEFAULT_EXPLORER_PORT);
    }

    /**
     * Address the explorer HTTP server listens on: 127.0.0.1 (this machine only, the default), :: or 0.0.0.0
     * (every interface, so other machines can open it), or a specific local address.
     */
    public static String explorerBindAddress() {
        String value = PROPERTIES.getProperty("explorer.bind_address");
        return value == null || value.isBlank() ? "127.0.0.1" : value.trim();
    }

    /** Whether to validate SHA-256 for pre-existing local model files before use. */
    public static boolean validateModel() {
        return readBoolean("validate_model", DEFAULT_VALIDATE_MODEL);
    }

    /** Initial coarse-pixel radius for spawn land search (NxN region centered at origin). */
    public static int spawnSearchInitialSize() {
        return readInt("spawn_search.initial_size", 16);
    }

    /** Maximum coarse-pixel region size for spawn land search before giving up. */
    public static int spawnSearchMaxSize() {
        return readInt("spawn_search.max_size", 128);
    }

    /** Generation settings for new worlds created without the creation screen (dedicated servers): world.* keys. */
    public static com.github.xandergos.terraindiffusionmc.world.WorldSettings newWorldSettings() {
        return com.github.xandergos.terraindiffusionmc.world.WorldSettings.fromProperties(PROPERTIES);
    }

    /** Region side length in blocks. Must be a positive power of 2 (128, 256, 512, ...). */
    public static int tileSize() {
        int configuredTileSize = readInt("tile_size", DEFAULT_TILE_SIZE);
        if (configuredTileSize <= 0 || !isPowerOfTwo(configuredTileSize)) {
            System.err.println("Invalid tile_size: " + configuredTileSize + ", using default " + DEFAULT_TILE_SIZE);
            return DEFAULT_TILE_SIZE;
        }
        return configuredTileSize;
    }

    private static void loadDefaults() {
        boolean loadedFromResource = false;
        try (InputStream in = TerrainDiffusionConfig.class.getResourceAsStream(RESOURCE_PATH)) {
            if (in != null) {
                PROPERTIES.load(in);
                loadedFromResource = true;
            }
        } catch (IOException e) {
            System.err.println("Failed to load default config from resource: " + e.getMessage());
        }

        if (!loadedFromResource) {
            PROPERTIES.setProperty("inference.device", "auto");
            PROPERTIES.setProperty("validate_model", String.valueOf(DEFAULT_VALIDATE_MODEL));
            PROPERTIES.setProperty("tile_size", String.valueOf(DEFAULT_TILE_SIZE));
        }
    }

    private static String readString(String key, String defaultValue) {
        String value = PROPERTIES.getProperty(key);
        return value != null ? value.trim().toLowerCase() : defaultValue;
    }

    private static Path resolveConfigPath() {
        try {
            return Platform.configDir().resolve(FILE_NAME);
        } catch (RuntimeException e) {
            System.err.println("Fabric Loader config directory unavailable: " + e.getMessage());
            return null;
        }
    }

    private static void loadOverrides(Path configPath) {
        try {
            Files.createDirectories(configPath.getParent());
            if (Files.exists(configPath)) {
                try (InputStream in = Files.newInputStream(configPath)) {
                    Properties overrides = new Properties();
                    overrides.load(in);
                    PROPERTIES.putAll(overrides);
                }
            } else {
                writeConfig(configPath);
            }
        } catch (IOException e) {
            System.err.println("Failed to read config file: " + e.getMessage());
        }
    }

    private static void writeConfig(Path configPath) {
        try (InputStream defaultConfigInputStream = TerrainDiffusionConfig.class.getResourceAsStream(RESOURCE_PATH)) {
            if (defaultConfigInputStream != null) {
                Files.copy(defaultConfigInputStream, configPath);
                return;
            }
            System.err.println("Default config resource not found: " + RESOURCE_PATH);
        } catch (IOException e) {
            System.err.println("Failed to copy default config resource: " + e.getMessage());
        }
    }

    private static boolean readBoolean(String key, boolean defaultValue) {
        String value = PROPERTIES.getProperty(key);
        return value != null ? Boolean.parseBoolean(value.trim()) : defaultValue;
    }

    private static int readInt(String key, int defaultValue) {
        String value = PROPERTIES.getProperty(key);
        if (value == null) return defaultValue;
        try {
            return Integer.parseInt(value);
        } catch (NumberFormatException e) {
            System.err.println("Invalid int for " + key + ": " + value + ", using default " + defaultValue);
            return defaultValue;
        }
    }

    private static boolean isPowerOfTwo(int value) {
        return (value & (value - 1)) == 0;
    }
}
