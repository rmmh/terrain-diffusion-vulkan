package com.github.xandergos.terraindiffusionmc.world;

import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider;
import com.github.xandergos.terraindiffusionmc.pipeline.LocalTerrainProvider.HeightmapData;

/**
 * Per-column terrain lookups for the Minecraft adapters: surface height and biome id at a block position.
 *
 * <p>Version adapters (density functions, biome sources) call only this, so the tile logic lives in one place.
 * Each thread remembers the last tile it read, since world generation reads many columns of one tile in a row.
 */
public final class TerrainQuery {
    private static final ThreadLocal<Tile> LAST = ThreadLocal.withInitial(Tile::new);

    private TerrainQuery() {
    }

    /** Surface block Y at (x, z); {@code Integer.MIN_VALUE} if the terrain is unavailable. */
    public static int surfaceY(int x, int z) {
        if (APPROXIMATE.get()[0] > 0) return CoarseClimate.surfaceY(x, z);
        Tile tile = tileFor(x, z);
        HeightmapData data = tile.data;
        if (data == null || data.heightmap == null) return Integer.MIN_VALUE;
        return HeightConverter.convertToMinecraftHeight(data.heightmap[tile.localZ(z)][tile.localX(x)]);
    }

    /** What a {@code terrain-diffusion-mc:terrain_diffusion} density function returns ({@code "output"} field). */
    public enum Output {
        /** (surfaceY - y - 0.5) * scale: the terrain shape, positive underground (solid below surfaceY). */
        DENSITY,
        /** Surface Y. */
        HEIGHT,
        /**
         * Surface Y for vanilla's aquifer, which floods a column to sea level only when this plus 8 is below sea
         * level: under the sea (surface below sea level) it is at most sea level - 9, so every such column fills.
         */
        AQUIFER_SURFACE,
        /** Vanilla biome parameters (see VanillaClimate), from the model's climate and elevation. */
        TEMPERATURE, HUMIDITY, CONTINENTALNESS, EROSION;

        public static Output parse(String name) {
            return switch (name) {
                case "density" -> DENSITY;
                case "height" -> HEIGHT;
                case "aquifer_surface" -> AQUIFER_SURFACE;
                case "temperature" -> TEMPERATURE;
                case "humidity", "vegetation" -> HUMIDITY;
                case "continents", "continentalness" -> CONTINENTALNESS;
                case "erosion" -> EROSION;
                default -> throw new IllegalArgumentException("unknown terrain_diffusion output: " + name);
            };
        }

        public String serializedName() {
            return name().toLowerCase(java.util.Locale.ROOT);
        }

        /** Whether the value varies with y (otherwise it is a function of the column only). */
        public boolean dependsOnY() {
            return this == DENSITY;
        }
    }

    private static final float MIN_Y = -64f, MAX_Y = 2032f;
    private static final ThreadLocal<int[]> APPROXIMATE = ThreadLocal.withInitial(() -> new int[1]);

    /**
     * Within a biome search (stronghold rings, /locate, explorer maps) climate comes from the coarse model, so the
     * search does not run the full terrain model across the world. Calls nest; always pair with {@link #endSearch}.
     */
    public static void beginSearch() {
        APPROXIMATE.get()[0]++;
    }

    public static void endSearch() {
        int[] depth = APPROXIMATE.get();
        if (depth[0] > 0) depth[0]--;
    }

    /** The value of a terrain_diffusion density function at block (x, y, z). */
    public static float sample(Output output, float scale, int x, int y, int z) {
        switch (output) {
            case DENSITY: {
                // Zero half a block above the top solid block (y = surface - 1), never at a block: generation adds
                // corrections to this (see mc/datagen.py exact_surface), and float rounding at an exact zero made
                // y = surface solid in ~12% of columns.
                int surface = surfaceY(x, z);
                return ((surface == Integer.MIN_VALUE ? MIN_Y : surface) - y - 0.5f) * scale;
            }
            case HEIGHT: {
                int surface = surfaceY(x, z);
                return surface == Integer.MIN_VALUE ? MIN_Y : surface;
            }
            case AQUIFER_SURFACE: {
                int surface = surfaceY(x, z);
                if (surface == Integer.MIN_VALUE) return MIN_Y;
                int sea = HeightConverter.SEA_LEVEL;
                return surface < sea ? Math.min(surface, sea - 9) : surface;
            }
            default:
                return parameter(output.ordinal() - Output.TEMPERATURE.ordinal(), x, z) * scale;
        }
    }

    /** Lower/upper bounds of {@link #sample} for an output and scale (vanilla's interval analysis needs them). */
    public static float min(Output output, float scale) {
        return switch (output) {
            case DENSITY -> -(MAX_Y - MIN_Y) * Math.abs(scale);
            case HEIGHT, AQUIFER_SURFACE -> MIN_Y;
            default -> -Math.abs(scale);
        };
    }

    public static float max(Output output, float scale) {
        return switch (output) {
            case DENSITY -> (MAX_Y - MIN_Y) * Math.abs(scale);
            case HEIGHT, AQUIFER_SURFACE -> MAX_Y;
            default -> Math.abs(scale);
        };
    }

    /** Vanilla climate parameter {@code param} (VanillaClimate index) at (x, z). */
    public static float parameter(int param, int x, int z) {
        if (APPROXIMATE.get()[0] > 0) return CoarseClimate.parameter(param, x, z);
        Tile tile = tileFor(x, z);
        HeightmapData data = tile.data;
        if (data == null || data.climate == null) return CoarseClimate.parameter(param, x, z);
        int n = data.width * data.height;
        return VanillaClimate.unpack(data.climate[param * n + tile.localZ(z) * data.width + tile.localX(x)]);
    }

    /** Classifier biome id at (x, z) (see BiomeClassifier); -1 if unavailable. */
    public static short biomeId(int x, int z) {
        Tile tile = tileFor(x, z);
        HeightmapData data = tile.data;
        if (data == null || data.biomeIds == null) return -1;
        return data.biomeIds[tile.localZ(z)][tile.localX(x)];
    }

    private static Tile tileFor(int x, int z) {
        com.github.xandergos.terraindiffusionmc.Lifecycle.awaitWorld();
        Tile tile = LAST.get();
        LocalTerrainProvider provider = LocalTerrainProvider.getInstance();
        int tileSize = TerrainDiffusionConfig.tileSize();
        int shift = Integer.numberOfTrailingZeros(tileSize);
        int startX = (x >> shift) << shift;
        int startZ = (z >> shift) << shift;
        // The provider's cache is cleared when the seed changes, so revalidate against its identity and epoch.
        long epoch = LocalTerrainProvider.cacheEpoch();
        if (tile.data == null || tile.startX != startX || tile.startZ != startZ || tile.size != tileSize
                || tile.epoch != epoch) {
            tile.data = provider.fetchHeightmap(startZ, startX, startZ + tileSize, startX + tileSize);
            tile.startX = startX;
            tile.startZ = startZ;
            tile.size = tileSize;
            tile.epoch = epoch;
        }
        return tile;
    }

    private static final class Tile {
        HeightmapData data;
        int startX, startZ, size;
        long epoch = -1;

        int localX(int x) {
            return Math.max(0, Math.min(data.width - 1, x - startX));
        }

        int localZ(int z) {
            return Math.max(0, Math.min(data.height - 1, z - startZ));
        }
    }
}
