package com.github.xandergos.terraindiffusionmc.mc.minecraft;

import net.minecraft.core.Holder;
import net.minecraft.core.Registry;
import net.minecraft.core.RegistryAccess;
import net.minecraft.resources.ResourceKey;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.dimension.DimensionType;
import net.minecraft.world.level.dimension.LevelStem;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.WorldGenSettings;

/**
 * 1.18.2 has no data-driven world presets. A Terrain Diffusion world is vanilla's overworld (multi-noise biomes) with
 * our noise settings and dimension type, built here from the server's loaded registries (our data pack): for
 * server.properties {@code level-type=terrain-diffusion-mc:terrain_diffusion} (WorldTypeMixin), and for a world
 * created on the client with the "Terrain Diffusion" world type, whose choice reaches the integrated server through
 * {@link #markNewWorld} (the client's creation screen only knows the built-in registries).
 */
public final class WorldTypes {
  private static volatile ResourceKey<DimensionType> pendingNewWorld;

  private WorldTypes() {}

  /** The dimension type (world height) for a scale. */
  public static ResourceKey<DimensionType> scaleType(int scale) {
    return ResourceKey.create(Registry.DIMENSION_TYPE_REGISTRY, TerrainDiffusion.id("terrain_diffusion_scale_" + scale));
  }

  public static ResourceKey<DimensionType> defaultType() {
    return ResourceKey.create(Registry.DIMENSION_TYPE_REGISTRY, TerrainDiffusion.id("terrain_diffusion"));
  }

  /** The client is creating a Terrain Diffusion world (null: some other world type). */
  public static void markNewWorld(ResourceKey<DimensionType> type) {
    pendingNewWorld = type;
  }

  /** Consumed by the integrated server as it creates its levels. */
  public static ResourceKey<DimensionType> takeNewWorld() {
    ResourceKey<DimensionType> type = pendingNewWorld;
    pendingNewWorld = null;
    return type;
  }

  public static WorldGenSettings create(RegistryAccess registries, long seed, boolean structures, boolean bonusChest,
      ResourceKey<DimensionType> type) {
    Registry<DimensionType> types = registries.registryOrThrow(Registry.DIMENSION_TYPE_REGISTRY);
    Registry<Biome> biomes = registries.registryOrThrow(Registry.BIOME_REGISTRY);
    Holder<DimensionType> dimension = types.getHolder(type).isPresent()
        ? types.getHolderOrThrow(type) : types.getHolderOrThrow(defaultType());
    NoiseBasedChunkGenerator generator = new NoiseBasedChunkGenerator(
        registries.registryOrThrow(Registry.STRUCTURE_SET_REGISTRY), registries.registryOrThrow(Registry.NOISE_REGISTRY),
        MultiNoiseBiomeSource.Preset.OVERWORLD.biomeSource(biomes), seed,
        registries.registryOrThrow(Registry.NOISE_GENERATOR_SETTINGS_REGISTRY).getHolderOrThrow(TerrainDiffusion.SETTINGS));
    Registry<LevelStem> stems = WorldGenSettings.withOverworld(
        DimensionType.defaultDimensions(registries, seed), dimension, generator);
    return new WorldGenSettings(seed, structures, bonusChest, stems);
  }
}
