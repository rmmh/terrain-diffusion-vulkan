package com.github.xandergos.terraindiffusionmc.mc.minecraft;

import net.minecraft.core.Registry;
import net.minecraft.core.RegistryAccess;
import net.minecraft.resources.ResourceKey;
import net.minecraft.world.level.dimension.DimensionType;
import net.minecraft.world.level.levelgen.WorldGenSettings;

/**
 * 1.17.1 has no world presets. A Terrain Diffusion world is vanilla's noise generator with our biome source and noise
 * column (TerrainDiffusionGenerator) and our dimension type (world height per scale), built from the server's loaded
 * registries (our data pack): for server.properties {@code level-type=terrain-diffusion-mc:terrain_diffusion}
 * (WorldTypeMixin), and for a world whose creator called {@link #markNewWorld} (NewWorldTypeMixin).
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

  /** A Terrain Diffusion world is being created (null: some other world type). */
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
    DimensionType dimension = types.getOptional(type).orElseGet(() -> types.getOrThrow(defaultType()));
    return new WorldGenSettings(seed, structures, bonusChest, WorldGenSettings.withOverworld(
        DimensionType.defaultDimensions(types, registries.registryOrThrow(Registry.BIOME_REGISTRY),
            registries.registryOrThrow(Registry.NOISE_GENERATOR_SETTINGS_REGISTRY), seed),
        () -> dimension, TerrainDiffusionGenerator.create(registries, seed, dimension)));
  }
}
