package com.github.xandergos.terraindiffusionmc.mc.mixin;

import com.github.xandergos.terraindiffusionmc.mc.minecraft.TerrainDiffusion;
import net.minecraft.core.Holder;
import net.minecraft.core.Registry;
import net.minecraft.core.RegistryAccess;
import net.minecraft.resources.ResourceKey;
import net.minecraft.server.dedicated.DedicatedServerProperties;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.MultiNoiseBiomeSource;
import net.minecraft.world.level.dimension.DimensionType;
import net.minecraft.world.level.dimension.LevelStem;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.WorldGenSettings;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * 1.18.2 has no data-driven world presets: server.properties level-type
 * {@code terrain-diffusion-mc:terrain_diffusion} builds vanilla's overworld (multi-noise biomes) with our noise
 * settings and dimension type here.
 */
@Mixin(WorldGenSettings.class)
public abstract class WorldTypeMixin {
  @Inject(method = "create", at = @At("HEAD"), cancellable = true)
  private static void terrainDiffusion$worldType(RegistryAccess registries,
      DedicatedServerProperties.WorldGenProperties properties, CallbackInfoReturnable<WorldGenSettings> cir) {
    String type = properties.levelType().replace("\\:", ":");
    if (!type.equals(TerrainDiffusion.id("terrain_diffusion").toString())) return;
    long seed = WorldGenSettings.parseSeed(properties.levelSeed()).orElse(new java.util.Random().nextLong());
    Registry<DimensionType> types = registries.registryOrThrow(Registry.DIMENSION_TYPE_REGISTRY);
    Registry<Biome> biomes = registries.registryOrThrow(Registry.BIOME_REGISTRY);
    Holder<DimensionType> dimension = types.getHolderOrThrow(
        ResourceKey.create(Registry.DIMENSION_TYPE_REGISTRY, TerrainDiffusion.id("terrain_diffusion")));
    NoiseBasedChunkGenerator generator = new NoiseBasedChunkGenerator(
        registries.registryOrThrow(Registry.STRUCTURE_SET_REGISTRY), registries.registryOrThrow(Registry.NOISE_REGISTRY),
        MultiNoiseBiomeSource.Preset.OVERWORLD.biomeSource(biomes), seed,
        registries.registryOrThrow(Registry.NOISE_GENERATOR_SETTINGS_REGISTRY).getHolderOrThrow(TerrainDiffusion.SETTINGS));
    Registry<LevelStem> stems = WorldGenSettings.withOverworld(
        DimensionType.defaultDimensions(registries, seed), dimension, generator);
    cir.setReturnValue(new WorldGenSettings(seed, properties.generateStructures(), false, stems));
  }
}
