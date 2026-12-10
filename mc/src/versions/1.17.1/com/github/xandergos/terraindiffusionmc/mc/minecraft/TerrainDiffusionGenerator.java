package com.github.xandergos.terraindiffusionmc.mc.minecraft;

import com.github.xandergos.terraindiffusionmc.world.TerrainQuery;
import com.github.xandergos.terraindiffusionmc.world.TerrainQuery.Output;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.mojang.serialization.JsonOps;
import net.minecraft.core.Registry;
import net.minecraft.core.RegistryAccess;
import net.minecraft.world.level.chunk.ChunkGenerator;
import net.minecraft.world.level.dimension.DimensionType;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseSettings;

/**
 * 1.17.1 has no density functions or noise router, and NoiseBasedChunkGenerator is final. A Terrain Diffusion world
 * is vanilla's NoiseBasedChunkGenerator with {@link TerrainDiffusionBiomeSource}, which marks it: NoiseColumnMixin
 * then takes every cell-corner density from {@link #fillColumn} instead of vanilla's noise. Everything downstream is
 * vanilla 1.17: per-biome surface builders, carvers, features and ores, structures (and their terrain adaptation),
 * bedrock and sea level. The noise settings are vanilla's overworld settings with the dimension's min_y and height.
 */
public final class TerrainDiffusionGenerator {
  /**
   * Vanilla 1.17 divides cell densities by 200 and clamps them to [-1, 1]; 25 per block saturates 8 blocks from the
   * surface, as overworld/sloped_cheese's 1/8 per block does in the 1.18+ adapters.
   */
  private static final double DENSITY_PER_BLOCK = 25.0;

  private TerrainDiffusionGenerator() {}

  public static boolean isOurs(ChunkGenerator generator) {
    return generator instanceof NoiseBasedChunkGenerator
        && generator.getBiomeSource() instanceof TerrainDiffusionBiomeSource;
  }

  public static NoiseBasedChunkGenerator create(RegistryAccess registries, long seed, DimensionType dimension) {
    NoiseGeneratorSettings vanilla = registries.registryOrThrow(Registry.NOISE_GENERATOR_SETTINGS_REGISTRY)
        .getOrThrow(NoiseGeneratorSettings.OVERWORLD);
    JsonElement json = NoiseGeneratorSettings.DIRECT_CODEC.encodeStart(JsonOps.INSTANCE, vanilla)
        .getOrThrow(false, error -> {});
    JsonObject noise = json.getAsJsonObject().getAsJsonObject("noise");
    noise.addProperty("min_y", dimension.minY());
    noise.addProperty("height", dimension.height());
    NoiseGeneratorSettings settings = NoiseGeneratorSettings.DIRECT_CODEC.parse(JsonOps.INSTANCE, json)
        .getOrThrow(false, error -> {});
    return new NoiseBasedChunkGenerator(
        new TerrainDiffusionBiomeSource(registries.registryOrThrow(Registry.BIOME_REGISTRY), seed), seed,
        () -> settings);
  }

  /** One cell column's corner densities, as NoiseSampler.fillNoiseColumn writes them (index 0 at minCellY). */
  public static void fillColumn(NoiseSettings settings, double[] column, int cellX, int cellZ, int minCellY,
      int cellCountY) {
    int cellWidth = settings.noiseSizeHorizontal() * 4, cellHeight = settings.noiseSizeVertical() * 4;
    double surface = TerrainQuery.sample(Output.HEIGHT, 1f, cellX * cellWidth, 0, cellZ * cellWidth);
    for (int i = 0; i <= cellCountY; i++) {
      column[i] = (surface - (minCellY + i) * cellHeight) * DENSITY_PER_BLOCK;
    }
  }
}
