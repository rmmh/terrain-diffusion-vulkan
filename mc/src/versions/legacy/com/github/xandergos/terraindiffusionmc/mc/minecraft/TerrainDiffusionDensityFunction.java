package com.github.xandergos.terraindiffusionmc.mc.minecraft;

import com.github.xandergos.terraindiffusionmc.world.TerrainQuery;
import com.github.xandergos.terraindiffusionmc.world.TerrainQuery.Output;
import com.mojang.serialization.Codec;
import com.mojang.serialization.MapCodec;
import com.mojang.serialization.codecs.RecordCodecBuilder;
import net.minecraft.util.KeyDispatchDataCodec;
import net.minecraft.world.level.levelgen.DensityFunction;

/**
 * Terrain Diffusion as a density function, for the pre-compiled density API (1.18.2 to 26.2). Outputs and logic:
 * TerrainQuery.sample. As a {@link DensityFunction.SimpleFunction} it has no children, so the default fillArray and
 * child mapping (mapAll, or mapChildren in 26.2) apply unchanged.
 */
public record TerrainDiffusionDensityFunction(Output output, float scale) implements DensityFunction.SimpleFunction {
  public static final MapCodec<TerrainDiffusionDensityFunction> CODEC = RecordCodecBuilder.mapCodec(i -> i.group(
          Codec.STRING.optionalFieldOf("output", "density").forGetter(f -> f.output.serializedName()),
          Codec.FLOAT.optionalFieldOf("scale", 1f).forGetter(TerrainDiffusionDensityFunction::scale))
      .apply(i, (output, scale) -> new TerrainDiffusionDensityFunction(Output.parse(output), scale)));
  private static final KeyDispatchDataCodec<TerrainDiffusionDensityFunction> DISPATCH = KeyDispatchDataCodec.of(CODEC);

  @Override
  public double compute(FunctionContext context) {
    return TerrainQuery.sample(output, scale, context.blockX(), context.blockY(), context.blockZ());
  }

  @Override
  public double minValue() {
    return TerrainQuery.min(output, scale);
  }

  @Override
  public double maxValue() {
    return TerrainQuery.max(output, scale);
  }

  @Override
  public KeyDispatchDataCodec<? extends DensityFunction> codec() {
    return DISPATCH;
  }
}
