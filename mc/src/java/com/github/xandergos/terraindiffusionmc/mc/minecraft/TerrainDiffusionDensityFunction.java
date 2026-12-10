package com.github.xandergos.terraindiffusionmc.mc.minecraft;

import com.github.xandergos.terraindiffusionmc.world.TerrainQuery;
import com.github.xandergos.terraindiffusionmc.world.TerrainQuery.Output;
import com.mojang.serialization.Codec;
import com.mojang.serialization.MapCodec;
import com.mojang.serialization.codecs.RecordCodecBuilder;
import net.minecraft.util.Interval;
import net.minecraft.world.level.levelgen.densityfunction.DensityBuffer;
import net.minecraft.world.level.levelgen.densityfunction.DensityFunction;
import net.minecraft.world.level.levelgen.densityfunction.DensitySampler;
import net.minecraft.world.level.levelgen.densityfunction.DensityVolume;
import net.minecraft.world.level.levelgen.densityfunction.DfRewriteRule;
import net.minecraft.world.level.levelgen.densityfunction.SamplerContext;

/**
 * Terrain Diffusion as a density function: {@code {"type": "terrain-diffusion-mc:terrain_diffusion", "output": ...,
 * "scale": ...}}. Outputs (see TerrainQuery.Output): density (the terrain shape), height (surface Y), and the vanilla
 * biome parameters temperature, humidity, continentalness and erosion. All logic is in TerrainQuery.sample.
 */
public record TerrainDiffusionDensityFunction(Output output, float scale) implements DensityFunction {
  public static final MapCodec<TerrainDiffusionDensityFunction> CODEC = RecordCodecBuilder.mapCodec(i -> i.group(
          Codec.STRING.optionalFieldOf("output", "density").forGetter(f -> f.output.serializedName()),
          Codec.FLOAT.optionalFieldOf("scale", 1f).forGetter(TerrainDiffusionDensityFunction::scale))
      .apply(i, (output, scale) -> new TerrainDiffusionDensityFunction(Output.parse(output), scale)));

  @Override
  public DensitySampler compileSampler(CompileContext context) {
    return new DensitySampler() {
      @Override
      public float sampleValue(SamplerContext ctx, int x, int y, int z) {
        return TerrainQuery.sample(output, scale, x, y, z);
      }

      @Override
      public void sampleVolume(SamplerContext ctx, DensityBuffer buffer, DensityVolume volume) {
        // Same order as DensitySampler.sampleVolumeNaive: x, then z, then y.
        int i = 0;
        for (int ix = 0; ix < volume.sizeX(); ix++) {
          int x = volume.blockX(ix);
          for (int iz = 0; iz < volume.sizeZ(); iz++) {
            int z = volume.blockZ(iz);
            if (output.dependsOnY()) {
              for (int iy = 0; iy < volume.sizeY(); iy++) buffer.set(i++, TerrainQuery.sample(output, scale, x, volume.blockY(iy), z));
            } else {
              float v = TerrainQuery.sample(output, scale, x, 0, z);
              for (int iy = 0; iy < volume.sizeY(); iy++) buffer.set(i++, v);
            }
          }
        }
      }
    };
  }

  @Override
  public DensityFunction rewriteChildren(DfRewriteRule rule) {
    return this;
  }

  @Override
  public Interval range() {
    return Interval.of(TerrainQuery.min(output, scale), TerrainQuery.max(output, scale));
  }

  @Override
  public int domainAxes() {
    return output.dependsOnY() ? ALL_AXES : (AXIS_X | AXIS_Z);
  }

  @Override
  public MapCodec<? extends DensityFunction> codec() {
    return CODEC;
  }
}
