package com.github.xandergos.terraindiffusionmc.mc.mixin;

import com.github.xandergos.terraindiffusionmc.mc.minecraft.TerrainDiffusionGenerator;
import java.util.function.Supplier;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * 1.17.1: every cell-corner density of a noise generator (chunk fill, getBaseHeight, getBaseColumn) comes from its
 * private fillNoiseColumn; for Terrain Diffusion worlds it comes from the model instead (TerrainDiffusionGenerator).
 */
@Mixin(NoiseBasedChunkGenerator.class)
public abstract class NoiseColumnMixin {
  @Shadow
  @Final
  protected Supplier<NoiseGeneratorSettings> settings;

  @Inject(method = "fillNoiseColumn", at = @At("HEAD"), cancellable = true)
  private void terrainDiffusion$column(double[] column, int cellX, int cellZ, int minCellY, int cellCountY,
      CallbackInfo ci) {
    if (TerrainDiffusionGenerator.isOurs((NoiseBasedChunkGenerator) (Object) this)) {
      TerrainDiffusionGenerator.fillColumn(settings.get().noiseSettings(), column, cellX, cellZ, minCellY, cellCountY);
      ci.cancel();
    }
  }
}
