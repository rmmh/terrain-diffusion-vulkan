package com.github.xandergos.terraindiffusionmc.mc.mixin;

import net.minecraft.core.BlockPos;
import net.minecraft.world.level.biome.Biome;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/** No altitude snow in warm biomes: Terrain Diffusion mountains reach far above vanilla's snow line. */
@Mixin(value = Biome.class, remap = false)
public abstract class BiomeMixin {
  @Shadow
  public abstract float getBaseTemperature();

  @Shadow
  public abstract boolean hasPrecipitation();

  @Inject(method = "getPrecipitationAt", at = @At("HEAD"), cancellable = true)
  private void terrainDiffusion$noAltitudeSnow(BlockPos pos, int seaLevel, CallbackInfoReturnable<Biome.Precipitation> cir) {
    if (!hasPrecipitation()) cir.setReturnValue(Biome.Precipitation.NONE);
    else if (getBaseTemperature() >= 0.15F) cir.setReturnValue(Biome.Precipitation.RAIN);
  }
}
