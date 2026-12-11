package com.github.xandergos.terraindiffusionmc.mc.mixin;

import net.minecraft.core.BlockPos;
import net.minecraft.world.level.biome.Biome;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/** No altitude snow in warm biomes (1.19.4-1.21.1: getPrecipitationAt(BlockPos)). */
@Mixin(Biome.class)
public abstract class BiomeMixin {
  @Shadow
  public abstract float getBaseTemperature();

  @Shadow
  public abstract boolean hasPrecipitation();

  @Inject(method = "getPrecipitationAt", at = @At("HEAD"), cancellable = true)
  private void terrainDiffusion$noAltitudeSnow(BlockPos pos, CallbackInfoReturnable<Biome.Precipitation> cir) {
    if (!hasPrecipitation()) cir.setReturnValue(Biome.Precipitation.NONE);
    else if (getBaseTemperature() >= 0.15F) cir.setReturnValue(Biome.Precipitation.RAIN);
  }

  /**
   * Nor altitude ice: freezing (and snow) also test warmEnoughToRain, which uses the altitude-cooled temperature.
   * The model's climate already includes altitude, so a biome warm enough for rain is warm enough at any height.
   */
  @Inject(method = "warmEnoughToRain", at = @At("HEAD"), cancellable = true)
  private void terrainDiffusion$noAltitudeIce(CallbackInfoReturnable<Boolean> cir) {
    if (getBaseTemperature() >= 0.15F) cir.setReturnValue(true);
  }
}
