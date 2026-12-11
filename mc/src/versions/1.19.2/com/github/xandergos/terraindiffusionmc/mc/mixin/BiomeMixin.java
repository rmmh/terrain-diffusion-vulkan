package com.github.xandergos.terraindiffusionmc.mc.mixin;

import net.minecraft.core.BlockPos;
import net.minecraft.world.level.biome.Biome;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * No altitude snow in warm biomes (1.18.2-1.19.2: precipitation is per biome; snow comes from the height-adjusted
 * temperature, so warm biomes keep their base temperature at any height).
 */
@Mixin(Biome.class)
public abstract class BiomeMixin {
  @Shadow
  public abstract float getBaseTemperature();

  @Inject(method = "getHeightAdjustedTemperature", at = @At("HEAD"), cancellable = true)
  private void terrainDiffusion$noAltitudeSnow(BlockPos pos, CallbackInfoReturnable<Float> cir) {
    if (getBaseTemperature() >= 0.15F) cir.setReturnValue(getBaseTemperature());
  }
}
