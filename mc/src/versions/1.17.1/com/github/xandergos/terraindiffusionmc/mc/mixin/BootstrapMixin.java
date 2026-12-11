package com.github.xandergos.terraindiffusionmc.mc.mixin;

import com.github.xandergos.terraindiffusionmc.mc.minecraft.TerrainDiffusion;
import net.minecraft.server.Bootstrap;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** 1.17.1: bootstrap also registers the biome source (TerrainDiffusion.bootstrap). */
@Mixin(value = Bootstrap.class, remap = false)
public abstract class BootstrapMixin {
  @Inject(method = "bootStrap", at = @At("TAIL"))
  private static void terrainDiffusion$start(CallbackInfo ci) {
    TerrainDiffusion.bootstrap();
  }
}
