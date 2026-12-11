package com.github.xandergos.terraindiffusionmc.mc.mixin;

import com.github.xandergos.terraindiffusionmc.Lifecycle;
import net.minecraft.server.Bootstrap;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** Game bootstrap: registries are being filled; models start loading in the background. */
@Mixin(value = Bootstrap.class, remap = false)
public abstract class BootstrapMixin {
  @Inject(method = "bootStrap", at = @At("TAIL"))
  private static void terrainDiffusion$start(CallbackInfo ci) {
    Lifecycle.start();
  }
}
