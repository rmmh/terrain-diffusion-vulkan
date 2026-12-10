package com.github.xandergos.terraindiffusionmc.mc.mixin.client;

import com.github.xandergos.terraindiffusionmc.mc.client.UiTest;
import net.minecraft.client.Minecraft;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** Drives {@link UiTest} once per client tick; inert unless -Dterraindiffusion.uitest is set. */
@Mixin(value = Minecraft.class, remap = false)
public abstract class MinecraftUiTestMixin {
  @Inject(method = "tick", at = @At("HEAD"))
  private void terrainDiffusion$uiTest(CallbackInfo ci) {
    if (UiTest.ENABLED) UiTest.tick((Minecraft) (Object) this);
  }
}
