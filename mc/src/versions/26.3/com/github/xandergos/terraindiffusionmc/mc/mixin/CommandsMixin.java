package com.github.xandergos.terraindiffusionmc.mc.mixin;

import com.github.xandergos.terraindiffusionmc.mc.minecraft.TerrainDiffusion;
import net.minecraft.commands.Commands;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** 26.1 to 26.3 build the dispatcher in the Commands constructor and keep it there. */
@Mixin(value = Commands.class, remap = false)
public abstract class CommandsMixin {
  @Inject(method = "<init>", at = @At("RETURN"))
  private void terrainDiffusion$commands(CallbackInfo ci) {
    TerrainDiffusion.registerCommands(((Commands) (Object) this).getDispatcher());
  }
}
