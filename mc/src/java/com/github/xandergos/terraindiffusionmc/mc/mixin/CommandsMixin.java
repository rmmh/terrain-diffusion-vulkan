package com.github.xandergos.terraindiffusionmc.mc.mixin;

import com.github.xandergos.terraindiffusionmc.mc.minecraft.TerrainDiffusion;
import com.mojang.brigadier.CommandDispatcher;
import net.minecraft.commands.CommandBuildContext;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** 26.4 builds the dispatcher in registerVanillaCommands, then freezes it into lookup tables. */
@Mixin(value = Commands.class, remap = false)
public abstract class CommandsMixin {
  @Inject(method = "registerVanillaCommands", at = @At("TAIL"))
  private static void terrainDiffusion$commands(CommandDispatcher<CommandSourceStack> dispatcher,
      Commands.CommandSelection selection, CommandBuildContext context, CallbackInfo ci) {
    TerrainDiffusion.registerCommands(dispatcher);
  }
}
