package com.github.xandergos.terraindiffusionmc.mc.mixin;

import com.github.xandergos.terraindiffusionmc.mc.minecraft.TerrainDiffusion;
import com.github.xandergos.terraindiffusionmc.mc.minecraft.TerrainDiffusionDensityFunction;
import com.mojang.serialization.MapCodec;
import net.minecraft.core.Registry;
import net.minecraft.world.level.levelgen.densityfunction.DensityFunction;
import net.minecraft.world.level.levelgen.densityfunction.DensityFunctions;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/** 26.3: bootstrap takes a Registry and returns the last codec it registered. */
@Mixin(value = DensityFunctions.class, remap = false)
public abstract class DensityFunctionsMixin {
  @Inject(method = "bootstrap", at = @At("TAIL"))
  private static void terrainDiffusion$register(Registry<MapCodec<? extends DensityFunction>> registry,
      CallbackInfoReturnable<MapCodec<? extends DensityFunction>> ci) {
    TerrainDiffusion.registerDensityFunction(registry, TerrainDiffusionDensityFunction.CODEC);
  }
}
