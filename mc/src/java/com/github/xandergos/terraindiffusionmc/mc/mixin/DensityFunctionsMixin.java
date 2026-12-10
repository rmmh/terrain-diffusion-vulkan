package com.github.xandergos.terraindiffusionmc.mc.mixin;

import com.github.xandergos.terraindiffusionmc.mc.minecraft.TerrainDiffusion;
import com.github.xandergos.terraindiffusionmc.mc.minecraft.TerrainDiffusionDensityFunction;
import com.mojang.serialization.MapCodec;
import net.minecraft.core.WritableRegistry;
import net.minecraft.world.level.levelgen.densityfunction.DensityFunction;
import net.minecraft.world.level.levelgen.densityfunction.DensityFunctions;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(value = DensityFunctions.class, remap = false)
public abstract class DensityFunctionsMixin {
  @Inject(method = "bootstrap", at = @At("TAIL"))
  private static void terrainDiffusion$register(WritableRegistry<MapCodec<? extends DensityFunction>> registry, CallbackInfo ci) {
    TerrainDiffusion.registerDensityFunction(registry, TerrainDiffusionDensityFunction.CODEC);
  }
}
