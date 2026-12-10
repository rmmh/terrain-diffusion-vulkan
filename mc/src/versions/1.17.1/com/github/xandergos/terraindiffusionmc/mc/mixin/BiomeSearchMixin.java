package com.github.xandergos.terraindiffusionmc.mc.mixin;

import com.github.xandergos.terraindiffusionmc.world.TerrainQuery;
import net.minecraft.world.level.biome.BiomeSource;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Biome searches (stronghold placement, /locate biome, cartographer maps) sample biomes across huge areas; inside
 * them (1.17.1: the 8-argument findBiomeHorizontal, which the 6-argument one calls; a bare name would be remapped to one overload only), Terrain Diffusion's climate comes from the coarse model instead of full-resolution terrain tiles.
 */
@Mixin(value = BiomeSource.class, remap = false)
public abstract class BiomeSearchMixin {
  @Inject(method = "findBiomeHorizontal(IIIIILjava/util/function/Predicate;Ljava/util/Random;Z)Lnet/minecraft/core/BlockPos;", at = @At("HEAD"), require = 1)
  private void terrainDiffusion$searchStart(CallbackInfoReturnable<?> ci) {
    TerrainQuery.beginSearch();
  }

  @Inject(method = "findBiomeHorizontal(IIIIILjava/util/function/Predicate;Ljava/util/Random;Z)Lnet/minecraft/core/BlockPos;", at = @At("RETURN"), require = 1)
  private void terrainDiffusion$searchEnd(CallbackInfoReturnable<?> ci) {
    TerrainQuery.endSearch();
  }
}
