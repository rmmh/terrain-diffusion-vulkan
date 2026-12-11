package com.github.xandergos.terraindiffusionmc.mc.mixin;

import com.github.xandergos.terraindiffusionmc.mc.minecraft.TerrainDiffusion;
import com.github.xandergos.terraindiffusionmc.world.FillBound;
import net.minecraft.core.Holder;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.StructureManager;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.blending.Blender;
import net.minecraft.world.level.levelgen.structure.TerrainAdjustment;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.ModifyVariable;

/**
 * Stops the terrain fill at the top of what a Terrain Diffusion chunk can contain ({@link FillBound}): doFill fills
 * cells from cellCountY - 1 down, so a smaller count skips the cells above (they stay air, as the full fill would
 * make them).
 */
@Mixin(value = NoiseBasedChunkGenerator.class, remap = false)
public abstract class FillBoundMixin {
  @Shadow
  @Final
  protected Holder<NoiseGeneratorSettings> settings;

  @ModifyVariable(method = "doFill", at = @At("HEAD"), argsOnly = true, ordinal = 1)
  private int terrainDiffusion$boundFill(int cellCountY, Blender blender, StructureManager structures, RandomState random, ChunkAccess chunk, int minCellY) {
    if (blender != Blender.empty() || !settings.is(TerrainDiffusion.id("terrain_diffusion")) || terrainDiffusion$adapting(chunk)) {
      return cellCountY;
    }
    ChunkPos pos = chunk.getPos();
    int top = FillBound.top(pos.getMinBlockX(), pos.getMinBlockZ(), ((NoiseBasedChunkGenerator) (Object) this).getSeaLevel());
    return FillBound.cells(minCellY, settings.value().noiseSettings().getCellHeight(), cellCountY, top);
  }

  /** Whether a structure that reshapes terrain (the beardifier's) references this chunk. */
  @Unique
  private static boolean terrainDiffusion$adapting(ChunkAccess chunk) {
    for (var structure : chunk.getAllReferences().keySet()) {
      if (structure.terrainAdaptation() != TerrainAdjustment.NONE) return true;
    }
    return false;
  }
}
