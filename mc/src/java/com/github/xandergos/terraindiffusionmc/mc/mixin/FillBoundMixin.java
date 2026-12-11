package com.github.xandergos.terraindiffusionmc.mc.mixin;

import com.github.xandergos.terraindiffusionmc.mc.minecraft.TerrainDiffusion;
import com.github.xandergos.terraindiffusionmc.world.FillBound;
import java.util.Set;
import net.minecraft.core.Holder;
import net.minecraft.server.level.WorldGenRegion;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.StructureManager;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.blending.Blender;
import net.minecraft.world.level.levelgen.densityfunction.DensityVolume;
import net.minecraft.world.level.levelgen.structure.TerrainAdjustment;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Stops the terrain fill at the top of what a Terrain Diffusion chunk can contain ({@link FillBound}): 26.3+ sample
 * the density over chunkVolume() and scan each column down from its top, so a shorter volume skips both. The volume
 * keeps its bottom (and so the interpolation grid); everything above it stays air, as the full fill would make it.
 */
@Mixin(value = NoiseBasedChunkGenerator.class, remap = false)
public abstract class FillBoundMixin {
  /** Sea level for the chunk being built on this thread, or MIN_VALUE when it must not be bounded. */
  @Unique
  private static final ThreadLocal<int[]> terrainDiffusion$fill = ThreadLocal.withInitial(() -> new int[1]);

  @Shadow
  @Final
  private Holder<NoiseGeneratorSettings> settings;

  @Inject(method = "buildTerrain(Lnet/minecraft/world/level/chunk/ChunkAccess;Lnet/minecraft/world/level/levelgen/blending/Blender;Lnet/minecraft/world/level/levelgen/RandomState;Lnet/minecraft/world/level/StructureManager;Lnet/minecraft/server/level/WorldGenRegion;Ljava/util/Set;Lnet/minecraft/world/level/levelgen/NoiseSettings;)Lnet/minecraft/world/level/chunk/ChunkAccess;",
      at = @At("HEAD"))
  private void terrainDiffusion$fillStart(ChunkAccess chunk, Blender blender, RandomState random,
      StructureManager structures, WorldGenRegion region, Set<?> biomes, NoiseSettings noise,
      CallbackInfoReturnable<ChunkAccess> cir) {
    terrainDiffusion$fill.get()[0] = blender == Blender.empty() && settings.is(TerrainDiffusion.id("terrain_diffusion"))
        ? ((NoiseBasedChunkGenerator) (Object) this).getSeaLevel() : Integer.MIN_VALUE;
  }

  @Inject(method = "chunkVolume", at = @At("RETURN"), cancellable = true)
  private static void terrainDiffusion$boundVolume(ChunkAccess chunk, NoiseSettings noise,
      CallbackInfoReturnable<DensityVolume> cir) {
    int seaLevel = terrainDiffusion$fill.get()[0];
    terrainDiffusion$fill.get()[0] = Integer.MIN_VALUE;
    if (seaLevel == Integer.MIN_VALUE || terrainDiffusion$adapting(chunk)) return;
    ChunkPos pos = chunk.getPos();
    int height = FillBound.height(noise.minY(), noise.height(), FillBound.top(pos.getMinBlockX(), pos.getMinBlockZ(), seaLevel));
    if (FillBound.VERIFY) {
      terrainDiffusion$verifyTop.set(noise.minY() + height);
    } else if (height < noise.height()) {
      cir.setReturnValue(new DensityVolume(16, height, 16, pos.getMinBlockX(), noise.minY(), pos.getMinBlockZ()));
    }
  }

  /** Verify mode: first y the bound would have skipped in the chunk being built on this thread. */
  @Unique
  private static final ThreadLocal<Integer> terrainDiffusion$verifyTop = new ThreadLocal<>();

  @Inject(method = "buildTerrain(Lnet/minecraft/world/level/chunk/ChunkAccess;Lnet/minecraft/world/level/levelgen/blending/Blender;Lnet/minecraft/world/level/levelgen/RandomState;Lnet/minecraft/world/level/StructureManager;Lnet/minecraft/server/level/WorldGenRegion;Ljava/util/Set;Lnet/minecraft/world/level/levelgen/NoiseSettings;)Lnet/minecraft/world/level/chunk/ChunkAccess;",
      at = @At("RETURN"))
  private void terrainDiffusion$verify(ChunkAccess chunk, Blender blender, RandomState random,
      StructureManager structures, WorldGenRegion region, Set<?> biomes, NoiseSettings noise,
      CallbackInfoReturnable<ChunkAccess> cir) {
    Integer skipFrom = terrainDiffusion$verifyTop.get();
    if (skipFrom == null) return;
    terrainDiffusion$verifyTop.remove();
    int violations = 0;
    for (int y = skipFrom; y < noise.minY() + noise.height(); y++) {
      for (int z = 0; z < 16; z++) {
        for (int x = 0; x < 16; x++) {
          if (!chunk.getBlockState(new net.minecraft.core.BlockPos(chunk.getPos().getMinBlockX() + x, y,
              chunk.getPos().getMinBlockZ() + z)).isAir()) violations++;
        }
      }
    }
    FillBound.verified(chunk.getPos().x(), chunk.getPos().z(), skipFrom, violations);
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
