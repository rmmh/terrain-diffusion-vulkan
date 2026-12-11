package com.github.xandergos.terraindiffusionmc.mc.mixin;

import com.github.xandergos.terraindiffusionmc.mc.minecraft.TerrainDiffusion;
import com.github.xandergos.terraindiffusionmc.world.FillBound;
import java.util.Collections;
import java.util.Map;
import java.util.Set;
import java.util.WeakHashMap;
import java.util.concurrent.CompletableFuture;
import net.minecraft.core.Holder;
import net.minecraft.server.level.WorldGenRegion;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.StructureManager;
import net.minecraft.world.level.biome.BiomeManager;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseChunk;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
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
import org.spongepowered.asm.mixin.injection.ModifyVariable;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Stops the terrain fill at the top of what a Terrain Diffusion chunk can contain ({@link FillBound}). 26.3's doFill
 * samples the density over its NoiseChunk's volume and fills each column from the top; it gets a shorter copy of that
 * volume. The NoiseChunk itself keeps the full height: it stays cached on the chunk, and the carvers' aquifer lookups
 * reach above the terrain.
 */
@Mixin(value = NoiseBasedChunkGenerator.class, remap = false)
public abstract class FillBoundMixin {
  /** Chunks whose terrain is being built with blending (old neighbouring chunks): never bounded. */
  @Unique
  private static final Map<ChunkAccess, Boolean> terrainDiffusion$blending = Collections.synchronizedMap(new WeakHashMap<>());
  /** Height for the doFill running on this thread, or 0 for the full volume. */
  @Unique
  private static final ThreadLocal<int[]> terrainDiffusion$height = ThreadLocal.withInitial(() -> new int[1]);

  @Shadow
  @Final
  private Holder<NoiseGeneratorSettings> settings;

  @Inject(method = "buildTerrain", at = @At("HEAD"))
  private void terrainDiffusion$recordBlending(ChunkAccess chunk, Blender blender, RandomState random,
      StructureManager structures, BiomeManager biomes, WorldGenRegion region, Set<?> biomeSet,
      CallbackInfoReturnable<CompletableFuture<ChunkAccess>> cir) {
    terrainDiffusion$blending.put(chunk, blender != Blender.empty());
  }

  @Inject(method = "doFill", at = @At("HEAD"))
  private void terrainDiffusion$fillStart(NoiseChunk noiseChunk, ChunkAccess chunk, CallbackInfo ci) {
    int[] height = terrainDiffusion$height.get();
    height[0] = 0;
    Boolean blending = terrainDiffusion$blending.remove(chunk);
    if (blending == null || blending || !settings.is(TerrainDiffusion.id("terrain_diffusion"))
        || terrainDiffusion$adapting(chunk)) {
      return;
    }
    DensityVolume volume = noiseChunk.volume();
    ChunkPos pos = chunk.getPos();
    int top = FillBound.top(pos.getMinBlockX(), pos.getMinBlockZ(), ((NoiseBasedChunkGenerator) (Object) this).getSeaLevel());
    height[0] = FillBound.height(volume.minBlockY(), volume.sizeY(), top);
  }

  @ModifyVariable(method = "doFill", at = @At("STORE"), ordinal = 0)
  private DensityVolume terrainDiffusion$boundVolume(DensityVolume volume) {
    int height = terrainDiffusion$height.get()[0];
    if (height <= 0 || height >= volume.sizeY() || volume.stepBlockY() != 1) return volume;
    return new DensityVolume(volume.sizeX(), height, volume.sizeZ(), volume.minBlockX(), volume.minBlockY(),
        volume.minBlockZ(), volume.stepBlockX(), volume.stepBlockY(), volume.stepBlockZ());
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
