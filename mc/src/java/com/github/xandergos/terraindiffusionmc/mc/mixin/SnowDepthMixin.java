package com.github.xandergos.terraindiffusionmc.mc.mixin;

import com.github.xandergos.terraindiffusionmc.mc.minecraft.TerrainDiffusion;
import com.github.xandergos.terraindiffusionmc.world.SnowDepth;
import net.minecraft.core.BlockPos;
import net.minecraft.tags.BlockTags;
import net.minecraft.world.level.WorldGenLevel;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.SnowLayerBlock;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.feature.SnowAndFreezeFeature;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;

/**
 * Snow lies deeper the colder the ground is ({@link SnowDepth}): vanilla's freeze-and-snow pass places one layer per
 * column; in Terrain Diffusion worlds the count follows the model's temperature, up to a snow block with 7 layers on
 * top. Snow on leaves or logs (tree canopies) stays a single layer, as in vanilla.
 */
@Mixin(value = SnowAndFreezeFeature.class, remap = false)
public abstract class SnowDepthMixin {
  @Redirect(method = "place", at = @At(value = "INVOKE",
      target = "Lnet/minecraft/world/level/WorldGenLevel;setBlock(Lnet/minecraft/core/BlockPos;Lnet/minecraft/world/level/block/state/BlockState;I)Z"))
  private boolean terrainDiffusion$deepSnow(WorldGenLevel level, BlockPos pos, BlockState state, int flags) {
    if (!state.is(Blocks.SNOW) || !TerrainDiffusion.isTerrainDiffusion(level.getLevel())) {
      return level.setBlock(pos, state, flags);
    }
    BlockState below = level.getBlockState(pos.below());
    if (below.is(BlockTags.LEAVES) || below.is(BlockTags.LOGS)) return level.setBlock(pos, state, flags);
    int depth = SnowDepth.layers(pos.getX(), pos.getZ());
    if (depth <= SnowDepth.SNOW_BLOCK_LAYERS) {
      return level.setBlock(pos, state.setValue(SnowLayerBlock.LAYERS, Math.max(1, depth)), flags);
    }
    BlockPos above = pos.above();
    if (level.isOutsideBuildHeight(above) || !level.getBlockState(above).isAir()) {
      return level.setBlock(pos, state.setValue(SnowLayerBlock.LAYERS, SnowDepth.SNOW_BLOCK_LAYERS), flags);
    }
    level.setBlock(pos, Blocks.SNOW_BLOCK.defaultBlockState(), flags);
    return level.setBlock(above, state.setValue(SnowLayerBlock.LAYERS, depth - SnowDepth.SNOW_BLOCK_LAYERS), flags);
  }
}
