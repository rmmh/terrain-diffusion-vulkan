package com.github.xandergos.terraindiffusionmc.mc.mixin;

import com.github.xandergos.terraindiffusionmc.mc.minecraft.TerrainDiffusion;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.Level;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * 1.18.2-1.21.1: the ServerLevel constructor starts stronghold placement on the worker pool (it samples terrain, so
 * each task waits for the world's seed and settings). On an existing world createLevels then builds the other
 * dimensions, whose ChunkMap constructors need a worker, before its TAIL hook runs: the server stalled until the
 * terrain wait timed out (60 s). So load the overworld's settings as soon as its chunk source (and data storage)
 * exists: the constructor's updateSkyBrightness() call comes right after. (Forge 1.20.1's Mixin 0.8.5 does not allow
 * injecting into the constructor body itself.) Later calls, once per tick, return at the first check.
 */
@Mixin(Level.class)
public abstract class LevelInitMixin {
  @Inject(method = "updateSkyBrightness", at = @At("HEAD"))
  private void terrainDiffusion$early(CallbackInfo ci) {
    if ((Object) this instanceof ServerLevel level) TerrainDiffusion.overworldLoaded(level);
  }
}
