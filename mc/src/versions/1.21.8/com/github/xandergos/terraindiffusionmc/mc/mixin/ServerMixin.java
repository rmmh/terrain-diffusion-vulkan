package com.github.xandergos.terraindiffusionmc.mc.mixin;

import com.github.xandergos.terraindiffusionmc.Lifecycle;
import com.github.xandergos.terraindiffusionmc.mc.minecraft.TerrainDiffusion;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.storage.ServerLevelData;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** 1.18.2-1.21.8: createLevels takes a ChunkProgressListener; setInitialSpawn has no load listener. */
@Mixin(MinecraftServer.class)
public abstract class ServerMixin {
  @Inject(method = "createLevels", at = @At("HEAD"))
  private void terrainDiffusion$starting(CallbackInfo ci) {
    Lifecycle.serverStarting();
  }

  @Inject(method = "createLevels", at = @At("TAIL"))
  private void terrainDiffusion$levels(CallbackInfo ci) {
    TerrainDiffusion.overworldLoaded(((MinecraftServer) (Object) this).overworld());
  }

  @Inject(method = "setInitialSpawn", at = @At("HEAD"), cancellable = true)
  private static void terrainDiffusion$spawn(ServerLevel level, ServerLevelData data, boolean bonusChest,
      boolean debug, CallbackInfo ci) {
    if (TerrainDiffusion.setInitialSpawn(level, data)) ci.cancel();
  }

  @Inject(method = "stopServer", at = @At("HEAD"))
  private void terrainDiffusion$stopping(CallbackInfo ci) {
    Lifecycle.serverStopping();
  }
}
