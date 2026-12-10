package com.github.xandergos.terraindiffusionmc.mc.mixin;

import com.github.xandergos.terraindiffusionmc.mc.minecraft.WorldTypes;
import net.minecraft.resources.ResourceKey;
import net.minecraft.server.MinecraftServer;
import net.minecraft.world.level.dimension.DimensionType;
import net.minecraft.world.level.levelgen.WorldGenSettings;
import net.minecraft.world.level.storage.PrimaryLevelData;
import net.minecraft.world.level.storage.WorldData;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * 1.18.2: a world created on the client with the "Terrain Diffusion" world type arrives with vanilla's overworld (the
 * creation screen only has the built-in registries); swap in our generator from the loaded registries before the
 * levels are built. Saved with the world, so this happens once.
 */
@Mixin(MinecraftServer.class)
public abstract class NewWorldTypeMixin {
  @Shadow
  @Final
  protected WorldData worldData;

  @Inject(method = "createLevels", at = @At("HEAD"))
  private void terrainDiffusion$newWorldType(CallbackInfo ci) {
    ResourceKey<DimensionType> type = WorldTypes.takeNewWorld();
    if (type == null || !(worldData instanceof PrimaryLevelData data) || data.isInitialized()) return;
    WorldGenSettings old = data.worldGenSettings();
    ((PrimaryLevelDataAccess) data).terrainDiffusion$setWorldGenSettings(WorldTypes.create(
        ((MinecraftServer) (Object) this).registryAccess(), old.seed(), old.generateFeatures(),
        old.generateBonusChest(), type));
  }
}
