package com.github.xandergos.terraindiffusionmc.mc.mixin;

import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig;
import com.github.xandergos.terraindiffusionmc.mc.minecraft.TerrainDiffusion;
import com.github.xandergos.terraindiffusionmc.mc.minecraft.WorldTypes;
import net.minecraft.core.RegistryAccess;
import net.minecraft.server.dedicated.DedicatedServerProperties;
import net.minecraft.world.level.levelgen.WorldGenSettings;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * 1.18.2 has no data-driven world presets: server.properties level-type
 * {@code terrain-diffusion-mc:terrain_diffusion} builds the world with {@link WorldTypes#create}.
 */
@Mixin(WorldGenSettings.class)
public abstract class WorldTypeMixin {
  @Inject(method = "create", at = @At("HEAD"), cancellable = true)
  private static void terrainDiffusion$worldType(RegistryAccess registries,
      DedicatedServerProperties.WorldGenProperties properties, CallbackInfoReturnable<WorldGenSettings> cir) {
    String type = properties.levelType().replace("\\:", ":");
    if (!type.equals(TerrainDiffusion.id("terrain_diffusion").toString())) return;
    long seed = WorldGenSettings.parseSeed(properties.levelSeed()).orElse(new java.util.Random().nextLong());
    cir.setReturnValue(WorldTypes.create(registries, seed, properties.generateStructures(), false,
        WorldTypes.scaleType(TerrainDiffusionConfig.newWorldSettings().heightTier())));
  }
}
