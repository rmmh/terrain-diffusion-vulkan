package com.github.xandergos.terraindiffusionmc.mc.mixin;

import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig;
import com.github.xandergos.terraindiffusionmc.mc.minecraft.TerrainDiffusion;
import com.github.xandergos.terraindiffusionmc.mc.minecraft.WorldTypes;
import java.util.Locale;
import java.util.Properties;
import net.minecraft.core.RegistryAccess;
import net.minecraft.world.level.levelgen.WorldGenSettings;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * 1.17.1 has no world presets: server.properties level-type {@code terrain-diffusion-mc:terrain_diffusion} builds the
 * world with {@link WorldTypes#create}. 1.17.1's WorldGenSettings.create reads the raw server.properties; seed and
 * generate-structures are parsed as vanilla does.
 */
@Mixin(WorldGenSettings.class)
public abstract class WorldTypeMixin {
  @Inject(method = "create", at = @At("HEAD"), cancellable = true)
  private static void terrainDiffusion$worldType(RegistryAccess registries, Properties properties,
      CallbackInfoReturnable<WorldGenSettings> cir) {
    Object levelType = properties.get("level-type");
    if (levelType == null) return;
    String type = levelType.toString().replace("\\:", ":").toLowerCase(Locale.ROOT);
    if (!type.equals(TerrainDiffusion.id("terrain_diffusion").toString())) return;
    String seedText = properties.getProperty("level-seed", "");
    long seed = new java.util.Random().nextLong();
    if (!seedText.isEmpty()) {
      try {
        long parsed = Long.parseLong(seedText);
        if (parsed != 0L) seed = parsed;
      } catch (NumberFormatException e) {
        seed = seedText.hashCode();
      }
    }
    boolean structures = !"false".equalsIgnoreCase(properties.getProperty("generate-structures", "true"));
    cir.setReturnValue(WorldTypes.create(registries, seed, structures, false, WorldTypes.scaleType(TerrainDiffusionConfig.newWorldSettings().heightTier())));
  }
}
