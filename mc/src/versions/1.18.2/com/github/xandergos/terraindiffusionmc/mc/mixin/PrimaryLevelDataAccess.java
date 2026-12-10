package com.github.xandergos.terraindiffusionmc.mc.mixin;

import net.minecraft.world.level.levelgen.WorldGenSettings;
import net.minecraft.world.level.storage.PrimaryLevelData;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Mutable;
import org.spongepowered.asm.mixin.gen.Accessor;

/** 1.18.2: replaces a new world's generator settings (NewWorldTypeMixin). */
@Mixin(PrimaryLevelData.class)
public interface PrimaryLevelDataAccess {
  @Mutable
  @Accessor("worldGenSettings")
  void terrainDiffusion$setWorldGenSettings(WorldGenSettings settings);
}
