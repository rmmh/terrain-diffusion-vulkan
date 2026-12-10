package com.github.xandergos.terraindiffusionmc.mc.mixin.client;

import java.util.Optional;
import net.minecraft.client.gui.screens.worldselection.WorldGenSettingsComponent;
import net.minecraft.client.gui.screens.worldselection.WorldPreset;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;

/** 1.18.2: the world type chosen on the Create World screen. */
@Mixin(WorldGenSettingsComponent.class)
public interface WorldGenSettingsComponentAccess {
  @Accessor("preset")
  Optional<WorldPreset> terrainDiffusion$preset();
}
