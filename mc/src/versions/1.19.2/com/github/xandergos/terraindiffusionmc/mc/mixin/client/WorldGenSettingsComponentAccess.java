package com.github.xandergos.terraindiffusionmc.mc.mixin.client;

import java.util.Optional;
import net.minecraft.client.gui.screens.worldselection.WorldCreationContext;
import net.minecraft.client.gui.screens.worldselection.WorldGenSettingsComponent;
import net.minecraft.core.Holder;
import net.minecraft.world.level.levelgen.presets.WorldPreset;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.gen.Accessor;
import org.spongepowered.asm.mixin.gen.Invoker;

/** 1.19-1.19.2: the Create World screen's chosen world preset, and its (package-private) settings update. */
@Mixin(WorldGenSettingsComponent.class)
public interface WorldGenSettingsComponentAccess {
  @Accessor("preset")
  Optional<Holder<WorldPreset>> terrainDiffusion$preset();

  @Invoker("updateSettings")
  void terrainDiffusion$update(WorldCreationContext.Updater updater);
}
