package com.github.xandergos.terraindiffusionmc.mc.mixin.client;

import com.github.xandergos.terraindiffusionmc.mc.client.WorldSettingsScreen;
import com.github.xandergos.terraindiffusionmc.mc.minecraft.WorldTypes;
import com.github.xandergos.terraindiffusionmc.world.WorldSettings;
import java.util.Optional;
import net.minecraft.client.gui.screens.worldselection.CreateWorldScreen;
import net.minecraft.client.gui.screens.worldselection.WorldGenSettingsComponent;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** 1.18.2: the built-in pack comes through ServerPacksSource (PacksMixin); here only the pending choice is handled. */
@Mixin(CreateWorldScreen.class)
public abstract class CreateWorldScreenMixin {
  @Shadow
  @Final
  public WorldGenSettingsComponent worldGenSettingsComponent;

  /** A new Create World screen starts from the config defaults: a choice made for an abandoned world is dropped. */
  @Inject(method = "<init>", at = @At("TAIL"))
  private void terrainDiffusion$clearPending(CallbackInfo ci) {
    WorldSettings.clearPending();
  }

  /** Tells the integrated server whether this world is a Terrain Diffusion world, and its world height. */
  @Inject(method = "onCreate", at = @At("HEAD"))
  private void terrainDiffusion$markWorldType(CallbackInfo ci) {
    Optional<?> preset = ((WorldGenSettingsComponentAccess) worldGenSettingsComponent).terrainDiffusion$preset();
    boolean ours = WorldSettingsScreen.PRESET != null && preset.isPresent() && preset.get() == WorldSettingsScreen.PRESET;
    WorldTypes.markNewWorld(ours ? WorldTypes.scaleType(WorldSettings.pendingOrDefaults().heightTier()) : null);
  }
}
