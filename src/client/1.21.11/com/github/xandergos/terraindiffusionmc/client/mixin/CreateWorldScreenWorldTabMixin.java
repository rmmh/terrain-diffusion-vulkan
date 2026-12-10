package com.github.xandergos.terraindiffusionmc.client.mixin;

import com.github.xandergos.terraindiffusionmc.client.WorldScaleSettingsScreen;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.screens.worldselection.CreateWorldScreen;
import net.minecraft.client.gui.screens.worldselection.WorldCreationUiState;
import net.minecraft.core.registries.Registries;
import net.minecraft.resources.Identifier;
import net.minecraft.resources.ResourceKey;
import net.minecraft.world.level.levelgen.presets.WorldPreset;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Reuses the World tab's "Customize" button for Terrain Diffusion worlds: it opens the world scale screen.
 * The lambdas and the outer-instance field have no Mojang names, so they keep their intermediary names.
 */
@Mixin(targets = "net.minecraft.client.gui.screens.worldselection.CreateWorldScreen$WorldTab")
public abstract class CreateWorldScreenWorldTabMixin {
  private static final ResourceKey<WorldPreset> TERRAIN_DIFFUSION = ResourceKey.create(Registries.WORLD_PRESET,
      Identifier.fromNamespaceAndPath("terrain-diffusion-mc", "terrain_diffusion"));

  @Shadow
  @Final
  CreateWorldScreen field_42182;

  @Shadow
  @Final
  private Button customizeTypeButton;

  /** The world-type listener: re-enable Customize after vanilla disables it for presets without an editor. */
  @Inject(method = "method_48676", at = @At("TAIL"))
  private void terrainDiffusion$enableCustomize(WorldCreationUiState state, CallbackInfo ci) {
    if (terrainDiffusion$selected()) customizeTypeButton.active = true;
  }

  @Inject(method = "openPresetEditor", at = @At("HEAD"), cancellable = true)
  private void terrainDiffusion$openScaleScreen(CallbackInfo ci) {
    if (!terrainDiffusion$selected()) return;
    Minecraft.getInstance().setScreen(new WorldScaleSettingsScreen(field_42182));
    ci.cancel();
  }

  private boolean terrainDiffusion$selected() {
    WorldCreationUiState state = field_42182.getUiState();
    WorldCreationUiState.WorldTypeEntry type = state == null ? null : state.getWorldType();
    return type != null && type.preset() != null && type.preset().is(TERRAIN_DIFFUSION);
  }
}
