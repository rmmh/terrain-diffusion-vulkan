package com.github.xandergos.terraindiffusionmc.mc.mixin.client;

import com.github.xandergos.terraindiffusionmc.mc.client.WorldSettingsScreen;
import net.minecraft.client.gui.screens.worldselection.PresetEditor;
import net.minecraft.client.gui.screens.worldselection.WorldCreationUiState;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

/**
 * Adds the Terrain Diffusion preset to vanilla's preset editors. {@code PresetEditor.EDITORS} is an immutable map in
 * an interface, so this answers the one lookup that reads it: the Create World screen enables "Customize" when this
 * returns an editor, and the button opens the editor's screen.
 */
@Mixin(value = WorldCreationUiState.class, remap = false)
public abstract class WorldCreationUiStateMixin {
  @Shadow
  public abstract WorldCreationUiState.WorldTypeEntry getWorldType();

  @Inject(method = "getPresetEditor", at = @At("HEAD"), cancellable = true)
  private void terrainDiffusion$editor(CallbackInfoReturnable<PresetEditor> cir) {
    WorldCreationUiState.WorldTypeEntry type = getWorldType();
    if (type != null && WorldSettingsScreen.isOurs(type.preset())) cir.setReturnValue(WorldSettingsScreen.EDITOR);
  }
}
