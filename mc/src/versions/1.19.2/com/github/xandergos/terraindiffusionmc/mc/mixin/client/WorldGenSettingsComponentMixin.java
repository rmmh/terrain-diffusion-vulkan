package com.github.xandergos.terraindiffusionmc.mc.mixin.client;

import com.github.xandergos.terraindiffusionmc.mc.client.WorldSettingsScreen;
import com.google.common.collect.ImmutableMap;
import java.util.Map;
import java.util.Optional;
import net.minecraft.client.gui.screens.worldselection.PresetEditor;
import net.minecraft.client.gui.screens.worldselection.WorldGenSettingsComponent;
import net.minecraft.resources.ResourceKey;
import net.minecraft.world.level.levelgen.presets.WorldPreset;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Redirect;

/**
 * 1.19-1.19.2: adds the Terrain Diffusion preset to vanilla's preset editors. {@code PresetEditor.EDITORS} is an
 * immutable map in an interface, read only here (whether "Customize" is shown, and what it opens), so those reads
 * get vanilla's editors plus ours. Both readers (setVisibility and the Customize button's action) are instance
 * methods, so the handler is too (Forge's Mixin 0.8.5 checks that).
 */
@Mixin(WorldGenSettingsComponent.class)
public abstract class WorldGenSettingsComponentMixin {
  private static Map<Optional<ResourceKey<WorldPreset>>, PresetEditor> terrainDiffusion$editors;

  @Redirect(method = "*", at = @At(value = "FIELD", opcode = org.objectweb.asm.Opcodes.GETSTATIC,
      target = "Lnet/minecraft/client/gui/screens/worldselection/PresetEditor;EDITORS:Ljava/util/Map;"))
  private Map<Optional<ResourceKey<WorldPreset>>, PresetEditor> terrainDiffusion$withOurs() {
    if (terrainDiffusion$editors == null) {
      terrainDiffusion$editors = ImmutableMap.<Optional<ResourceKey<WorldPreset>>, PresetEditor>builder()
          .putAll(PresetEditor.EDITORS)
          .put(Optional.of(WorldSettingsScreen.PRESET), (screen, context) -> new WorldSettingsScreen(screen))
          .build();
    }
    return terrainDiffusion$editors;
  }
}
