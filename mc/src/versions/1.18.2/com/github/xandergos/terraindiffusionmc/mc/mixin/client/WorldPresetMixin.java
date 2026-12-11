package com.github.xandergos.terraindiffusionmc.mc.mixin.client;

import com.github.xandergos.terraindiffusionmc.mc.client.WorldSettingsScreen;
import com.google.common.collect.ImmutableMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import net.minecraft.client.gui.screens.worldselection.WorldPreset;
import org.spongepowered.asm.mixin.Final;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Mutable;
import org.spongepowered.asm.mixin.Shadow;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * 1.18.2: the client's world types are hard-coded {@link WorldPreset}s with their own editors map. Adds "Terrain
 * Diffusion" after Amplified, with the settings screen as its Customize editor. Its own generator is vanilla's
 * overworld (the creation screen only has the built-in registries); CreateWorldScreenMixin marks the choice and the
 * integrated server swaps in our generator (NewWorldTypeMixin, WorldTypes).
 */
@Mixin(WorldPreset.class)
public abstract class WorldPresetMixin {
  @Shadow
  @Final
  protected static List<WorldPreset> PRESETS;

  @Shadow
  @Final
  @Mutable
  protected static Map<Optional<WorldPreset>, WorldPreset.PresetEditor> EDITORS;

  @Shadow
  @Final
  public static WorldPreset NORMAL;

  @Shadow
  @Final
  public static WorldPreset AMPLIFIED;

  @Inject(method = "<clinit>", at = @At("TAIL"))
  private static void terrainDiffusion$addPreset(CallbackInfo ci) {
    WorldPreset preset;
    try {
      // WorldPreset is abstract with a package-private constructor; NORMAL's own (anonymous) class takes the
      // description key suffix, giving "generator.terrain-diffusion-mc.terrain_diffusion" (the 1.19+ preset's key).
      var constructor = NORMAL.getClass().getDeclaredConstructor(String.class);
      constructor.setAccessible(true);
      preset = (WorldPreset) constructor.newInstance(com.github.xandergos.terraindiffusionmc.Lifecycle.MOD_ID + ".terrain_diffusion");
    } catch (ReflectiveOperationException e) {
      throw new IllegalStateException("Cannot add the Terrain Diffusion world type", e);
    }
    WorldSettingsScreen.PRESET = preset;
    PRESETS.add(PRESETS.indexOf(AMPLIFIED) + 1, preset);
    EDITORS = ImmutableMap.<Optional<WorldPreset>, WorldPreset.PresetEditor>builder()
        .putAll(EDITORS)
        .put(Optional.of(preset), (screen, settings) -> new WorldSettingsScreen(screen))
        .build();
  }
}
