package com.github.xandergos.terraindiffusionmc.mc.mixin.client;

import com.github.xandergos.terraindiffusionmc.world.WorldSettings;
import com.mojang.datafixers.util.Pair;
import com.mojang.serialization.JsonOps;
import net.minecraft.client.gui.screens.worldselection.CreateWorldScreen;
import net.minecraft.core.RegistryAccess;
import net.minecraft.resources.RegistryOps;
import net.minecraft.server.WorldLoader;
import net.minecraft.world.level.levelgen.WorldGenSettings;
import net.minecraft.world.level.levelgen.presets.WorldPresets;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.ModifyArg;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * 1.19-1.19.2: the screen's pack repository uses ServerPacksSource, which PacksMixin extends; but a fresh Create World
 * screen builds its registries from the built-in ones only, so data-pack world presets (ours) are not listed until the
 * data packs are reloaded. Its world data supplier here loads the packs' registries first, as that reload does.
 */
@Mixin(CreateWorldScreen.class)
public abstract class CreateWorldScreenMixin {
  /** A new Create World screen starts from the config defaults: a choice made for an abandoned world is dropped. */
  @Inject(method = "<init>", at = @At("TAIL"))
  private void terrainDiffusion$clearPending(CallbackInfo ci) {
    WorldSettings.clearPending();
  }

  @ModifyArg(method = "openFresh", index = 1, at = @At(value = "INVOKE",
      target = "Lnet/minecraft/server/WorldLoader;load(Lnet/minecraft/server/WorldLoader$InitConfig;Lnet/minecraft/server/WorldLoader$WorldDataSupplier;Lnet/minecraft/server/WorldLoader$ResultFactory;Ljava/util/concurrent/Executor;Ljava/util/concurrent/Executor;)Ljava/util/concurrent/CompletableFuture;"))
  private static WorldLoader.WorldDataSupplier<WorldGenSettings> terrainDiffusion$withPackRegistries(
      WorldLoader.WorldDataSupplier<WorldGenSettings> vanilla) {
    return (resources, packs) -> {
      RegistryAccess.Writable registries = RegistryAccess.builtinCopy();
      RegistryOps.createAndLoad(JsonOps.INSTANCE, registries, resources);
      RegistryAccess.Frozen frozen = registries.freeze();
      return Pair.of(WorldPresets.createNormalWorldFromPreset(frozen), frozen);
    };
  }
}
