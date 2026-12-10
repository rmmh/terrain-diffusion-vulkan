package com.github.xandergos.terraindiffusionmc.mc.mixin.client;

import com.github.xandergos.terraindiffusionmc.mc.minecraft.ModPack;
import com.github.xandergos.terraindiffusionmc.world.WorldSettings;
import java.util.Arrays;
import net.minecraft.client.gui.screens.worldselection.CreateWorldScreen;
import net.minecraft.server.packs.repository.RepositorySource;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.ModifyArg;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** 1.19.4-1.21.1: openFresh builds the pack repository itself. */
@Mixin(value = CreateWorldScreen.class, remap = false)
public abstract class CreateWorldScreenMixin {
  /** A new Create World screen starts from the config defaults: a choice made for an abandoned world is dropped. */
  @Inject(method = "<init>", at = @At("TAIL"))
  private void terrainDiffusion$clearPending(CallbackInfo ci) {
    WorldSettings.clearPending();
  }

  /**
   * The screen builds its data pack repository directly ({@code new PackRepository(new ServerPacksSource(...))})
   * instead of through {@code ServerPacksSource.createPackRepository}, which PacksMixin extends; add the built-in
   * pack here too, or the Terrain Diffusion world type is missing from the list.
   */
  @ModifyArg(method = "openFresh", at = @At(value = "INVOKE",
      target = "Lnet/minecraft/server/packs/repository/PackRepository;<init>([Lnet/minecraft/server/packs/repository/RepositorySource;)V"))
  private static RepositorySource[] terrainDiffusion$pack(RepositorySource[] sources) {
    RepositorySource[] out = Arrays.copyOf(sources, sources.length + 1);
    out[sources.length] = ModPack.SOURCE;
    return out;
  }
}
