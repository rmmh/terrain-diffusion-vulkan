package com.github.xandergos.terraindiffusionmc.mc.mixin;

import com.github.xandergos.terraindiffusionmc.mc.minecraft.ModPack;
import java.util.function.Consumer;
import net.minecraft.server.packs.repository.Pack;
import net.minecraft.server.packs.repository.ServerPacksSource;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/** 1.18.2-1.19.2: the server's built-in packs come from ServerPacksSource.loadPacks; ours is listed with vanilla's. */
@Mixin(ServerPacksSource.class)
public abstract class PacksMixin {
  @Inject(method = "loadPacks", at = @At("TAIL"))
  private void terrainDiffusion$pack(Consumer<Pack> consumer, Pack.PackConstructor constructor, CallbackInfo ci) {
    ModPack.SOURCE.loadPacks(consumer, constructor);
  }
}
