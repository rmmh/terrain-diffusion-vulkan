package com.github.xandergos.terraindiffusionmc.mc.mixin;

import com.github.xandergos.terraindiffusionmc.mc.bootstrap.PackFiles;
import com.github.xandergos.terraindiffusionmc.mc.minecraft.ModPack;
import net.minecraft.server.packs.repository.PackRepository;
import net.minecraft.server.packs.repository.ServerPacksSource;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(value = ServerPacksSource.class, remap = false)
public abstract class PacksMixin {
  @Inject(method = "createPackRepository", at = @At("RETURN"))
  private static void terrainDiffusion$pack(CallbackInfoReturnable<PackRepository> ci) {
    PacksAccess access = (PacksAccess) ci.getReturnValue();
    access.terrainDiffusion$sources(PackFiles.withSource(access.terrainDiffusion$sources(), ModPack.SOURCE));
  }
}
