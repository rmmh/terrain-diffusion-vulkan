package com.github.xandergos.terraindiffusionmc.mc.mixin;

import com.github.xandergos.terraindiffusionmc.mc.minecraft.ModPack;
import java.util.LinkedHashSet;
import java.util.Set;
import net.minecraft.server.packs.repository.PackRepository;
import net.minecraft.server.packs.repository.RepositorySource;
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
    Set<RepositorySource> sources = new LinkedHashSet<>(access.terrainDiffusion$sources());
    sources.add(ModPack.SOURCE);
    access.terrainDiffusion$sources(sources);
  }
}
