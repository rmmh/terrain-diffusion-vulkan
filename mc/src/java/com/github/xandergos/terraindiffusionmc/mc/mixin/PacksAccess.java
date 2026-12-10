package com.github.xandergos.terraindiffusionmc.mc.mixin;

import java.util.Set;
import net.minecraft.server.packs.repository.PackRepository;
import net.minecraft.server.packs.repository.RepositorySource;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Mutable;
import org.spongepowered.asm.mixin.gen.Accessor;

@Mixin(value = PackRepository.class, remap = false)
public interface PacksAccess {
  @Accessor("sources")
  Set<RepositorySource> terrainDiffusion$sources();

  @Mutable
  @Accessor("sources")
  void terrainDiffusion$sources(Set<RepositorySource> sources);
}
