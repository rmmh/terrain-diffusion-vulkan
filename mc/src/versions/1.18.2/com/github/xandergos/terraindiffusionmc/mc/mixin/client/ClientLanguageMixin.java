package com.github.xandergos.terraindiffusionmc.mc.mixin.client;

import com.github.xandergos.terraindiffusionmc.mc.bootstrap.Translations;
import java.util.List;
import java.util.Map;
import net.minecraft.client.resources.language.ClientLanguage;
import net.minecraft.server.packs.resources.Resource;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * The mod's translations from its own jar (1.18.2). Fabric and Quilt load no mod assets without their APIs; on Forge and
 * NeoForge the same strings also arrive through the mod's resource pack, which (like any resource pack) wins.
 */
@Mixin(value = ClientLanguage.class, remap = false)
public abstract class ClientLanguageMixin {
  /** 1.18.2: appendFrom has no language argument; the mod ships English only, so add it on the first call. */
  @Inject(method = "appendFrom", at = @At("HEAD"))
  private static void terrainDiffusion$strings(List<Resource> resources, Map<String, String> out, CallbackInfo ci) {
    Translations.addTo("en_us", out);
  }
}
