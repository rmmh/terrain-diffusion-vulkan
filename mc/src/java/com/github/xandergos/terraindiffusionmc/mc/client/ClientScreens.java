package com.github.xandergos.terraindiffusionmc.mc.client;

import com.mojang.blaze3d.pipeline.RenderTarget;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.screens.Screen;

/** Screen and frame access that moved between releases (26.2+: {@code Minecraft.gui}, {@code GameRenderer}). */
final class ClientScreens {
  private ClientScreens() {}

  static Screen current(Minecraft mc) {
    return mc.gui.screen();
  }

  static void set(Minecraft mc, Screen screen) {
    mc.gui.setScreen(screen);
  }

  static RenderTarget frame(Minecraft mc) {
    return mc.gameRenderer.mainRenderTarget();
  }
}
