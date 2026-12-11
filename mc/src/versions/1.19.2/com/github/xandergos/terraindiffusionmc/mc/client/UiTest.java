package com.github.xandergos.terraindiffusionmc.mc.client;

import com.github.xandergos.terraindiffusionmc.world.WorldSettings;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Screenshot;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.CycleButton;
import net.minecraft.client.gui.components.events.GuiEventListener;
import net.minecraft.client.gui.screens.ConfirmScreen;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.screens.TitleScreen;
import net.minecraft.client.gui.screens.worldselection.CreateWorldScreen;
import net.minecraft.core.Holder;
import net.minecraft.network.chat.contents.TranslatableContents;

/**
 * Test-only client driver, enabled by {@code -Dterraindiffusion.uitest=1} (1.19-1.19.2: the pre-tab Create World
 * screen with its world type cycle button): Create World, More World Options, Terrain Diffusion world type, Customize,
 * non-default settings, Done, Create; screenshots ({@code screenshots/tdui-*.png}) along the way, then quits once the
 * player is in the world.
 */
public final class UiTest {
  public static final boolean ENABLED = System.getProperty("terraindiffusion.uitest") != null;
  public static final WorldSettings VALUES = new WorldSettings(3, 1.5f, 2f, 0.4f, 5f, 0.6f, 2f, 0.5f);
  private static final int WAIT = 20;
  private static int step;
  private static int ticks;

  private UiTest() {}

  public static void tick(Minecraft mc) {
    if (++ticks < WAIT || mc.getOverlay() != null) return;
    switch (step) {
      case 0 -> {
        if (!(ClientScreens.current(mc) instanceof TitleScreen)) return;
        log("open Create World");
        CreateWorldScreen.openFresh(mc, null);
        next();
      }
      case 1 -> {
        if (!(ClientScreens.current(mc) instanceof CreateWorldScreen)) return;
        press(button(mc, "selectWorld.moreWorldOptions"));
        CycleButton<?> type = typeButton(mc);
        for (int i = 0; i < 20 && !ours(type.getValue()); i++) type.onPress();
        if (!ours(type.getValue())) throw new IllegalStateException("Terrain Diffusion world type not listed");
        next();
      }
      case 2 -> {
        shot(mc, "create-world-tab");
        Button customize = button(mc, "selectWorld.customizeType");
        log("customize active=" + customize.active + " visible=" + customize.visible);
        press(customize);
        next();
      }
      case 3 -> {
        Screen screen = ClientScreens.current(mc);
        if (!(screen instanceof WorldSettingsScreen settings)) throw new IllegalStateException("not opened: " + screen);
        shot(mc, "settings-initial");
        settings.show(VALUES);
        next();
      }
      case 4 -> {
        shot(mc, "settings-custom");
        ((WorldSettingsScreen) ClientScreens.current(mc)).done();
        log("pending " + WorldSettings.pendingOrDefaults().describe());
        next();
      }
      case 5 -> {
        shot(mc, "create-world-after");
        press(button(mc, "selectWorld.create"));
        next();
      }
      case 6 -> {
        if (mc.player == null || ClientScreens.current(mc) != null) {
          if (ticks % 100 == 0) log("waiting for the world; screen " + ClientScreens.current(mc));
          if (ClientScreens.current(mc) instanceof ConfirmScreen) {
            // Vanilla's "experimental settings" warning for data-pack worldgen.
            shot(mc, "confirm");
            press(button(mc, "gui.yes"));
          }
          return;
        }
        if (ticks < 100) return;
        shot(mc, "in-world");
        next();
      }
      case 7 -> {
        log("done");
        mc.stop();
        next();
      }
      default -> {}
    }
  }

  private static void next() {
    step++;
    ticks = 0;
  }

  private static void log(String message) {
    System.out.println("TERRAIN_DIFFUSION_UITEST " + message);
  }

  private static void shot(Minecraft mc, String name) {
    Screenshot.grab(mc.gameDirectory, "tdui-" + name + ".png", ClientScreens.frame(mc), m -> {});
    log("screenshot " + name);
  }

  private static CycleButton<?> typeButton(Minecraft mc) {
    for (GuiEventListener child : ClientScreens.current(mc).children()) {
      if (child instanceof CycleButton<?> b && b.getValue() instanceof Holder<?>) return b;
    }
    throw new IllegalStateException("no world type button");
  }

  private static Button button(Minecraft mc, String key) {
    for (GuiEventListener child : ClientScreens.current(mc).children()) {
      if (child instanceof Button b && b.getMessage().getContents() instanceof TranslatableContents t && t.getKey().equals(key)) {
        return b;
      }
    }
    throw new IllegalStateException("no button " + key + " on " + ClientScreens.current(mc));
  }

  private static boolean ours(Object value) {
    return value instanceof Holder<?> holder && holder.unwrapKey().map(WorldSettingsScreen.PRESET::equals).orElse(false);
  }

  private static void press(Button button) {
    button.onPress();
  }
}
