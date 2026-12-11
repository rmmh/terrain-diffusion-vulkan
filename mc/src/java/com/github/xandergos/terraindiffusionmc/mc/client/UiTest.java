package com.github.xandergos.terraindiffusionmc.mc.client;

import com.github.xandergos.terraindiffusionmc.world.WorldSettings;
import java.lang.reflect.Method;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Screenshot;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.events.GuiEventListener;
import net.minecraft.client.gui.screens.ConfirmScreen;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.screens.TitleScreen;
import net.minecraft.client.gui.screens.worldselection.CreateWorldScreen;
import net.minecraft.client.gui.screens.worldselection.WorldCreationUiState;
import net.minecraft.client.input.InputWithModifiers;
import net.minecraft.network.chat.contents.TranslatableContents;

/**
 * Test-only client driver, enabled by {@code -Dterraindiffusion.uitest=1}: title screen, Create World, Terrain
 * Diffusion world type, World tab, Customize, non-default settings, Done, Create; screenshots
 * ({@code screenshots/tdui-*.png}) along the way, then quits once the player is in the world.
 */
public final class UiTest {
  public static final boolean ENABLED = System.getProperty("terraindiffusion.uitest") != null;
  public static final WorldSettings VALUES = new WorldSettings(3, 1.5f, 2f, 0.4f, 5f, 0.6f, 2f, 0.5f);
  private static final int WAIT = 20;
  /** Ticks to stay in the world before quitting (-Dterraindiffusion.uitest.holdTicks), e.g. for other mods' work. */
  private static final int HOLD = Integer.getInteger("terraindiffusion.uitest.holdTicks", 0);
  private static int step;
  private static int ticks;

  private UiTest() {}

  public static void tick(Minecraft mc) {
    if (++ticks < WAIT) return;
    switch (step) {
      case 0 -> {
        if (!(ClientScreens.current(mc) instanceof TitleScreen)) return;
        log("open Create World");
        CreateWorldScreen.openFresh(mc, () -> ClientScreens.set(mc, null));
        next();
      }
      case 1 -> {
        if (!(ClientScreens.current(mc) instanceof CreateWorldScreen create)) return;
        WorldCreationUiState state = create.getUiState();
        WorldCreationUiState.WorldTypeEntry ours = state.getNormalPresetList().stream()
            .filter(e -> e.preset() != null && e.preset().unwrapKey().map(k -> k.identifier().getNamespace()
                .equals(com.github.xandergos.terraindiffusionmc.Lifecycle.MOD_ID)).orElse(false))
            .findFirst().orElse(null);
        if (ours == null) {
          if (ticks < 200) return;
          throw new IllegalStateException("Terrain Diffusion world type not listed: " + state.getNormalPresetList()
              .stream().map(e -> String.valueOf(e.preset())).toList());
        }
        state.setWorldType(ours);
        selectTab(create, 1);
        next();
      }
      case 2 -> {
        shot(mc, "create-world-tab");
        Button customize = button(mc, "selectWorld.customizeType");
        log("customize active=" + customize.active);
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
        if (ticks < HOLD) {
          if (ticks % 200 == 0) log("holding " + ticks + "/" + HOLD);
          return;
        }
        if (HOLD > 0) shot(mc, "in-world-held");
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
    Screenshot.grab(mc.gameDirectory, "tdui-" + name + ".png", ClientScreens.frame(mc), 1, m -> {});
    log("screenshot " + name);
  }

  /** The tab bar's type differs between releases (TabNavigationBar, MenuTabBar); both have selectTab(int, boolean). */
  private static void selectTab(CreateWorldScreen screen, int index) {
    for (GuiEventListener child : screen.children()) {
      try {
        Method select = child.getClass().getMethod("selectTab", int.class, boolean.class);
        select.invoke(child, index, false);
        return;
      } catch (ReflectiveOperationException ignored) {
        // Not the tab bar.
      }
    }
    throw new IllegalStateException("no tab bar");
  }

  private static Button button(Minecraft mc, String key) {
    for (GuiEventListener child : ClientScreens.current(mc).children()) {
      if (child instanceof Button b && b.getMessage().getContents() instanceof TranslatableContents t
          && t.getKey().equals(key)) {
        return b;
      }
    }
    throw new IllegalStateException("no button " + key + " on " + ClientScreens.current(mc));
  }

  private static void press(Button button) {
    button.onPress(new InputWithModifiers() {
      @Override
      public int input() {
        return 257; // Enter
      }

      @Override
      public int modifiers() {
        return 0;
      }
    });
  }
}
