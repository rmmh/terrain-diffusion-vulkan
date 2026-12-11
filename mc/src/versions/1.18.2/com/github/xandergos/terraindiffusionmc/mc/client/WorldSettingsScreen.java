package com.github.xandergos.terraindiffusionmc.mc.client;

import com.github.xandergos.terraindiffusionmc.mc.bootstrap.SettingsScreenModel;
import com.github.xandergos.terraindiffusionmc.world.WorldSettings;
import com.mojang.blaze3d.vertex.PoseStack;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.events.GuiEventListener;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.screens.worldselection.WorldPreset;
import net.minecraft.network.chat.CommonComponents;
import net.minecraft.network.chat.TranslatableComponent;

/**
 * The Terrain Diffusion world type's "Customize" screen, 1.18.2: the same sliders, groups, buttons and behaviour as
 * the newer releases, in two columns (Terrain, Climate) as on 1.19.4-1.20.1. Done hands the choice to the integrated
 * server ({@link WorldSettings#setPending}); the world height for the scale is applied when the world is created
 * (CreateWorldScreenMixin, WorldTypes). Contents and layout come from the shared {@link SettingsScreenModel}.
 */
public final class WorldSettingsScreen extends Screen {
  /** The "Terrain Diffusion" client world type (WorldPresetMixin). */
  public static WorldPreset PRESET;

  private final Screen lastScreen;
  private final SettingsScreenModel model = new SettingsScreenModel();

  public WorldSettingsScreen(Screen parent) {
    super(new TranslatableComponent(SettingsScreenModel.TITLE));
    this.lastScreen = parent;
  }

  @Override
  protected void init() {
    int column = SettingsScreenModel.columnWidth(width);
    for (int i = 0; i < SettingsScreenModel.SLIDERS; i++) {
      addRenderableWidget(new SettingsSlider(model, i, SettingsScreenModel.sliderX(width, i),
          SettingsScreenModel.sliderY(i), column));
    }
    int y = SettingsScreenModel.buttonY(height);
    addRenderableWidget(new Button(SettingsScreenModel.buttonX(width, 0), y, 100, 20,
        new TranslatableComponent(SettingsScreenModel.RESET), b -> model.reset()));
    addRenderableWidget(new Button(SettingsScreenModel.buttonX(width, 1), y, 100, 20, CommonComponents.GUI_DONE,
        b -> done()));
    addRenderableWidget(new Button(SettingsScreenModel.buttonX(width, 2), y, 100, 20, CommonComponents.GUI_CANCEL,
        b -> onClose()));
  }

  @Override
  public void render(PoseStack pose, int mouseX, int mouseY, float partialTick) {
    renderBackground(pose);
    drawCenteredString(pose, font, title, width / 2, SettingsScreenModel.TITLE_Y, SettingsScreenModel.WHITE);
    for (int g = 0; g < SettingsScreenModel.GROUP_COUNT; g++) {
      drawCenteredString(pose, font, new TranslatableComponent(SettingsScreenModel.groupKey(g)),
          SettingsScreenModel.labelX(width, g), SettingsScreenModel.LABEL_Y, SettingsScreenModel.WHITE);
    }
    super.render(pose, mouseX, mouseY, partialTick);
    for (GuiEventListener child : children()) {
      if (child instanceof SettingsSlider slider && slider.isMouseOver(mouseX, mouseY)) {
        renderTooltip(pose, font.split(new TranslatableComponent(SettingsScreenModel.tooltipKey(slider.index)), 200),
            mouseX, mouseY);
      }
    }
  }

  @Override
  public void onClose() {
    minecraft.setScreen(lastScreen);
  }

  /** Moves every slider to {@code values} (the UI test hook). */
  public void show(WorldSettings values) {
    model.show(values);
  }

  public void done() {
    model.commit();
    onClose();
  }
}
