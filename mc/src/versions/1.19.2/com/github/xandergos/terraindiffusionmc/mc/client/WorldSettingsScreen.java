package com.github.xandergos.terraindiffusionmc.mc.client;

import com.github.xandergos.terraindiffusionmc.Lifecycle;
import com.github.xandergos.terraindiffusionmc.mc.bootstrap.SettingsScreenModel;
import com.github.xandergos.terraindiffusionmc.mc.mixin.client.WorldGenSettingsComponentAccess;
import com.github.xandergos.terraindiffusionmc.world.WorldSettings;
import com.mojang.blaze3d.vertex.PoseStack;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.events.GuiEventListener;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.screens.worldselection.CreateWorldScreen;
import net.minecraft.core.Holder;
import net.minecraft.core.Registry;
import net.minecraft.network.chat.CommonComponents;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.ResourceKey;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.world.level.dimension.DimensionType;
import net.minecraft.world.level.levelgen.WorldGenSettings;
import net.minecraft.world.level.levelgen.presets.WorldPreset;

/**
 * The Terrain Diffusion preset's "Customize" screen, 1.19-1.19.2 (pre-1.19.3 widgets: Button constructor, no
 * Tooltip; Create World settings in WorldGenSettingsComponent): the same sliders, groups, buttons and behaviour as the
 * newer releases, in two columns (Terrain, Climate) as on 1.19.4-1.20.1. Done hands the choice to the integrated
 * server ({@link WorldSettings#setPending}) and switches the overworld to the scale's dimension type (world height).
 * Contents and layout come from the shared {@link SettingsScreenModel}.
 */
public final class WorldSettingsScreen extends Screen {
  /** The Terrain Diffusion world preset (data driven since 1.19). */
  public static final ResourceKey<WorldPreset> PRESET = ResourceKey.create(Registry.WORLD_PRESET_REGISTRY,
      new ResourceLocation(Lifecycle.MOD_ID, "terrain_diffusion"));

  private final Screen lastScreen;
  private final SettingsScreenModel model = new SettingsScreenModel();

  public WorldSettingsScreen(Screen parent) {
    super(Component.translatable(SettingsScreenModel.TITLE));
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
        Component.translatable(SettingsScreenModel.RESET), b -> model.reset()));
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
      drawCenteredString(pose, font, Component.translatable(SettingsScreenModel.groupKey(g)),
          SettingsScreenModel.labelX(width, g), SettingsScreenModel.LABEL_Y, SettingsScreenModel.WHITE);
    }
    super.render(pose, mouseX, mouseY, partialTick);
    for (GuiEventListener child : children()) {
      if (child instanceof SettingsSlider slider && slider.isMouseOver(mouseX, mouseY)) {
        renderTooltip(pose, font.split(Component.translatable(SettingsScreenModel.tooltipKey(slider.index)), 200),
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
    String heightType = model.commit();
    if (lastScreen instanceof CreateWorldScreen create) applyWorldHeight(create, heightType);
    onClose();
  }

  /** Switches the overworld to the pre-registered dimension type {@code path} (world height for the scale). */
  private static void applyWorldHeight(CreateWorldScreen screen, String path) {
    ResourceKey<DimensionType> key = ResourceKey.create(Registry.DIMENSION_TYPE_REGISTRY,
        new ResourceLocation(Lifecycle.MOD_ID, path));
    ((WorldGenSettingsComponentAccess) screen.worldGenSettingsComponent).terrainDiffusion$update(
        (registries, settings) -> {
          Holder<DimensionType> type = registries.registryOrThrow(Registry.DIMENSION_TYPE_REGISTRY).getHolder(key)
              .orElse(null);
          if (type == null) return settings;
          return new WorldGenSettings(settings.seed(), settings.generateStructures(), settings.generateBonusChest(),
              WorldGenSettings.withOverworld(settings.dimensions(), type, settings.overworld()));
        });
  }
}
