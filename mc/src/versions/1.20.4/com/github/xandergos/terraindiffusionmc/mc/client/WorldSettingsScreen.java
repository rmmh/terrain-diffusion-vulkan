package com.github.xandergos.terraindiffusionmc.mc.client;

import com.github.xandergos.terraindiffusionmc.Lifecycle;
import com.github.xandergos.terraindiffusionmc.mc.bootstrap.SettingsScreenModel;
import com.github.xandergos.terraindiffusionmc.world.WorldSettings;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.screens.worldselection.CreateWorldScreen;
import net.minecraft.client.gui.screens.worldselection.PresetEditor;
import net.minecraft.core.Holder;
import net.minecraft.core.registries.Registries;
import net.minecraft.network.chat.CommonComponents;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.Identifier;
import net.minecraft.resources.ResourceKey;
import net.minecraft.world.level.dimension.DimensionType;
import net.minecraft.world.level.dimension.LevelStem;
import net.minecraft.world.level.levelgen.WorldDimensions;
import net.minecraft.world.level.levelgen.presets.WorldPreset;

/**
 * The Terrain Diffusion preset's "Customize" screen, 1.20.2-1.20.4 (Screen.render draws the background), otherwise as 1.19.4-1.20.1: the same sliders, groups, buttons and behaviour as
 * the newer releases' options-list screen, laid out in two columns (Terrain, Climate) because these releases' options
 * list only holds option instances. Contents and layout come from the shared {@link SettingsScreenModel}.
 */
public final class WorldSettingsScreen extends Screen {
  /** Opens this screen for the Create World screen's "Customize" button (WorldCreationUiStateMixin). */
  public static final PresetEditor EDITOR = (parent, context) -> new WorldSettingsScreen(parent);

  private final Screen lastScreen;
  private final SettingsScreenModel model = new SettingsScreenModel();

  public WorldSettingsScreen(Screen parent) {
    super(Component.translatable(SettingsScreenModel.TITLE));
    this.lastScreen = parent;
  }

  /** Whether {@code preset} is the Terrain Diffusion world preset. */
  public static boolean isOurs(Holder<WorldPreset> preset) {
    return preset != null && preset.is(Identifier.fromNamespaceAndPath(Lifecycle.MOD_ID, "terrain_diffusion"));
  }

  @Override
  protected void init() {
    int column = SettingsScreenModel.columnWidth(width);
    for (int i = 0; i < SettingsScreenModel.SLIDERS; i++) {
      addRenderableWidget(new SettingsSlider(model, i, SettingsScreenModel.sliderX(width, i),
          SettingsScreenModel.sliderY(i), column));
    }
    int y = SettingsScreenModel.buttonY(height);
    addRenderableWidget(Button.builder(Component.translatable(SettingsScreenModel.RESET), b -> model.reset())
        .bounds(SettingsScreenModel.buttonX(width, 0), y, 100, 20).build());
    addRenderableWidget(Button.builder(CommonComponents.GUI_DONE, b -> done())
        .bounds(SettingsScreenModel.buttonX(width, 1), y, 100, 20).build());
    addRenderableWidget(Button.builder(CommonComponents.GUI_CANCEL, b -> onClose())
        .bounds(SettingsScreenModel.buttonX(width, 2), y, 100, 20).build());
  }

  @Override
  public void render(GuiGraphics graphics, int mouseX, int mouseY, float partialTick) {
    // 1.20.2+: Screen.render draws the background first, then the widgets; the labels go on top.
    super.render(graphics, mouseX, mouseY, partialTick);
    graphics.drawCenteredString(font, title, width / 2, SettingsScreenModel.TITLE_Y, SettingsScreenModel.WHITE);
    for (int g = 0; g < SettingsScreenModel.GROUP_COUNT; g++) {
      graphics.drawCenteredString(font, Component.translatable(SettingsScreenModel.groupKey(g)),
          SettingsScreenModel.labelX(width, g), SettingsScreenModel.LABEL_Y, SettingsScreenModel.WHITE);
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
    ResourceKey<DimensionType> key = ResourceKey.create(Registries.DIMENSION_TYPE,
        Identifier.fromNamespaceAndPath(Lifecycle.MOD_ID, path));
    screen.getUiState().updateDimensions((registries, dimensions) -> {
      LevelStem overworld = dimensions.get(LevelStem.OVERWORLD).orElse(null);
      Holder<DimensionType> type = registries.lookupOrThrow(Registries.DIMENSION_TYPE).get(key).orElse(null);
      if (overworld == null || type == null) return dimensions;
      return new WorldDimensions(WorldDimensions.withOverworld(dimensions.dimensions(), type, overworld.generator()));
    });
  }
}
