package com.github.xandergos.terraindiffusionmc.mc.client;

import com.github.xandergos.terraindiffusionmc.Lifecycle;
import com.github.xandergos.terraindiffusionmc.mc.bootstrap.SettingsScreenModel;
import com.github.xandergos.terraindiffusionmc.world.WorldSettings;
import java.util.HashMap;
import java.util.Map;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.StringWidget;
import net.minecraft.client.gui.layouts.LinearLayout;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.components.OptionsList;
import net.minecraft.client.gui.screens.OptionsSubScreen;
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
 * The Terrain Diffusion preset's "Customize" screen (1.20.5-1.20.6: OptionsSubScreen without an options list; as 1.21.1 otherwise): one slider per {@link WorldSettings.Field}, in a scrolling
 * options list. Done hands the choice to the integrated server ({@link WorldSettings#setPending}) and switches the
 * overworld to the dimension type (world height) for the chosen scale. What it shows comes from the shared
 * {@link SettingsScreenModel}; this class only builds the widgets.
 */
public final class WorldSettingsScreen extends OptionsSubScreen {
  /** Opens this screen for the Create World screen's "Customize" button (WorldCreationUiStateMixin). */
  public static final PresetEditor EDITOR = (parent, context) -> new WorldSettingsScreen(parent);
  private static final int SLIDER_WIDTH = 310;

  private final SettingsScreenModel model = new SettingsScreenModel();

  public WorldSettingsScreen(Screen parent) {
    super(parent, Minecraft.getInstance().options, Component.translatable(SettingsScreenModel.TITLE));
  }

  /** Whether {@code preset} is the Terrain Diffusion world preset. */
  public static boolean isOurs(Holder<WorldPreset> preset) {
    return preset != null && preset.is(Identifier.fromNamespaceAndPath(Lifecycle.MOD_ID, "terrain_diffusion"));
  }

  /** 1.20.5-1.20.6: OptionsSubScreen has the header/footer layout but no options list of its own. */
  private OptionsList list;

  @Override
  protected void init() {
    list = layout.addToContents(new OptionsList(minecraft, width, height, this));
    addOptions();
    super.init();
  }

  @Override
  protected void repositionElements() {
    super.repositionElements();
    list.updateSize(width, layout);
  }

  private void addOptions() {
    for (int i = 0; i < SettingsScreenModel.SLIDERS; i++) {
      String heading = SettingsScreenModel.headingBefore(i);
      // 1.21.1 has no OptionsList.addHeader: a full-width text row instead.
      if (heading != null) list.addSmall(new StringWidget(SLIDER_WIDTH, 20, Component.translatable(heading), font), null);
      // A null second widget gives a one-widget row; the row keeps the slider's own (full) width.
      list.addSmall(new SettingsSlider(model, i, 0, 0, SLIDER_WIDTH), null);
    }
  }

  @Override
  protected void addFooter() {
    LinearLayout footer = layout.addToFooter(LinearLayout.horizontal().spacing(8));
    footer.addChild(Button.builder(Component.translatable(SettingsScreenModel.RESET), b -> model.reset()).width(100).build());
    footer.addChild(Button.builder(CommonComponents.GUI_DONE, b -> done()).width(100).build());
    footer.addChild(Button.builder(CommonComponents.GUI_CANCEL, b -> onClose()).width(100).build());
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
      Map<ResourceKey<LevelStem>, LevelStem> map = new HashMap<>(dimensions.dimensions());
      map.put(LevelStem.OVERWORLD, new LevelStem(type, overworld.generator()));
      return new WorldDimensions(map);
    });
  }
}
