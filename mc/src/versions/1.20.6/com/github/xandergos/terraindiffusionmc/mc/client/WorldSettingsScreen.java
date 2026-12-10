package com.github.xandergos.terraindiffusionmc.mc.client;

import com.github.xandergos.terraindiffusionmc.world.WorldSettings;
import com.github.xandergos.terraindiffusionmc.world.WorldSettings.Field;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.components.AbstractSliderButton;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.StringWidget;
import net.minecraft.client.gui.components.Tooltip;
import net.minecraft.client.gui.layouts.LinearLayout;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.components.OptionsList;
import net.minecraft.client.gui.screens.OptionsSubScreen;
import net.minecraft.client.gui.screens.worldselection.CreateWorldScreen;
import net.minecraft.core.Holder;
import net.minecraft.core.registries.Registries;
import net.minecraft.network.chat.CommonComponents;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.Identifier;
import net.minecraft.resources.ResourceKey;
import net.minecraft.world.level.dimension.DimensionType;
import net.minecraft.world.level.dimension.LevelStem;
import net.minecraft.world.level.levelgen.WorldDimensions;

/**
 * The Terrain Diffusion preset's "Customize" screen: one slider per {@link WorldSettings.Field}, in a scrolling
 * options list. Done hands the choice to the integrated server ({@link WorldSettings#setPending}) and switches the
 * overworld to the dimension type (world height) for the chosen scale.
 */
public final class WorldSettingsScreen extends OptionsSubScreen {
  public static final String MOD_ID = "terrain-diffusion-mc";
  private static final String KEY = MOD_ID + ".settings.";
  private static final int SLIDER_WIDTH = 310;
  private static final Field[][] GROUPS = {
      {Field.SCALE, Field.CONTINENT_SIZE, Field.OCEAN_COVERAGE, Field.ELEVATION_GUIDANCE},
      {Field.CLIMATE_ZONE_SIZE, Field.TEMPERATURE_OFFSET, Field.PRECIPITATION_SCALE, Field.CLIMATE_GUIDANCE}};
  private static final String[] GROUP_KEYS = {"terrain", "climate"};

  private final List<FieldSlider> sliders = new ArrayList<>();
  private WorldSettings settings = WorldSettings.pendingOrDefaults();

  public WorldSettingsScreen(Screen parent) {
    super(parent, Minecraft.getInstance().options, Component.translatable(KEY + "title"));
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
    sliders.clear();
    for (int g = 0; g < GROUPS.length; g++) {
      // 1.21.1 has no OptionsList.addHeader: a full-width text row instead.
      list.addSmall(new StringWidget(SLIDER_WIDTH, 20, Component.translatable(KEY + "group." + GROUP_KEYS[g]), font), null);
      for (Field field : GROUPS[g]) {
        FieldSlider slider = new FieldSlider(field);
        sliders.add(slider);
        // A null second widget gives a one-widget row; the row keeps the slider's own (full) width.
        list.addSmall(slider, null);
      }
    }
  }

  @Override
  protected void addFooter() {
    LinearLayout footer = layout.addToFooter(LinearLayout.horizontal().spacing(8));
    footer.addChild(Button.builder(Component.translatable(KEY + "reset"), b -> reset()).width(100).build());
    footer.addChild(Button.builder(CommonComponents.GUI_DONE, b -> done()).width(100).build());
    footer.addChild(Button.builder(CommonComponents.GUI_CANCEL, b -> onClose()).width(100).build());
  }

  /** The settings the sliders show now. */
  public WorldSettings settings() {
    return settings;
  }

  /** Moves every slider to {@code values} (used by Reset and the UI test hook). */
  public void show(WorldSettings values) {
    settings = values;
    for (FieldSlider slider : sliders) slider.show(slider.field.get(values));
  }

  public void reset() {
    show(WorldSettings.DEFAULT);
  }

  public void done() {
    WorldSettings.setPending(settings);
    if (lastScreen instanceof CreateWorldScreen create) applyWorldHeight(create, settings.scale());
    onClose();
  }

  /** Switches the overworld to the pre-registered dimension type (world height) for the chosen scale. */
  private static void applyWorldHeight(CreateWorldScreen screen, int scale) {
    ResourceKey<DimensionType> key = ResourceKey.create(Registries.DIMENSION_TYPE,
        Identifier.fromNamespaceAndPath(MOD_ID, "terrain_diffusion_scale_" + scale));
    screen.getUiState().updateDimensions((registries, dimensions) -> {
      LevelStem overworld = dimensions.get(LevelStem.OVERWORLD).orElse(null);
      Holder<DimensionType> type = registries.lookupOrThrow(Registries.DIMENSION_TYPE).get(key).orElse(null);
      if (overworld == null || type == null) return dimensions;
      Map<ResourceKey<LevelStem>, LevelStem> map = new HashMap<>(dimensions.dimensions());
      map.put(LevelStem.OVERWORLD, new LevelStem(type, overworld.generator()));
      return new WorldDimensions(map);
    });
  }

  private final class FieldSlider extends AbstractSliderButton {
    final Field field;

    FieldSlider(Field field) {
      super(0, 0, SLIDER_WIDTH, 20, Component.empty(), position(field, field.get(settings)));
      this.field = field;
      setTooltip(Tooltip.create(Component.translatable(KEY + field.key() + ".tooltip")));
      updateMessage();
    }

    void show(float v) {
      value = position(field, v);
      updateMessage();
    }

    private float current() {
      return field.clamp(field.min + (float) value * (field.max - field.min));
    }

    @Override
    protected void updateMessage() {
      setMessage(Component.translatable("options.generic_value", Component.translatable(KEY + field.key()),
          Component.literal(field.format(current()))));
    }

    @Override
    protected void applyValue() {
      settings = settings.with(field, current());
    }
  }

  private static double position(Field field, float v) {
    return Math.max(0, Math.min(1, (v - field.min) / (double) (field.max - field.min)));
  }
}
