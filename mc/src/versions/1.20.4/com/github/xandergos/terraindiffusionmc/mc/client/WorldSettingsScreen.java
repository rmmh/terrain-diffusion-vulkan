package com.github.xandergos.terraindiffusionmc.mc.client;

import com.github.xandergos.terraindiffusionmc.world.WorldSettings;
import com.github.xandergos.terraindiffusionmc.world.WorldSettings.Field;
import java.util.ArrayList;
import java.util.List;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.gui.components.AbstractSliderButton;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.Tooltip;
import net.minecraft.client.gui.screens.Screen;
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
 * The Terrain Diffusion preset's "Customize" screen, 1.20.2-1.20.4 (Screen.render draws the background), otherwise as 1.19.4-1.20.1: the same sliders, groups, buttons and behaviour as
 * the newer releases' options-list screen, laid out in two columns (Terrain, Climate) because these releases' options
 * list only holds option instances.
 */
public final class WorldSettingsScreen extends Screen {
  public static final String MOD_ID = "terrain-diffusion-mc";
  private static final String KEY = MOD_ID + ".settings.";
  private static final Field[][] GROUPS = {
      {Field.SCALE, Field.CONTINENT_SIZE, Field.OCEAN_COVERAGE, Field.ELEVATION_GUIDANCE},
      {Field.CLIMATE_ZONE_SIZE, Field.TEMPERATURE_OFFSET, Field.PRECIPITATION_SCALE, Field.CLIMATE_GUIDANCE}};
  private static final String[] GROUP_KEYS = {"terrain", "climate"};
  private static final int TOP = 40;
  private static final int ROW = 24;

  private final Screen lastScreen;
  private final List<FieldSlider> sliders = new ArrayList<>();
  private WorldSettings settings = WorldSettings.pendingOrDefaults();
  private int columnWidth;

  public WorldSettingsScreen(Screen parent) {
    super(Component.translatable(KEY + "title"));
    this.lastScreen = parent;
  }

  @Override
  protected void init() {
    sliders.clear();
    columnWidth = Math.min(200, (width - 30) / 2);
    int left = width / 2 - columnWidth - 5;
    for (int g = 0; g < GROUPS.length; g++) {
      int x = left + g * (columnWidth + 10);
      for (int i = 0; i < GROUPS[g].length; i++) {
        FieldSlider slider = new FieldSlider(GROUPS[g][i], x, TOP + 14 + i * ROW, columnWidth);
        sliders.add(slider);
        addRenderableWidget(slider);
      }
    }
    int y = Math.max(TOP + 14 + 4 * ROW + 8, height - 28);
    addRenderableWidget(Button.builder(Component.translatable(KEY + "reset"), b -> reset())
        .bounds(width / 2 - 154, y, 100, 20).build());
    addRenderableWidget(Button.builder(CommonComponents.GUI_DONE, b -> done()).bounds(width / 2 - 50, y, 100, 20).build());
    addRenderableWidget(Button.builder(CommonComponents.GUI_CANCEL, b -> onClose())
        .bounds(width / 2 + 54, y, 100, 20).build());
  }

  @Override
  public void render(GuiGraphics graphics, int mouseX, int mouseY, float partialTick) {
    // 1.20.2+: Screen.render draws the background first, then the widgets; the labels go on top.
    super.render(graphics, mouseX, mouseY, partialTick);
    graphics.drawCenteredString(font, title, width / 2, 15, 0xFFFFFF);
    int left = width / 2 - columnWidth - 5;
    for (int g = 0; g < GROUPS.length; g++) {
      graphics.drawCenteredString(font, Component.translatable(KEY + "group." + GROUP_KEYS[g]),
          left + g * (columnWidth + 10) + columnWidth / 2, TOP, 0xFFFFFF);
    }
  }

  @Override
  public void onClose() {
    minecraft.setScreen(lastScreen);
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
      return new WorldDimensions(WorldDimensions.withOverworld(dimensions.dimensions(), type, overworld.generator()));
    });
  }

  private final class FieldSlider extends AbstractSliderButton {
    final Field field;

    FieldSlider(Field field, int x, int y, int width) {
      super(x, y, width, 20, Component.empty(), position(field, field.get(settings)));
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
