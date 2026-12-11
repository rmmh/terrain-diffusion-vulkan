package com.github.xandergos.terraindiffusionmc.mc.client;

import com.github.xandergos.terraindiffusionmc.world.WorldSettings;
import com.github.xandergos.terraindiffusionmc.world.WorldSettings.Field;
import com.mojang.blaze3d.vertex.PoseStack;
import java.util.ArrayList;
import java.util.List;
import net.minecraft.client.gui.components.AbstractSliderButton;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.screens.Screen;
import com.github.xandergos.terraindiffusionmc.mc.mixin.client.WorldGenSettingsComponentAccess;
import net.minecraft.client.gui.screens.worldselection.CreateWorldScreen;
import net.minecraft.core.Holder;
import net.minecraft.core.Registry;
import net.minecraft.resources.ResourceKey;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.world.level.dimension.DimensionType;
import net.minecraft.world.level.levelgen.WorldGenSettings;
import net.minecraft.world.level.levelgen.presets.WorldPreset;
import net.minecraft.network.chat.CommonComponents;
import net.minecraft.network.chat.Component;

/**
 * The Terrain Diffusion preset's "Customize" screen, 1.19-1.19.2 (pre-1.19.3 widgets: Button constructor, no
 * Tooltip; Create World settings in WorldGenSettingsComponent): the same sliders, groups, buttons and behaviour as the
 * newer releases, in two columns (Terrain, Climate) as on 1.19.4-1.20.1. Done hands the choice to the integrated
 * server ({@link WorldSettings#setPending}) and switches the overworld to the scale's dimension type (world height).
 */
public final class WorldSettingsScreen extends Screen {
  public static final String MOD_ID = "terrain-diffusion-mc";
  /** The Terrain Diffusion world preset (data driven since 1.19). */
  public static final ResourceKey<WorldPreset> PRESET = ResourceKey.create(Registry.WORLD_PRESET_REGISTRY,
      new ResourceLocation(MOD_ID, "terrain_diffusion"));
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
    addRenderableWidget(new Button(width / 2 - 154, y, 100, 20, Component.translatable(KEY + "reset"), b -> reset()));
    addRenderableWidget(new Button(width / 2 - 50, y, 100, 20, CommonComponents.GUI_DONE, b -> done()));
    addRenderableWidget(new Button(width / 2 + 54, y, 100, 20, CommonComponents.GUI_CANCEL, b -> onClose()));
  }

  @Override
  public void render(PoseStack pose, int mouseX, int mouseY, float partialTick) {
    renderBackground(pose);
    drawCenteredString(pose, font, title, width / 2, 15, 0xFFFFFF);
    int left = width / 2 - columnWidth - 5;
    for (int g = 0; g < GROUPS.length; g++) {
      drawCenteredString(pose, font, Component.translatable(KEY + "group." + GROUP_KEYS[g]),
          left + g * (columnWidth + 10) + columnWidth / 2, TOP, 0xFFFFFF);
    }
    super.render(pose, mouseX, mouseY, partialTick);
    for (FieldSlider slider : sliders) {
      if (slider.isMouseOver(mouseX, mouseY)) {
        renderTooltip(pose, font.split(Component.translatable(KEY + slider.field.key() + ".tooltip"), 200),
            mouseX, mouseY);
      }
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
    ResourceKey<DimensionType> key = ResourceKey.create(Registry.DIMENSION_TYPE_REGISTRY,
        new ResourceLocation(MOD_ID, "terrain_diffusion_scale_" + scale));
    ((WorldGenSettingsComponentAccess) screen.worldGenSettingsComponent).terrainDiffusion$update(
        (registries, settings) -> {
          Holder<DimensionType> type = registries.registryOrThrow(Registry.DIMENSION_TYPE_REGISTRY).getHolder(key)
              .orElse(null);
          if (type == null) return settings;
          return new WorldGenSettings(settings.seed(), settings.generateStructures(), settings.generateBonusChest(),
              WorldGenSettings.withOverworld(settings.dimensions(), type, settings.overworld()));
        });
  }

  private final class FieldSlider extends AbstractSliderButton {
    final Field field;

    FieldSlider(Field field, int x, int y, int width) {
      super(x, y, width, 20, Component.empty(), position(field, field.get(settings)));
      this.field = field;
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
