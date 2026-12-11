package com.github.xandergos.terraindiffusionmc.mc.bootstrap;

import com.github.xandergos.terraindiffusionmc.Lifecycle;
import com.github.xandergos.terraindiffusionmc.world.WorldSettings;
import com.github.xandergos.terraindiffusionmc.world.WorldSettings.Field;

/**
 * The world settings screen without Minecraft types (shared code): what every release's WorldSettingsScreen shows
 * (translation keys, slider order and groups, slider value to position and back, the two-column layout of the
 * releases whose options list holds only option instances) and the settings being edited. Each release's screen and
 * slider (SettingsSlider) keep only the widget calls.
 *
 * <p>Sliders are numbered in screen order: the terrain group, then the climate group ({@link #groupOf}).
 */
public final class SettingsScreenModel {
  private static final String KEY = Lifecycle.MOD_ID + ".settings.";
  public static final String TITLE = KEY + "title";
  public static final String RESET = KEY + "reset";
  /** Vanilla's "label: value" message, for a slider's label and value. */
  public static final String VALUE = "options.generic_value";
  private static final Field[] FIELDS = {
      Field.SCALE, Field.VERTICAL_EXAGGERATION, Field.CONTINENT_SIZE, Field.OCEAN_COVERAGE, Field.ELEVATION_GUIDANCE,
      Field.CLIMATE_ZONE_SIZE, Field.TEMPERATURE_OFFSET, Field.PRECIPITATION_SCALE, Field.CLIMATE_GUIDANCE};
  private static final String[] GROUPS = {"terrain", "climate"};
  /** Index of each group's first slider. */
  private static final int[] GROUP_START = {0, 5};
  public static final int SLIDERS = FIELDS.length;
  public static final int GROUP_COUNT = GROUPS.length;
  /** Sliders in the longest group. */
  private static final int MAX_ROWS = 5;

  /** Two-column layout: title and group label rows, slider row pitch. */
  public static final int TITLE_Y = 15;
  public static final int LABEL_Y = 40;
  private static final int ROW = 24;
  public static final int WHITE = 0xFFFFFF;

  private WorldSettings settings = WorldSettings.pendingOrDefaults();
  private final Runnable[] views = new Runnable[FIELDS.length];

  public static String groupKey(int group) {
    return KEY + "group." + GROUPS[group];
  }

  /** The group heading shown before slider {@code i}, or null. */
  public static String headingBefore(int i) {
    for (int g = 0; g < GROUP_COUNT; g++) {
      if (GROUP_START[g] == i) return groupKey(g);
    }
    return null;
  }

  /** The group slider {@code i} belongs to. */
  public static int groupOf(int i) {
    int g = 0;
    while (g + 1 < GROUP_COUNT && i >= GROUP_START[g + 1]) g++;
    return g;
  }

  private static int rowOf(int i) {
    return i - GROUP_START[groupOf(i)];
  }

  public static String labelKey(int i) {
    return KEY + FIELDS[i].key();
  }

  public static String tooltipKey(int i) {
    return labelKey(i) + ".tooltip";
  }

  /** The value text for slider {@code i} at {@code position} (0 to 1). */
  public static String valueText(int i, double position) {
    return FIELDS[i].format(value(FIELDS[i], position));
  }

  private static float value(Field field, double position) {
    return field.clamp(field.min + (float) position * (field.max - field.min));
  }

  /** Slider {@code i}'s position (0 to 1) for the current settings. */
  public double position(int i) {
    Field field = FIELDS[i];
    return Math.max(0, Math.min(1, (field.get(settings) - field.min) / (double) (field.max - field.min)));
  }

  /** Slider {@code i} moved to {@code position}. */
  public void set(int i, double position) {
    float wanted = value(FIELDS[i], position);
    WorldSettings before = settings;
    settings = settings.with(FIELDS[i], wanted);
    // One setting can limit another (the scale caps the vertical exaggeration): show any that moved.
    for (int j = 0; j < FIELDS.length; j++) {
      boolean moved = j == i ? FIELDS[j].get(settings) != wanted : FIELDS[j].get(settings) != FIELDS[j].get(before);
      if (moved && views[j] != null) views[j].run();
    }
  }

  /** {@code view} shows slider {@code i}; {@link #show} runs it (replaces an earlier view of the same slider). */
  public void attach(int i, Runnable view) {
    views[i] = view;
  }

  public WorldSettings settings() {
    return settings;
  }

  /** Moves every slider to {@code values} (Reset, the UI test hook). */
  public void show(WorldSettings values) {
    settings = values;
    for (Runnable view : views) {
      if (view != null) view.run();
    }
  }

  public void reset() {
    show(WorldSettings.DEFAULT);
  }

  /**
   * Done: hands the settings to the integrated server ({@link WorldSettings#setPending}) and returns the path (in the
   * mod's namespace) of the dimension type with the world height the chosen scale and exaggeration need.
   */
  public String commit() {
    WorldSettings.setPending(settings);
    return "terrain_diffusion_scale_" + settings.heightTier();
  }

  // --- Two-column layout (1.18.2-1.20.4): Terrain left, Climate right, buttons below.

  public static int columnWidth(int width) {
    return Math.min(200, (width - 30) / 2);
  }

  private static int columnX(int width, int group) {
    int column = columnWidth(width);
    return width / 2 - column - 5 + group * (column + 10);
  }

  public static int sliderX(int width, int i) {
    return columnX(width, groupOf(i));
  }

  public static int sliderY(int i) {
    return LABEL_Y + 14 + rowOf(i) * ROW;
  }

  /** Center of group {@code group}'s label. */
  public static int labelX(int width, int group) {
    return columnX(width, group) + columnWidth(width) / 2;
  }

  /** Left edge of button {@code b} (0 Reset, 1 Done, 2 Cancel; 100 wide, 4 apart). */
  public static int buttonX(int width, int b) {
    return width / 2 - 154 + b * 104;
  }

  public static int buttonY(int height) {
    return Math.max(LABEL_Y + 14 + MAX_ROWS * ROW + 8, height - 28);
  }
}
