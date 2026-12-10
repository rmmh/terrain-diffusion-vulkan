package com.github.xandergos.terraindiffusionmc.client;

import com.github.xandergos.terraindiffusionmc.world.WorldScaleManager;
import com.github.xandergos.terraindiffusionmc.world.WorldScaleSelectionState;
import java.util.HashMap;
import java.util.Map;
import net.minecraft.ChatFormatting;
import net.minecraft.client.gui.components.Button;
import net.minecraft.client.gui.components.EditBox;
import net.minecraft.client.gui.components.StringWidget;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.screens.worldselection.CreateWorldScreen;
import net.minecraft.core.Holder;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.registries.Registries;
import net.minecraft.network.chat.CommonComponents;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.Identifier;
import net.minecraft.resources.ResourceKey;
import net.minecraft.world.level.dimension.DimensionType;
import net.minecraft.world.level.dimension.LevelStem;
import net.minecraft.world.level.levelgen.WorldDimensions;

/** World creation settings screen for choosing the initial terrain scale of a world (Mojang names, 1.21.11). */
public final class WorldScaleSettingsScreen extends Screen {
  private static final String MOD_ID = "terrain-diffusion-mc";
  private static final int FIELD_WIDTH = 80;
  private static final int BUTTON_WIDTH = 80;
  private static final int HEIGHT = 20;
  private static final Component LABEL = Component.literal("World Scale");
  private static final Component DESCRIPTION = Component.literal("Enter an integer value (1-6)");
  private static final Component ERROR =
      Component.literal("Scale must be an integer between 1 and 6").withStyle(ChatFormatting.RED);

  private final Screen parent;
  private EditBox scaleField;
  private StringWidget validation;

  public WorldScaleSettingsScreen(Screen parent) {
    super(Component.translatable("terrain-diffusion-mc.world_settings.title"));
    this.parent = parent;
  }

  @Override
  protected void init() {
    int centerX = this.width / 2;
    int centerY = this.height / 2;
    addCentered(this.title, centerX, 20, 0xFFFFFF);
    addCentered(DESCRIPTION, centerX, centerY - 34, 0xAAAAAA);
    addCentered(LABEL, centerX, centerY - 22, 0xFFFFFF);

    scaleField = new EditBox(this.font, centerX - FIELD_WIDTH / 2, centerY - 10, FIELD_WIDTH, HEIGHT, LABEL);
    scaleField.setValue(String.valueOf(WorldScaleSelectionState.getPendingScaleOrDefault()));
    scaleField.setResponder(value -> validation.setMessage(Component.empty()));
    this.addRenderableWidget(scaleField);
    this.setInitialFocus(scaleField);

    this.addRenderableWidget(Button.builder(CommonComponents.GUI_DONE, b -> onDone())
        .bounds(centerX - BUTTON_WIDTH - 5, centerY + 20, BUTTON_WIDTH, HEIGHT).build());
    this.addRenderableWidget(Button.builder(CommonComponents.GUI_CANCEL, b -> onClose())
        .bounds(centerX + 5, centerY + 20, BUTTON_WIDTH, HEIGHT).build());

    validation = new StringWidget(0, centerY + 46, this.width, 9, Component.empty(), this.font);
    this.addRenderableWidget(validation);
  }

  private void addCentered(Component text, int centerX, int y, int color) {
    int width = this.font.width(text);
    Component colored = text.copy().withStyle(style -> style.withColor(color));
    this.addRenderableWidget(new StringWidget(centerX - width / 2, y, width, 9, colored, this.font));
  }

  @Override
  public void onClose() {
    if (this.minecraft != null) this.minecraft.setScreen(parent);
  }

  /** Parses and validates the chosen scale, then stores it for the world about to be created. */
  private void onDone() {
    int scale;
    try {
      scale = Integer.parseInt(scaleField.getValue().trim());
    } catch (NumberFormatException e) {
      validation.setMessage(ERROR);
      return;
    }
    if (scale < 1 || scale > WorldScaleManager.MAX_SCALE) {
      validation.setMessage(ERROR);
      return;
    }
    applyWorldHeight(scale);
    WorldScaleSelectionState.setPendingScale(scale);
    onClose();
  }

  /** Switches the overworld to the pre-registered dimension type (world height) for the chosen scale. */
  private void applyWorldHeight(int scale) {
    if (!(parent instanceof CreateWorldScreen screen)) return;
    screen.getUiState().updateDimensions((registries, dimensions) -> {
      WorldDimensions updated = withDimensionType(
          registries.lookupOrThrow(Registries.DIMENSION_TYPE), dimensions, scale);
      return updated == null ? dimensions : updated;
    });
  }

  private static WorldDimensions withDimensionType(HolderLookup<DimensionType> types, WorldDimensions dimensions, int scale) {
    LevelStem overworld = dimensions.get(LevelStem.OVERWORLD).orElse(null);
    if (overworld == null) return null;
    ResourceKey<DimensionType> key = ResourceKey.create(Registries.DIMENSION_TYPE,
        Identifier.fromNamespaceAndPath(MOD_ID, "terrain_diffusion_scale_" + scale));
    Holder<DimensionType> type = types.get(key).orElse(null);
    if (type == null) return null;
    Map<ResourceKey<LevelStem>, LevelStem> map = new HashMap<>(dimensions.dimensions());
    map.put(LevelStem.OVERWORLD, new LevelStem(type, overworld.generator()));
    return new WorldDimensions(map);
  }
}
