package com.github.xandergos.terraindiffusionmc.mc.client;

import com.github.xandergos.terraindiffusionmc.mc.bootstrap.SettingsScreenModel;
import net.minecraft.client.gui.components.AbstractSliderButton;
import net.minecraft.client.gui.components.Tooltip;
import net.minecraft.network.chat.Component;

/**
 * One world-settings slider (with tooltip) of {@link WorldSettingsScreen}; the values, labels and keys come from the
 * shared {@link SettingsScreenModel}. A class of its own, so releases with the same slider API share it.
 */
final class SettingsSlider extends AbstractSliderButton implements Runnable {
  private final SettingsScreenModel model;
  final int index;

  SettingsSlider(SettingsScreenModel model, int index, int x, int y, int width) {
    super(x, y, width, 20, Component.empty(), model.position(index));
    this.model = model;
    this.index = index;
    setTooltip(Tooltip.create(Component.translatable(SettingsScreenModel.tooltipKey(index))));
    model.attach(index, this);
    updateMessage();
  }

  /** Shows the model's value (after Reset or the UI test hook). */
  @Override
  public void run() {
    value = model.position(index);
    updateMessage();
  }

  @Override
  protected void updateMessage() {
    setMessage(Component.translatable(SettingsScreenModel.VALUE, Component.translatable(SettingsScreenModel.labelKey(index)),
        Component.literal(SettingsScreenModel.valueText(index, value))));
  }

  @Override
  protected void applyValue() {
    model.set(index, value);
  }
}
