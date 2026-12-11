package com.github.xandergos.terraindiffusionmc.mc.client;

import com.github.xandergos.terraindiffusionmc.mc.bootstrap.SettingsScreenModel;
import net.minecraft.client.gui.components.AbstractSliderButton;
import net.minecraft.network.chat.Component;

/**
 * One world-settings slider of {@link WorldSettingsScreen}, 1.19-1.19.2: no widget tooltips before 1.19.3 (the screen
 * draws them); the values, labels and keys come from the shared {@link SettingsScreenModel}.
 */
final class SettingsSlider extends AbstractSliderButton implements Runnable {
  private final SettingsScreenModel model;
  final int index;

  SettingsSlider(SettingsScreenModel model, int index, int x, int y, int width) {
    super(x, y, width, 20, Component.empty(), model.position(index));
    this.model = model;
    this.index = index;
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
