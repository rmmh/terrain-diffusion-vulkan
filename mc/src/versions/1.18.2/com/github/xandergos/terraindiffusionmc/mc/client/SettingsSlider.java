package com.github.xandergos.terraindiffusionmc.mc.client;

import com.github.xandergos.terraindiffusionmc.mc.bootstrap.SettingsScreenModel;
import net.minecraft.client.gui.components.AbstractSliderButton;
import net.minecraft.network.chat.TextComponent;
import net.minecraft.network.chat.TranslatableComponent;

/**
 * One world-settings slider of {@link WorldSettingsScreen}, 1.18.2: TextComponent, no widget tooltips (the screen draws
 * them); the values, labels and keys come from the shared {@link SettingsScreenModel}.
 */
final class SettingsSlider extends AbstractSliderButton implements Runnable {
  private final SettingsScreenModel model;
  final int index;

  SettingsSlider(SettingsScreenModel model, int index, int x, int y, int width) {
    super(x, y, width, 20, TextComponent.EMPTY, model.position(index));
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
    setMessage(new TranslatableComponent(SettingsScreenModel.VALUE,
        new TranslatableComponent(SettingsScreenModel.labelKey(index)), new TextComponent(SettingsScreenModel.valueText(index, value))));
  }

  @Override
  protected void applyValue() {
    model.set(index, value);
  }
}
