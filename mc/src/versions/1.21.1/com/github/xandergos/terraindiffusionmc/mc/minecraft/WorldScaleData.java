package com.github.xandergos.terraindiffusionmc.mc.minecraft;

import com.github.xandergos.terraindiffusionmc.world.WorldScaleManager;
import com.github.xandergos.terraindiffusionmc.world.WorldSettings;
import net.minecraft.core.HolderLookup;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.util.datafix.DataFixTypes;
import net.minecraft.world.level.saveddata.SavedData;

/**
 * The world's Terrain Diffusion settings, saved with the world (1.20.5-1.21.4: SavedData.Factory with registries).
 * "settings" holds {@link WorldSettings} as JSON; "scale" is kept alongside for worlds that saved only a scale.
 */
public final class WorldScaleData extends SavedData {
  private static final String NAME = "terrain_diffusion_world_settings";
  private static final SavedData.Factory<WorldScaleData> FACTORY = new SavedData.Factory<>(
      () -> new WorldScaleData(WorldScaleManager.DEFAULT_SCALE, false, ""), (tag, registries) -> load(tag),
      // Vanilla runs the type's data fixer on every load (null fails outside NeoForge); random sequences' has no fixes
      // for our fields.
      DataFixTypes.SAVED_DATA_RANDOM_SEQUENCES);

  private WorldSettings settings;
  private boolean explicit;

  private WorldScaleData(int scale, boolean explicit, String json) {
    this.settings = WorldSettings.fromJson(json).withScale(scale);
    this.explicit = explicit;
  }

  private static WorldScaleData load(CompoundTag tag) {
    return new WorldScaleData(tag.contains("scale") ? tag.getInt("scale") : WorldScaleManager.DEFAULT_SCALE,
        tag.getBoolean("explicit_scale"), tag.getString("settings"));
  }

  @Override
  public CompoundTag save(CompoundTag tag, HolderLookup.Provider registries) {
    tag.putInt("scale", settings.scale());
    tag.putBoolean("explicit_scale", explicit);
    if (explicit) tag.putString("settings", settings.toJson());
    return tag;
  }

  /** This world's settings; a new world takes those chosen at creation, or the config defaults. */
  public static WorldSettings settingsFor(ServerLevel overworld) {
    WorldScaleData data = overworld.getDataStorage().computeIfAbsent(FACTORY, NAME);
    if (!data.explicit) {
      data.settings = WorldSettings.consumeForNewWorld();
      data.explicit = true;
      data.setDirty();
    }
    return data.settings;
  }

  public static int scaleFor(ServerLevel overworld) {
    return settingsFor(overworld).scale();
  }
}
