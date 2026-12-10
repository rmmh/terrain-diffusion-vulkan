package com.github.xandergos.terraindiffusionmc.mc.minecraft;

import com.github.xandergos.terraindiffusionmc.world.WorldScaleManager;
import com.github.xandergos.terraindiffusionmc.world.WorldSettings;
import com.mojang.serialization.Codec;
import com.mojang.serialization.codecs.RecordCodecBuilder;
import net.minecraft.resources.Identifier;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.util.datafix.DataFixTypes;
import net.minecraft.world.level.saveddata.SavedData;
import net.minecraft.world.level.saveddata.SavedDataType;

/**
 * The world's Terrain Diffusion settings, saved with the world. "settings" holds {@link WorldSettings} as JSON;
 * "scale" is kept alongside for worlds and versions that saved only a scale.
 */
public final class WorldScaleData extends SavedData {
  private static final Codec<WorldScaleData> CODEC = RecordCodecBuilder.create(i -> i.group(
          Codec.INT.optionalFieldOf("scale", WorldScaleManager.DEFAULT_SCALE).forGetter(d -> d.settings.scale()),
          Codec.BOOL.optionalFieldOf("explicit_scale", false).forGetter(d -> d.explicit),
          Codec.STRING.optionalFieldOf("settings", "").forGetter(d -> d.explicit ? d.settings.toJson() : ""))
      .apply(i, WorldScaleData::new));
  private static final SavedDataType<WorldScaleData> TYPE = new SavedDataType<>(
      Identifier.withDefaultNamespace("terrain_diffusion_world_settings"),
      () -> new WorldScaleData(WorldScaleManager.DEFAULT_SCALE, false, ""), CODEC,
      // Loading requires a data-fixer type (null fails, so saved settings were lost on restart); this one's fixes
      // don't touch our fields.
      DataFixTypes.SAVED_DATA_RANDOM_SEQUENCES);

  private WorldSettings settings;
  private boolean explicit;

  private WorldScaleData(int scale, boolean explicit, String json) {
    this.settings = WorldSettings.fromJson(json).withScale(scale);
    this.explicit = explicit;
  }

  /** This world's settings; a new world takes those chosen at creation, or the config defaults. */
  public static WorldSettings settingsFor(ServerLevel overworld) {
    WorldScaleData data = overworld.getDataStorage().computeIfAbsent(TYPE);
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
