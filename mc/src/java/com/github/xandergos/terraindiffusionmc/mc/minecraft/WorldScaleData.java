package com.github.xandergos.terraindiffusionmc.mc.minecraft;

import com.github.xandergos.terraindiffusionmc.world.WorldScaleManager;
import com.github.xandergos.terraindiffusionmc.world.WorldScaleSelectionState;
import com.mojang.serialization.Codec;
import com.mojang.serialization.codecs.RecordCodecBuilder;
import net.minecraft.resources.Identifier;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.saveddata.SavedData;
import net.minecraft.world.level.saveddata.SavedDataType;

/** The world scale, saved with the world. */
public final class WorldScaleData extends SavedData {
  private static final Codec<WorldScaleData> CODEC = RecordCodecBuilder.create(i -> i.group(
          Codec.INT.optionalFieldOf("scale", WorldScaleManager.DEFAULT_SCALE).forGetter(d -> d.scale),
          Codec.BOOL.optionalFieldOf("explicit_scale", false).forGetter(d -> d.explicit))
      .apply(i, WorldScaleData::new));
  private static final SavedDataType<WorldScaleData> TYPE = new SavedDataType<>(
      Identifier.withDefaultNamespace("terrain_diffusion_world_settings"),
      () -> new WorldScaleData(WorldScaleManager.DEFAULT_SCALE, false), CODEC, null);

  private int scale;
  private boolean explicit;

  private WorldScaleData(int scale, boolean explicit) {
    this.scale = WorldScaleManager.clampScale(scale);
    this.explicit = explicit;
  }

  /** This world's scale; a new world takes the scale chosen at creation, or the default. */
  public static int scaleFor(ServerLevel overworld) {
    WorldScaleData data = overworld.getDataStorage().computeIfAbsent(TYPE);
    if (!data.explicit) {
      Integer pending = WorldScaleSelectionState.consumePendingScale();
      data.scale = WorldScaleManager.clampScale(pending != null ? pending : WorldScaleManager.DEFAULT_SCALE);
      data.explicit = true;
      data.setDirty();
    }
    return data.scale;
  }
}
