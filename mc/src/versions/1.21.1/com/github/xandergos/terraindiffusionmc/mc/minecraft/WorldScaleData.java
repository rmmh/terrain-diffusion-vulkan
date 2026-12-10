package com.github.xandergos.terraindiffusionmc.mc.minecraft;

import com.github.xandergos.terraindiffusionmc.world.WorldScaleManager;
import com.github.xandergos.terraindiffusionmc.world.WorldScaleSelectionState;
import net.minecraft.core.HolderLookup;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.saveddata.SavedData;

/** The world scale, saved with the world (1.20.5-1.21.4: SavedData.Factory with registries). */
public final class WorldScaleData extends SavedData {
  private static final String NAME = "terrain_diffusion_world_settings";
  private static final SavedData.Factory<WorldScaleData> FACTORY = new SavedData.Factory<>(
      () -> new WorldScaleData(WorldScaleManager.DEFAULT_SCALE, false), (tag, registries) -> load(tag), null);

  private int scale;
  private boolean explicit;

  private WorldScaleData(int scale, boolean explicit) {
    this.scale = WorldScaleManager.clampScale(scale);
    this.explicit = explicit;
  }

  private static WorldScaleData load(CompoundTag tag) {
    return new WorldScaleData(tag.contains("scale") ? tag.getInt("scale") : WorldScaleManager.DEFAULT_SCALE,
        tag.getBoolean("explicit_scale"));
  }

  @Override
  public CompoundTag save(CompoundTag tag, HolderLookup.Provider registries) {
    tag.putInt("scale", scale);
    tag.putBoolean("explicit_scale", explicit);
    return tag;
  }

  /** This world's scale; a new world takes the scale chosen at creation, or the default. */
  public static int scaleFor(ServerLevel overworld) {
    WorldScaleData data = overworld.getDataStorage().computeIfAbsent(FACTORY, NAME);
    if (!data.explicit) {
      Integer pending = WorldScaleSelectionState.consumePendingScale();
      data.scale = WorldScaleManager.clampScale(pending != null ? pending : WorldScaleManager.DEFAULT_SCALE);
      data.explicit = true;
      data.setDirty();
    }
    return data.scale;
  }
}
