package com.github.xandergos.terraindiffusionmc.mc.minecraft;

import com.github.xandergos.terraindiffusionmc.Lifecycle;
import com.github.xandergos.terraindiffusionmc.Logs;
import com.github.xandergos.terraindiffusionmc.pipeline.SpawnSelector;
import com.mojang.brigadier.CommandDispatcher;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Registry;
import net.minecraft.network.chat.ClickEvent;
import net.minecraft.network.chat.Component;
import net.minecraft.network.chat.TextComponent;
import net.minecraft.resources.Identifier;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.storage.ServerLevelData;
import org.slf4j.Logger;

/** (1.17.1: our biome source marks Terrain Diffusion worlds, see TerrainDiffusionGenerator; 1.17.1-1.18.2: TextComponent; 1.18.2-1.19.4: sendSuccess(Component, boolean); setSpawn(BlockPos, angle), ClickEvent(Action, String).) Forwards Minecraft's events (delivered by the mixins of this adapter) to the loader-independent core. */
public final class TerrainDiffusion {
  private static final Logger LOG = Logs.get(TerrainDiffusion.class);
  private static ServerLevel initialized;

  private TerrainDiffusion() {}

  public static Identifier id(String path) {
    return Identifier.fromNamespaceAndPath(Lifecycle.MOD_ID, path);
  }

  private static boolean bootstrapped;

  /**
   * Game bootstrap: registries are being filled; models start loading in the background. Forge 1.17.1 runs
   * Bootstrap.bootStrap's tail more than once, so register once.
   */
  public static synchronized void bootstrap() {
    if (bootstrapped) return;
    bootstrapped = true;
    Registry.register(Registry.BIOME_SOURCE, id("terrain_diffusion"), TerrainDiffusionBiomeSource.CODEC);
    Lifecycle.start();
  }

  public static void serverStarting() {
    initialized = null;
    Lifecycle.serverStarting();
  }

  /** Whether this level generates with Terrain Diffusion (other world types are left alone). */
  public static boolean isTerrainDiffusion(ServerLevel level) {
    return TerrainDiffusionGenerator.isOurs(level.getChunkSource().getGenerator());
  }

  /** Called once the overworld exists (and again harmlessly); loads its saved scale and seed. */
  public static void overworldLoaded(ServerLevel level) {
    if (initialized == level || level.dimension() != Level.OVERWORLD || !isTerrainDiffusion(level)) return;
    initialized = level;
    Lifecycle.overworldLoaded(level.getSeed(), WorldScaleData.settingsFor(level));
  }

  /** Picks a land spawn for new Terrain Diffusion worlds; returns false to leave spawn to vanilla. */
  public static boolean setInitialSpawn(ServerLevel level, ServerLevelData data) {
    if (level.dimension() != Level.OVERWORLD || !isTerrainDiffusion(level)) return false;
    overworldLoaded(level);
    SpawnSelector.Spawn spawn = SpawnSelector.findSpawn();
    data.setSpawn(new BlockPos(spawn.x(), spawn.y(), spawn.z()), 0f);
    return true;
  }

  public static void serverStopping() {
    Lifecycle.serverStopping();
  }

  public static void registerCommands(CommandDispatcher<CommandSourceStack> dispatcher) {
    dispatcher.register(Commands.literal("td-explore").executes(ctx -> {
      try {
        String url = Lifecycle.startExplorer();
        Component link = new TextComponent(url)
            .withStyle(s -> s.withClickEvent(new ClickEvent(ClickEvent.Action.OPEN_URL, url)).withUnderlined(true));
        ctx.getSource().sendSuccess(new TextComponent("Terrain Explorer: ").append(link), false);
      } catch (Exception e) {
        LOG.error("Failed to start terrain explorer", e);
        ctx.getSource().sendFailure(new TextComponent("Failed to start terrain explorer: " + e.getMessage()));
      }
      return 1;
    }));
  }
}
