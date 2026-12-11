package com.github.xandergos.terraindiffusionmc.mc.minecraft;

import com.github.xandergos.terraindiffusionmc.Lifecycle;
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

/** (1.17.1: our biome source marks Terrain Diffusion worlds, see TerrainDiffusionGenerator; 1.17.1-1.18.2: TextComponent; 1.18.2-1.19.4: sendSuccess(Component, boolean); setSpawn(BlockPos, angle), ClickEvent(Action, String).) Forwards Minecraft's events (delivered by the mixins of this adapter) to the loader-independent core ({@link Lifecycle}); bootstrap registers the biome source too, so BootstrapMixin calls it here. */
public final class TerrainDiffusion {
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

  /** Whether this level generates with Terrain Diffusion (other world types are left alone). */
  public static boolean isTerrainDiffusion(ServerLevel level) {
    return TerrainDiffusionGenerator.isOurs(level.getChunkSource().getGenerator());
  }

  /** Called once the overworld exists (and again harmlessly); loads its saved scale and seed. */
  public static void overworldLoaded(ServerLevel level) {
    if (Lifecycle.isLoaded(level) || level.dimension() != Level.OVERWORLD || !isTerrainDiffusion(level)) return;
    Lifecycle.overworldLoaded(level, level.getSeed(), WorldScaleData.settingsFor(level));
  }

  /** Picks a land spawn for new Terrain Diffusion worlds; returns false to leave spawn to vanilla. */
  public static boolean setInitialSpawn(ServerLevel level, ServerLevelData data) {
    if (level.dimension() != Level.OVERWORLD || !isTerrainDiffusion(level)) return false;
    overworldLoaded(level);
    SpawnSelector.Spawn spawn = SpawnSelector.findSpawn();
    data.setSpawn(new BlockPos(spawn.x(), spawn.y(), spawn.z()), spawn.yaw());
    return true;
  }

  public static void registerCommands(CommandDispatcher<CommandSourceStack> dispatcher) {
    dispatcher.register(Commands.literal("td-explore").executes(ctx -> {
      try {
        String url = Lifecycle.startExplorer();
        Component link = new TextComponent(url)
            .withStyle(s -> s.withClickEvent(new ClickEvent(ClickEvent.Action.OPEN_URL, url)).withUnderlined(true));
        ctx.getSource().sendSuccess(new TextComponent(Lifecycle.EXPLORER_REPLY).append(link), false);
      } catch (Exception e) {
        ctx.getSource().sendFailure(new TextComponent(Lifecycle.explorerFailed(e)));
      }
      return 1;
    }));
  }
}
