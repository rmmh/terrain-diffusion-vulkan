package com.github.xandergos.terraindiffusionmc.mc.minecraft;

import com.github.xandergos.terraindiffusionmc.Lifecycle;
import com.github.xandergos.terraindiffusionmc.pipeline.SpawnSelector;
import com.mojang.brigadier.CommandDispatcher;
import java.net.URI;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Registry;
import net.minecraft.network.chat.ClickEvent;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.Identifier;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.storage.LevelData;
import net.minecraft.world.level.storage.ServerLevelData;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/** Forwards Minecraft's events (delivered by the mixins of this adapter) to the loader-independent core. */
public final class TerrainDiffusion {
  private static final Logger LOG = LoggerFactory.getLogger(TerrainDiffusion.class);
  private static ServerLevel initialized;

  private TerrainDiffusion() {}

  public static Identifier id(String path) {
    return Identifier.fromNamespaceAndPath(Lifecycle.MOD_ID, path);
  }

  /** Game bootstrap: registries are being filled; models start loading in the background. */
  public static void bootstrap() {
    Lifecycle.start();
  }

  public static <T> void registerDensityFunction(Registry<T> registry, T codec) {
    Registry.register(registry, id("terrain_diffusion"), codec);
  }

  public static void serverStarting() {
    initialized = null;
    Lifecycle.serverStarting();
  }

  /** Whether this level generates with Terrain Diffusion's noise settings (other world types are left alone). */
  public static boolean isTerrainDiffusion(ServerLevel level) {
    return level.getChunkSource().getGenerator() instanceof NoiseBasedChunkGenerator generator
        && generator.generatorSettings().is(id("terrain_diffusion"));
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
    data.setSpawn(LevelData.RespawnData.of(Level.OVERWORLD, new BlockPos(spawn.x(), spawn.y(), spawn.z()), 0f, 0f));
    return true;
  }

  public static void serverStopping() {
    Lifecycle.serverStopping();
  }

  public static void registerCommands(CommandDispatcher<CommandSourceStack> dispatcher) {
    dispatcher.register(Commands.literal("td-explore").executes(ctx -> {
      try {
        String url = Lifecycle.startExplorer();
        Component link = Component.literal(url)
            .withStyle(s -> s.withClickEvent(new ClickEvent.OpenUrl(URI.create(url))).withUnderlined(true));
        ctx.getSource().sendSuccess(() -> Component.literal("Terrain Explorer: ").append(link), false);
      } catch (Exception e) {
        LOG.error("Failed to start terrain explorer", e);
        ctx.getSource().sendFailure(Component.literal("Failed to start terrain explorer: " + e.getMessage()));
      }
      return 1;
    }));
  }
}
