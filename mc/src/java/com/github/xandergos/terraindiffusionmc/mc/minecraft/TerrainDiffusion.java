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

/**
 * Forwards Minecraft's events (delivered by the mixins of this adapter) to the loader-independent core
 * ({@link Lifecycle}, which also makes the decisions that need no Minecraft types). Events with nothing
 * release-specific (bootstrap, server start and stop) go to {@link Lifecycle} directly from the mixins.
 */
public final class TerrainDiffusion {
  private TerrainDiffusion() {}

  public static Identifier id(String path) {
    return Identifier.fromNamespaceAndPath(Lifecycle.MOD_ID, path);
  }

  public static <T> void registerDensityFunction(Registry<T> registry, T codec) {
    Registry.register(registry, id("terrain_diffusion"), codec);
  }

  /** Whether this level generates with Terrain Diffusion's noise settings (other world types are left alone). */
  public static boolean isTerrainDiffusion(ServerLevel level) {
    return level.getChunkSource().getGenerator() instanceof NoiseBasedChunkGenerator generator
        && generator.generatorSettings().is(id("terrain_diffusion"));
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
    data.setSpawn(LevelData.RespawnData.of(Level.OVERWORLD, new BlockPos(spawn.x(), spawn.y(), spawn.z()), spawn.yaw(), 0f));
    return true;
  }

  public static void registerCommands(CommandDispatcher<CommandSourceStack> dispatcher) {
    dispatcher.register(Commands.literal("td-explore").executes(ctx -> {
      try {
        String url = Lifecycle.startExplorer();
        Component link = Component.literal(url)
            .withStyle(s -> s.withClickEvent(new ClickEvent.OpenUrl(URI.create(url))).withUnderlined(true));
        ctx.getSource().sendSuccess(() -> Component.literal(Lifecycle.EXPLORER_REPLY).append(link), false);
      } catch (Exception e) {
        ctx.getSource().sendFailure(Component.literal(Lifecycle.explorerFailed(e)));
      }
      return 1;
    }));
  }
}
