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
import net.minecraft.resources.ResourceKey;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.storage.ServerLevelData;

/**
 * (1.18.2: TextComponent, NoiseBasedChunkGenerator.stable; 1.18.2-1.19.4: sendSuccess(Component, boolean); setSpawn(BlockPos, angle), ClickEvent(Action, String).)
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

  public static final ResourceKey<NoiseGeneratorSettings> SETTINGS =
      ResourceKey.create(Registry.NOISE_GENERATOR_SETTINGS_REGISTRY, id("terrain_diffusion"));

  /** Whether this level generates with Terrain Diffusion's noise settings (other world types are left alone). */
  public static boolean isTerrainDiffusion(ServerLevel level) {
    return level.getChunkSource().getGenerator() instanceof NoiseBasedChunkGenerator generator
        && generator.stable(level.getSeed(), SETTINGS);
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
