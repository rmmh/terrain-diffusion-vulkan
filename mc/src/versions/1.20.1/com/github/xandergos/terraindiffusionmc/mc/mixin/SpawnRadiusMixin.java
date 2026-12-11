package com.github.xandergos.terraindiffusionmc.mc.mixin;

import net.minecraft.server.MinecraftServer;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.Constant;
import org.spongepowered.asm.mixin.injection.ModifyConstant;

/**
 * Test-only (1.17.1-1.20.4, before the spawnChunkRadius game rule): {@code -Dterraindiffusion.test.spawnRadius=<n>}
 * makes vanilla's start-region preparation use radius n instead of 11, both for the START ticket and for the
 * ticking-chunk count it waits for ((2 * 11 - 1)^2 = 441). Without the property both constants stay vanilla's.
 */
@Mixin(MinecraftServer.class)
public abstract class SpawnRadiusMixin {
  @ModifyConstant(method = "prepareLevels", constant = @Constant(intValue = 11))
  private int terrainDiffusion$ticketRadius(int vanilla) {
    int radius = terrainDiffusion$testRadius();
    return radius > 0 ? radius : vanilla;
  }

  @ModifyConstant(method = "prepareLevels", constant = @Constant(intValue = 441))
  private int terrainDiffusion$chunkCount(int vanilla) {
    int radius = terrainDiffusion$testRadius();
    return radius > 0 ? (2 * radius - 1) * (2 * radius - 1) : vanilla;
  }

  private static int terrainDiffusion$testRadius() {
    String value = System.getProperty("terraindiffusion.test.spawnRadius");
    if (value == null) return 0;
    try {
      return Math.max(1, Math.min(11, Integer.parseInt(value.trim())));
    } catch (NumberFormatException e) {
      return 0;
    }
  }
}
