package com.github.xandergos.terraindiffusionmc.mc.bootstrap;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Enumeration;
import java.util.List;
import java.util.Set;
import org.objectweb.asm.tree.ClassNode;
import org.spongepowered.asm.mixin.MixinEnvironment;
import org.spongepowered.asm.mixin.extensibility.IMixinConfigPlugin;
import org.spongepowered.asm.mixin.extensibility.IMixinInfo;

/**
 * Chooses exactly one Minecraft adapter (this release's mixins and classes) before any version-specific game class
 * is linked. Reads the running release from the game's version.json; adapters.json is written by mc/build.py.
 */
public final class VersionedMixins implements IMixinConfigPlugin {
  private JsonObject adapters;
  private String minecraft;

  @Override
  public void onLoad(String mixinPackage) {
    ClassLoader loader = VersionedMixins.class.getClassLoader();
    try (InputStream in = loader.getResourceAsStream("terrain-diffusion-mc/adapters.json")) {
      if (in == null) throw new IOException("missing terrain-diffusion-mc/adapters.json");
      adapters = new JsonParser().parse(new InputStreamReader(in, StandardCharsets.UTF_8)).getAsJsonObject();
      Enumeration<java.net.URL> resources = loader.getResources("version.json");
      while (resources.hasMoreElements()) {
        try (InputStream version = resources.nextElement().openStream()) {
          JsonObject metadata =
              new JsonParser().parse(new InputStreamReader(version, StandardCharsets.UTF_8)).getAsJsonObject();
          if (!metadata.has("id") || !metadata.has("world_version")) continue;
          minecraft = metadata.get("id").getAsString();
          break;
        }
      }
      if (minecraft == null || !adapters.has(minecraft)) {
        throw new IllegalStateException("Terrain Diffusion has no adapter for Minecraft " + minecraft
            + "; supported releases: " + adapters.entrySet().stream().map(java.util.Map.Entry::getKey).toList());
      }
      System.out.println("TERRAIN_DIFFUSION_ADAPTER minecraft=" + minecraft + " namespace="
          + adapters.getAsJsonObject(minecraft).get("namespace").getAsString());
    } catch (IOException e) {
      throw new IllegalStateException("Cannot select Terrain Diffusion's Minecraft adapter", e);
    }
  }

  @Override
  public List<String> getMixins() {
    JsonObject adapter = adapters.getAsJsonObject(minecraft);
    String prefix = adapter.get("namespace").getAsString() + ".";
    List<String> names = new ArrayList<>();
    for (JsonElement name : adapter.getAsJsonArray("mixins")) names.add(prefix + name.getAsString());
    // Client-only mixins (world-creation screen): never on a dedicated server, whose jar has no client classes.
    if (adapter.has("client") && isClient()) {
      for (JsonElement name : adapter.getAsJsonArray("client")) names.add(prefix + name.getAsString());
      System.out.println("TERRAIN_DIFFUSION_CLIENT_MIXINS " + adapter.getAsJsonArray("client").size());
    }
    return names;
  }

  private static boolean isClient() {
    MixinEnvironment.Side side = MixinEnvironment.getCurrentEnvironment().getSide();
    if (side != MixinEnvironment.Side.UNKNOWN) return side == MixinEnvironment.Side.CLIENT;
    return VersionedMixins.class.getClassLoader().getResource("net/minecraft/client/Minecraft.class") != null;
  }

  @Override
  public String getRefMapperConfig() {
    return null;
  }

  @Override
  public boolean shouldApplyMixin(String target, String mixin) {
    return true;
  }

  @Override
  public void acceptTargets(Set<String> own, Set<String> others) {}

  @Override
  public void preApply(String target, ClassNode node, String mixin, IMixinInfo info) {}

  @Override
  public void postApply(String target, ClassNode node, String mixin, IMixinInfo info) {}
}
