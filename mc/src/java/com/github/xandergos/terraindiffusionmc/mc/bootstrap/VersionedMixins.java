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
 * is linked. Reads the running release from the game's version.json; adapters.json is written by mc/build.py, the
 * Loom builds (mc/loom) and the universal jar (mc/universal.py).
 *
 * <p>adapters.json maps a release to one adapter, or to several when the release's game differs per loader: before
 * 26.x, Fabric and Quilt run intermediary names, Forge SRG names (Mojang names from 1.20.6) and NeoForge Mojang
 * names. Each such adapter carries the {@code loader} it was built for (and its {@code mapping}); the one for the
 * running loader is chosen. An adapter without a {@code loader} (26.x: unobfuscated everywhere) serves every loader.
 * Several releases may map to the same adapter (a sibling release the adapter runs on unchanged, e.g. 1.20 on
 * 1.20.1's).
 */
public final class VersionedMixins implements IMixinConfigPlugin {
  private JsonObject adapters;
  private String minecraft;
  private JsonObject adapter;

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
      String running = runtimeLoader(loader);
      JsonElement candidates = adapters.get(minecraft);
      for (JsonElement candidate : candidates.isJsonArray() ? candidates.getAsJsonArray() : single(candidates)) {
        JsonObject a = candidate.getAsJsonObject();
        if (!a.has("loader") || a.get("loader").getAsString().equals(running)) {
          adapter = a;
          break;
        }
      }
      if (adapter == null) {
        throw new IllegalStateException("Terrain Diffusion has no adapter for Minecraft " + minecraft + " on "
            + running + "; it has: " + candidates);
      }
      // Shared code (PackFiles) finds this adapter's data through it; a system property is visible to every class
      // loader, unlike a static field of this plugin.
      System.setProperty(PackFiles.ADAPTER_PROPERTY, adapter.get("namespace").getAsString());
      System.out.println("TERRAIN_DIFFUSION_ADAPTER minecraft=" + minecraft + " namespace="
          + adapter.get("namespace").getAsString());
    } catch (IOException e) {
      throw new IllegalStateException("Cannot select Terrain Diffusion's Minecraft adapter", e);
    }
  }

  private static com.google.gson.JsonArray single(JsonElement element) {
    com.google.gson.JsonArray array = new com.google.gson.JsonArray();
    array.add(element);
    return array;
  }

  /**
   * The running loader family: "fabric" (Fabric and Quilt: intermediary names), "neoforge" (Mojang names) or "forge"
   * (SRG names before 1.20.6, Mojang names since). Only consulted for releases with per-loader adapters (before
   * 26.x), whose adapters.json entries carry the {@code loader} they were built for (and its {@code mapping}). Fabric
   * is checked first: Quilt provides the same API, and a Forge or NeoForge class on a Fabric classpath (a library)
   * must not win.
   */
  private static String runtimeLoader(ClassLoader loader) {
    if (present(loader, "net.fabricmc.loader.api.FabricLoader")
        || present(loader, "org.quiltmc.loader.api.QuiltLoader")) {
      return "fabric";
    }
    if (present(loader, "net.neoforged.fml.common.Mod") || present(loader, "net.neoforged.fml.loading.FMLLoader")) {
      return "neoforge";
    }
    if (present(loader, "net.minecraftforge.fml.common.Mod")
        || present(loader, "net.minecraftforge.fml.loading.FMLLoader")) {
      return "forge";
    }
    return "unknown";
  }

  private static boolean present(ClassLoader loader, String name) {
    for (ClassLoader l : new ClassLoader[] {loader, Thread.currentThread().getContextClassLoader()}) {
      if (l == null) continue;
      if (l.getResource(name.replace('.', '/') + ".class") != null) return true;
      try {
        Class.forName(name, false, l);
        return true;
      } catch (ClassNotFoundException | LinkageError ignored) {
        // Not this loader.
      }
    }
    return false;
  }

  @Override
  public List<String> getMixins() {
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
