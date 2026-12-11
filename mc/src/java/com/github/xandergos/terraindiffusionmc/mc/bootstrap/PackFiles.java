package com.github.xandergos.terraindiffusionmc.mc.bootstrap;

import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.ByteArrayInputStream;
import java.io.Reader;

import java.io.BufferedReader;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;

/**
 * The files of the running adapter's built-in data pack: shared code (no Minecraft types), so every release's ModPack
 * and the 1.17.1 biome table use one copy, and identical ModPacks can be shared between releases.
 *
 * <p>{@code terrain-diffusion-mc/packs/<adapter>/index.txt} lists the pack's files, one per line. A plain line is a
 * file stored under the adapter's directory; a line {@code path<TAB>stored} names a file stored once at
 * {@code terrain-diffusion-mc/packs/<stored>}, shared with other releases (the universal jar deduplicates them).
 * Root files (pack.mcmeta) are not indexed and live under the adapter's directory. The adapter is the one
 * {@link VersionedMixins} selected for the running game and loader.
 *
 * <p>Also the pack's release-independent logic (names, namespaces, listing, adding it to a pack repository's sources),
 * so each release's ModPack keeps only the Minecraft calls.
 */
public final class PackFiles {
  /** System property naming the selected adapter's namespace, set by {@link VersionedMixins}. */
  public static final String ADAPTER_PROPERTY = "terraindiffusion.adapter";
  private static final String PACKS = "/terrain-diffusion-mc/packs/";
  private static final String ROOT = PACKS + adapter() + "/";
  /** Pack path to jar resource path, in index order. */
  private static final Map<String, String> INDEX = read();
  /** The pack's id. */
  public static final String NAME = "terrain-diffusion-mc:worldgen";
  /** The pack's title. */
  public static final String TITLE = "Terrain Diffusion";
  /** Namespaces below data/ (from "data/<namespace>/..."). */
  private static final Set<String> NAMESPACES = namespaces();

  private PackFiles() {
  }

  /** Whether the pack has this file: an indexed data file, or a root file such as pack.mcmeta. */
  public static boolean has(String path) {
    return INDEX.containsKey(path) || PackFiles.class.getResource(ROOT + path) != null;
  }

  public static InputStream open(String path) throws IOException {
    String stored = INDEX.getOrDefault(path, ROOT + path);
    InputStream in = PackFiles.class.getResourceAsStream(stored);
    if (in == null) throw new FileNotFoundException(stored);
    return path.equals(WORLD_PRESET) ? scaledPreset(in) : in;
  }

  /** Our world preset; a new world's overworld gets its dimension type (world height) from it. */
  private static final String WORLD_PRESET = "data/terrain-diffusion-mc/worldgen/world_preset/terrain_diffusion.json";

  /**
   * The world preset with the overworld's dimension type for the configured new-world scale (world.scale), so a
   * world created without the settings screen (dedicated servers, or Create World without Customize) is as tall as
   * its terrain. The screen replaces the type itself. A world saves its dimension type, so this only affects new ones.
   */
  private static InputStream scaledPreset(InputStream in) throws IOException {
    JsonObject preset;
    try (Reader r = new InputStreamReader(in, StandardCharsets.UTF_8)) {
      preset = new JsonParser().parse(r).getAsJsonObject(); // not parseReader: Minecraft 1.17.1 ships gson 2.8.0
    }
    int scale = TerrainDiffusionConfig.newWorldSettings().heightTier();
    preset.getAsJsonObject("dimensions").getAsJsonObject("minecraft:overworld")
        .addProperty("type", "terrain-diffusion-mc:terrain_diffusion_scale_" + scale);
    return new ByteArrayInputStream(preset.toString().getBytes(StandardCharsets.UTF_8));
  }

  /** Namespaces with data files ("data/<namespace>/..."). */
  public static Set<String> dataNamespaces() {
    return NAMESPACES;
  }

  /** Pack path of data file {@code path} in {@code namespace}. */
  public static String data(String namespace, String path) {
    return "data/" + namespace + "/" + path;
  }

  /** Whether the pack has data file {@code path} in {@code namespace}. */
  public static boolean hasData(String namespace, String path) {
    return INDEX.containsKey(data(namespace, path));
  }

  /**
   * The data files of {@code namespace} below directory {@code prefix}, as paths relative to the namespace, in index
   * order. {@code prefix} names a directory: "worldgen/noise" does not match "worldgen/noise_settings/...".
   */
  public static List<String> list(String namespace, String prefix) {
    String dir = data(namespace, "");
    String start = dir + prefix + (prefix.isEmpty() || prefix.endsWith("/") ? "" : "/");
    List<String> out = new ArrayList<>();
    for (String f : INDEX.keySet()) {
      if (f.startsWith(start)) out.add(f.substring(dir.length()));
    }
    return out;
  }

  /** The pack, checked: Minecraft returns null for a pack it cannot read. */
  public static <T> T loaded(T pack) {
    if (pack == null) throw new IllegalStateException("cannot load the built-in Terrain Diffusion data pack");
    return pack;
  }

  /** A pack repository's sources with {@code ours} added last. */
  public static <T> T[] withSource(T[] sources, T ours) {
    T[] out = Arrays.copyOf(sources, sources.length + 1);
    out[sources.length] = ours;
    return out;
  }

  /** A pack repository's sources with {@code ours} added last (a new, mutable set). */
  public static <T> Set<T> withSource(Set<T> sources, T ours) {
    Set<T> out = new LinkedHashSet<>(sources);
    out.add(ours);
    return out;
  }

  private static Set<String> namespaces() {
    Set<String> out = new TreeSet<>();
    for (String f : INDEX.keySet()) out.add(f.split("/", 3)[1]);
    return out;
  }

  private static String adapter() {
    String ns = System.getProperty(ADAPTER_PROPERTY);
    if (ns == null || ns.isEmpty()) {
      throw new IllegalStateException("Terrain Diffusion's adapter was not selected (" + ADAPTER_PROPERTY + " unset)");
    }
    return ns;
  }

  private static Map<String, String> read() {
    try (InputStream in = PackFiles.class.getResourceAsStream(ROOT + "index.txt")) {
      if (in == null) throw new FileNotFoundException(ROOT + "index.txt");
      Map<String, String> index = new LinkedHashMap<>();
      try (BufferedReader r = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8))) {
        for (String line; (line = r.readLine()) != null; ) {
          line = line.trim();
          if (line.isEmpty()) continue;
          int tab = line.indexOf('\t');
          if (tab < 0) index.put(line, ROOT + line);
          else index.put(line.substring(0, tab), PACKS + line.substring(tab + 1));
        }
      }
      return index;
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
  }
}
