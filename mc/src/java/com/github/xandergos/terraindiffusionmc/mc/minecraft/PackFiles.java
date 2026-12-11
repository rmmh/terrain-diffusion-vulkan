package com.github.xandergos.terraindiffusionmc.mc.minecraft;

import java.io.BufferedReader;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The files of this adapter's built-in data pack (no Minecraft types, so every release's ModPack shares it).
 *
 * <p>{@code terrain-diffusion-mc/packs/<adapter>/index.txt} lists the pack's files, one per line. A plain line is a
 * file stored under the adapter's directory; a line {@code path<TAB>stored} names a file stored once at
 * {@code terrain-diffusion-mc/packs/<stored>}, shared with other releases (the universal jar deduplicates them).
 * Root files (pack.mcmeta) are not indexed and live under the adapter's directory.
 */
final class PackFiles {
  private static final String PACKS = "/terrain-diffusion-mc/packs/";
  private static final String ROOT = PACKS + "__ADAPTER_NAMESPACE__/";
  /** Pack path to jar resource path, in index order. */
  private static final Map<String, String> INDEX = read();

  private PackFiles() {
  }

  static List<String> files() {
    return Collections.unmodifiableList(new ArrayList<>(INDEX.keySet()));
  }

  /** Whether the pack has this file: an indexed data file, or a root file such as pack.mcmeta. */
  static boolean has(String path) {
    return INDEX.containsKey(path) || PackFiles.class.getResource(ROOT + path) != null;
  }

  static InputStream open(String path) throws IOException {
    String stored = INDEX.getOrDefault(path, ROOT + path);
    InputStream in = PackFiles.class.getResourceAsStream(stored);
    if (in == null) throw new FileNotFoundException(stored);
    return in;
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
