package com.github.xandergos.terraindiffusionmc.mc.minecraft;

import java.io.BufferedReader;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.Set;
import java.util.TreeSet;
import java.util.stream.Stream;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.Identifier;
import net.minecraft.server.packs.AbstractPackMetadataResources;
import net.minecraft.server.packs.PackLocationInfo;
import net.minecraft.server.packs.PackMetadataResources;
import net.minecraft.server.packs.PackResources;
import net.minecraft.server.packs.PackSelectionConfig;
import net.minecraft.server.packs.PackType;
import net.minecraft.server.packs.repository.Pack;
import net.minecraft.server.packs.repository.PackSource;
import net.minecraft.server.packs.repository.RepositorySource;
import net.minecraft.server.packs.resources.IoSupplier;

/**
 * The mod's worldgen data as a built-in, always-enabled data pack, registered through vanilla on every loader.
 *
 * <p>The data is generated at build time for each Minecraft release from that release's vanilla data, and stored
 * under {@code terrain-diffusion-mc/packs/<adapter>/} with an index, so one jar carries the right data for each
 * supported release.
 */
public final class ModPack extends AbstractPackMetadataResources implements PackResources {
  private static final String ROOT = "terrain-diffusion-mc/packs/__ADAPTER_NAMESPACE__/";
  private static final List<String> FILES = readIndex();
  private static final Set<String> NAMESPACES = namespaces();

  public static final RepositorySource SOURCE = consumer -> {
    PackLocationInfo location = new PackLocationInfo(
        "terrain-diffusion-mc:worldgen", Component.literal("Terrain Diffusion"), PackSource.BUILT_IN, Optional.empty());
    Pack.ResourcesSupplier supplier = new Pack.ResourcesSupplier() {
      @Override
      public PackMetadataResources openMetadata(PackLocationInfo info) {
        return new ModPack(info);
      }

      @Override
      public Stream<PackResources> openResources(PackLocationInfo info, Pack.Metadata metadata) {
        return Stream.of(new ModPack(info));
      }
    };
    Pack pack = Pack.readMetaAndCreate(location, supplier, PackType.SERVER_DATA,
        new PackSelectionConfig(true, Pack.Position.TOP, true));
    if (pack == null) throw new IllegalStateException("cannot load the built-in Terrain Diffusion data pack");
    consumer.accept(pack);
  };

  private ModPack(PackLocationInfo location) {
    super(location);
  }

  private static List<String> readIndex() {
    try (InputStream in = ModPack.class.getResourceAsStream("/" + ROOT + "index.txt")) {
      if (in == null) throw new FileNotFoundException(ROOT + "index.txt");
      List<String> files = new ArrayList<>();
      try (BufferedReader r = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8))) {
        for (String line; (line = r.readLine()) != null; ) if (!line.isBlank()) files.add(line.trim());
      }
      return files;
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
  }

  /** Namespaces below data/ (from "data/<namespace>/..."). */
  private static Set<String> namespaces() {
    Set<String> out = new TreeSet<>();
    for (String f : FILES) out.add(f.split("/", 3)[1]);
    return out;
  }

  private static IoSupplier<InputStream> resource(String path) {
    if (ModPack.class.getResource("/" + ROOT + path) == null) return null;
    return () -> {
      InputStream in = ModPack.class.getResourceAsStream("/" + ROOT + path);
      if (in == null) throw new FileNotFoundException(path);
      return in;
    };
  }

  @Override
  public IoSupplier<InputStream> getRootResource(String... path) {
    return resource(String.join("/", path));
  }

  @Override
  public IoSupplier<InputStream> getResource(PackType type, Identifier id) {
    return type == PackType.SERVER_DATA ? resource("data/" + id.getNamespace() + "/" + id.getPath()) : null;
  }

  @Override
  public void listResources(PackType type, String namespace, String prefix, ResourceOutput out) {
    if (type != PackType.SERVER_DATA) return;
    // prefix names a directory ("worldgen/noise" must not match "worldgen/noise_settings/...").
    String start = "data/" + namespace + "/" + prefix + (prefix.isEmpty() || prefix.endsWith("/") ? "" : "/");
    for (String f : FILES) {
      if (f.startsWith(start)) {
        String path = f.substring(("data/" + namespace + "/").length());
        out.accept(Identifier.fromNamespaceAndPath(namespace, path), resource(f));
      }
    }
  }

  @Override
  public Set<String> getNamespaces(PackType type) {
    return type == PackType.SERVER_DATA ? NAMESPACES : Set.of();
  }

  @Override
  public void close() {}
}
