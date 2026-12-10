package com.github.xandergos.terraindiffusionmc.mc.minecraft;

import java.io.BufferedReader;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import java.util.Set;
import java.util.TreeSet;
import java.util.function.Predicate;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.packs.AbstractPackResources;
import net.minecraft.server.packs.PackResources;
import net.minecraft.server.packs.PackType;
import net.minecraft.server.packs.metadata.MetadataSectionSerializer;
import net.minecraft.server.packs.repository.Pack;
import net.minecraft.server.packs.repository.PackSource;
import net.minecraft.server.packs.repository.RepositorySource;

/**
 * The mod's worldgen data as a built-in, always-enabled data pack (1.18.2 pack API: InputStreams and
 * getResources by file name). The data is generated at build time from this release's vanilla data and stored
 * under {@code terrain-diffusion-mc/packs/<adapter>/} with an index.
 */
public final class ModPack implements PackResources {
  private static final String ROOT = "terrain-diffusion-mc/packs/__ADAPTER_NAMESPACE__/";
  private static final String NAME = "terrain-diffusion-mc:worldgen";
  private static final List<String> FILES = readIndex();
  private static final Set<String> NAMESPACES = namespaces();

  public static final RepositorySource SOURCE = (consumer, constructor) -> {
    Pack pack = Pack.create(NAME, true, ModPack::new, constructor, Pack.Position.TOP, PackSource.BUILT_IN);
    if (pack == null) throw new IllegalStateException("cannot load the built-in Terrain Diffusion data pack");
    consumer.accept(pack);
  };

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

  private static Set<String> namespaces() {
    Set<String> out = new TreeSet<>();
    for (String f : FILES) out.add(f.split("/", 3)[1]);
    return out;
  }

  private static InputStream open(String path) throws IOException {
    InputStream in = ModPack.class.getResourceAsStream("/" + ROOT + path);
    if (in == null) throw new FileNotFoundException(path);
    return in;
  }

  private static String path(PackType type, ResourceLocation id) {
    return "data/" + id.getNamespace() + "/" + id.getPath();
  }

  @Override
  public InputStream getRootResource(String path) throws IOException {
    return open(path);
  }

  @Override
  public InputStream getResource(PackType type, ResourceLocation id) throws IOException {
    if (type != PackType.SERVER_DATA) throw new FileNotFoundException(id.toString());
    return open(path(type, id));
  }

  @Override
  public Collection<ResourceLocation> getResources(PackType type, String namespace, String prefix, int maxDepth,
      Predicate<String> filter) {
    List<ResourceLocation> out = new ArrayList<>();
    if (type != PackType.SERVER_DATA) return out;
    String start = "data/" + namespace + "/" + prefix + (prefix.isEmpty() || prefix.endsWith("/") ? "" : "/");
    for (String f : FILES) {
      if (f.startsWith(start) && filter.test(f.substring(f.lastIndexOf('/') + 1))) {
        out.add(new ResourceLocation(namespace, f.substring(("data/" + namespace + "/").length())));
      }
    }
    return out;
  }

  @Override
  public boolean hasResource(PackType type, ResourceLocation id) {
    return type == PackType.SERVER_DATA && FILES.contains(path(type, id));
  }

  @Override
  public Set<String> getNamespaces(PackType type) {
    return type == PackType.SERVER_DATA ? NAMESPACES : Set.of();
  }

  @Override
  public <T> T getMetadataSection(MetadataSectionSerializer<T> serializer) throws IOException {
    try (InputStream in = open(PACK_META)) {
      return AbstractPackResources.getMetadataFromStream(serializer, in);
    }
  }

  @Override
  public String getName() {
    return NAME;
  }

  @Override
  public void close() {}
}
