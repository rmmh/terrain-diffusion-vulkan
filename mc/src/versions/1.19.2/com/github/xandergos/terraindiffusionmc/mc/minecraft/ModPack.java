package com.github.xandergos.terraindiffusionmc.mc.minecraft;

import com.github.xandergos.terraindiffusionmc.mc.bootstrap.PackFiles;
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
 * The mod's worldgen data as a built-in, always-enabled data pack (1.19-1.19.2 pack API: InputStreams,
 * getResources filtered by id). The data is generated at build time from this release's vanilla data and stored
 * under {@code terrain-diffusion-mc/packs/<adapter>/} with an index.
 */
public final class ModPack implements PackResources {
  private static final String NAME = "terrain-diffusion-mc:worldgen";
  private static final List<String> FILES = readIndex();
  private static final Set<String> NAMESPACES = namespaces();

  public static final RepositorySource SOURCE = (consumer, constructor) -> {
    Pack pack = Pack.create(NAME, true, ModPack::new, constructor, Pack.Position.TOP, PackSource.BUILT_IN);
    if (pack == null) throw new IllegalStateException("cannot load the built-in Terrain Diffusion data pack");
    consumer.accept(pack);
  };

  private static List<String> readIndex() {
    return PackFiles.files();
  }

  private static Set<String> namespaces() {
    Set<String> out = new TreeSet<>();
    for (String f : FILES) out.add(f.split("/", 3)[1]);
    return out;
  }

  private static InputStream open(String path) throws IOException {
    return PackFiles.open(path);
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
  public Collection<ResourceLocation> getResources(PackType type, String namespace, String prefix,
      Predicate<ResourceLocation> filter) {
    List<ResourceLocation> out = new ArrayList<>();
    if (type != PackType.SERVER_DATA) return out;
    String start = "data/" + namespace + "/" + prefix + (prefix.isEmpty() || prefix.endsWith("/") ? "" : "/");
    for (String f : FILES) {
      if (f.startsWith(start)) {
        ResourceLocation id = new ResourceLocation(namespace, f.substring(("data/" + namespace + "/").length()));
        if (filter.test(id)) out.add(id);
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
