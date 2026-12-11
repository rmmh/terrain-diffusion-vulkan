package com.github.xandergos.terraindiffusionmc.mc.minecraft;

import com.github.xandergos.terraindiffusionmc.mc.bootstrap.PackFiles;
import java.io.InputStream;
import java.util.Optional;
import java.util.Set;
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
 * supported release. The file index, names and listing are release-independent ({@link PackFiles}).
 */
public final class ModPack extends AbstractPackMetadataResources implements PackResources {
  public static final RepositorySource SOURCE = consumer -> {
    PackLocationInfo location = new PackLocationInfo(
        PackFiles.NAME, Component.literal(PackFiles.TITLE), PackSource.BUILT_IN, Optional.empty());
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
    consumer.accept(PackFiles.loaded(Pack.readMetaAndCreate(location, supplier, PackType.SERVER_DATA,
        new PackSelectionConfig(true, Pack.Position.TOP, true))));
  };

  private ModPack(PackLocationInfo location) {
    super(location);
  }

  private static IoSupplier<InputStream> resource(String path) {
    return PackFiles.has(path) ? () -> PackFiles.open(path) : null;
  }

  @Override
  public IoSupplier<InputStream> getRootResource(String... path) {
    return resource(String.join("/", path));
  }

  @Override
  public IoSupplier<InputStream> getResource(PackType type, Identifier id) {
    return type == PackType.SERVER_DATA ? resource(PackFiles.data(id.getNamespace(), id.getPath())) : null;
  }

  @Override
  public void listResources(PackType type, String namespace, String prefix, ResourceOutput out) {
    if (type != PackType.SERVER_DATA) return;
    for (String path : PackFiles.list(namespace, prefix)) {
      out.accept(Identifier.fromNamespaceAndPath(namespace, path), resource(PackFiles.data(namespace, path)));
    }
  }

  @Override
  public Set<String> getNamespaces(PackType type) {
    return type == PackType.SERVER_DATA ? PackFiles.dataNamespaces() : Set.of();
  }

  @Override
  public void close() {}
}
