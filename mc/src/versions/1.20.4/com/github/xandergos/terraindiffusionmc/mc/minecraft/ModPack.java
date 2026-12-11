package com.github.xandergos.terraindiffusionmc.mc.minecraft;

import com.github.xandergos.terraindiffusionmc.mc.bootstrap.PackFiles;
import java.io.InputStream;
import java.util.Set;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.Identifier;
import net.minecraft.server.packs.AbstractPackResources;
import net.minecraft.server.packs.PackResources;
import net.minecraft.server.packs.PackType;
import net.minecraft.server.packs.repository.Pack;
import net.minecraft.server.packs.repository.PackSource;
import net.minecraft.server.packs.repository.RepositorySource;
import net.minecraft.server.packs.resources.IoSupplier;

/**
 * The mod's worldgen data as a built-in, always-enabled data pack, registered through vanilla on every loader
 * (1.20.2-1.20.4 pack API: packs by id, IoSupplier resources, a two-method ResourcesSupplier). The data is generated at build time from this release's vanilla data and stored under
 * {@code terrain-diffusion-mc/packs/<adapter>/} with an index.
 */
public final class ModPack extends AbstractPackResources {
  public static final RepositorySource SOURCE = consumer -> {
    Pack pack = Pack.readMetaAndCreate(PackFiles.NAME, Component.literal(PackFiles.TITLE), true,
        new Pack.ResourcesSupplier() {
          @Override
          public PackResources openPrimary(String id) {
            return new ModPack(id);
          }

          @Override
          public PackResources openFull(String id, Pack.Info info) {
            return new ModPack(id);
          }
        }, PackType.SERVER_DATA, Pack.Position.TOP, PackSource.BUILT_IN);
    consumer.accept(PackFiles.loaded(pack));
  };

  private ModPack(String id) {
    super(id, true);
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
