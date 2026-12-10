package com.github.xandergos.terraindiffusionmc.mc.minecraft;

import com.github.xandergos.terraindiffusionmc.world.TerrainQuery;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.mojang.serialization.Codec;
import com.mojang.serialization.codecs.RecordCodecBuilder;
import it.unimi.dsi.fastutil.doubles.DoubleArrayList;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.concurrent.atomic.AtomicIntegerArray;
import net.minecraft.core.Registry;
import net.minecraft.resources.RegistryLookupCodec;
import net.minecraft.resources.ResourceKey;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.util.Mth;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.levelgen.SimpleRandomSource;
import net.minecraft.world.level.levelgen.synth.NormalNoise;

/**
 * Biomes for 1.17.1 Terrain Diffusion worlds, chosen the 1.18 way. 1.17.1 has no overworld multi-noise source (its
 * MultiNoiseBiomeSource.overworld is a plains-only stub; the real overworld is the layered OverworldBiomeSource), so
 * this is one: the nearest entry of 1.18.2's overworld parameter table (surface entries, biomes renamed to 1.17's;
 * mc/datagen.py v1_17) for the same climate the 1.18+ adapters feed vanilla. Continentalness is Terrain Diffusion's;
 * temperature, humidity and erosion are Terrain Diffusion's plus a share of vanilla 1.18's noise (local variety);
 * weirdness is vanilla 1.18's noise kept out of the river band (our terrain has its own valleys).
 *
 * <p>Also the marker of a Terrain Diffusion world (TerrainDiffusionGenerator.isOurs). 1.17.1 has no overworld cave
 * biomes, so biomes are chosen per column.
 */
public final class TerrainDiffusionBiomeSource extends BiomeSource {
  public static final Codec<TerrainDiffusionBiomeSource> CODEC = RecordCodecBuilder.create(i -> i.group(
          RegistryLookupCodec.create(Registry.BIOME_REGISTRY).forGetter(s -> s.biomes),
          Codec.LONG.fieldOf("seed").stable().forGetter(s -> s.seed))
      .apply(i, i.stable(TerrainDiffusionBiomeSource::new)));

  private static final String TABLE_PATH =
      "/terrain-diffusion-mc/packs/__ADAPTER_NAMESPACE__/data/terrain-diffusion-mc/terrain_diffusion/biome_parameters.json";
  /** Per entry: [min, max] of temperature, humidity, continentalness, erosion, weirdness, then offset. */
  private static final int STRIDE = 11;
  private static final Table TABLE = Table.load();
  private static final int CACHE = 64;
  private static final int UNKNOWN = -2, NONE = -1;

  private final Registry<Biome> biomes;
  private final long seed;
  private final Biome[] entryBiomes;
  private final NormalNoise temperature, vegetation, erosion, ridge, offset;
  private final ThreadLocal<long[]> cacheKeys = ThreadLocal.withInitial(() -> {
    long[] keys = new long[CACHE];
    Arrays.fill(keys, Long.MIN_VALUE);
    return keys;
  });
  private final ThreadLocal<Biome[]> cacheValues = ThreadLocal.withInitial(() -> new Biome[CACHE]);
  private final ThreadLocal<int[]> lastBest = ThreadLocal.withInitial(() -> new int[1]);

  public TerrainDiffusionBiomeSource(Registry<Biome> biomes, long seed) {
    super(possible(biomes));
    this.biomes = biomes;
    this.seed = seed;
    this.entryBiomes = new Biome[TABLE.names.length];
    for (int r = 0; r < entryBiomes.length; r++) entryBiomes[r] = biomes.getOrThrow(key(TABLE.names[r]));
    this.temperature = TABLE.noise("temperature", seed);
    this.vegetation = TABLE.noise("vegetation", seed);
    this.erosion = TABLE.noise("erosion", seed);
    this.ridge = TABLE.noise("ridge", seed);
    this.offset = TABLE.noise("offset", seed);
  }

  private static ResourceKey<Biome> key(String name) {
    return ResourceKey.create(Registry.BIOME_REGISTRY, new ResourceLocation(name));
  }

  private static List<Biome> possible(Registry<Biome> biomes) {
    List<Biome> out = new ArrayList<>();
    for (String name : new LinkedHashSet<>(Arrays.asList(TABLE.names))) out.add(biomes.getOrThrow(key(name)));
    return out;
  }

  @Override
  protected Codec<? extends BiomeSource> codec() {
    return CODEC;
  }

  @Override
  public BiomeSource withSeed(long seed) {
    return new TerrainDiffusionBiomeSource(biomes, seed);
  }

  /** Quart coordinates; chunk biome containers ask for every quart of a column, so columns are cached. */
  @Override
  public Biome getNoiseBiome(int qx, int qy, int qz) {
    long key = ((long) qx << 32) | (qz & 0xffffffffL);
    int slot = (qx & 7) | ((qz & 7) << 3);
    long[] keys = cacheKeys.get();
    Biome[] values = cacheValues.get();
    if (keys[slot] == key && values[slot] != null) return values[slot];
    Biome biome = entryBiomes[nearest(qx << 2, qz << 2)];
    keys[slot] = key;
    values[slot] = biome;
    return biome;
  }

  private int nearest(int x, int z) {
    // Vanilla 1.18's shifted_noise (xz_scale 0.25), shifted by shift_x / shift_z from the offset noise.
    double sx = (x + offset.getValue(x * 0.25, 0, z * 0.25) * 4.0) * 0.25;
    double sz = (z + offset.getValue(z * 0.25, x * 0.25, 0) * 4.0) * 0.25;
    float w = (float) ridge.getValue(sx, 0, sz);
    float[] p = {
        TerrainQuery.parameter(0, x, z) + TABLE.temperatureShare * (float) temperature.getValue(sx, 0, sz),
        TerrainQuery.parameter(1, x, z) + TABLE.vegetationShare * (float) vegetation.getValue(sx, 0, sz),
        TerrainQuery.parameter(2, x, z),
        TerrainQuery.parameter(3, x, z) + TABLE.erosionShare * (float) erosion.getValue(sx, 0, sz),
        0.85f * w + 0.15f * Mth.clamp(1000f * w, -1f, 1f),
    };
    int cell = TABLE.cell(p);
    int entry = cell >= 0 ? TABLE.cellEntry(cell) : -1;
    return entry >= 0 ? entry : scan(p);
  }

  /** The first entry (table order) of least cost, by a full scan; vanilla 1.18 picks the same. */
  private int scan(float[] p) {
    // Nearby columns usually pick the same entry: start from this thread's last answer so most entries are rejected
    // after one parameter. Ties still go to the first entry in table order, so the result does not depend on history.
    int[] last = lastBest.get();
    int best = last[0];
    float bestCost = cost(best, p, Float.MAX_VALUE);
    for (int r = 0; r < TABLE.names.length; r++) {
      float cost = cost(r, p, bestCost);
      if (cost < bestCost || (cost == bestCost && r < best)) {
        bestCost = cost;
        best = r;
      }
    }
    last[0] = best;
    return best;
  }

  /** 1.18's fitness: squared distance to the entry's parameter intervals plus its offset squared; stops above bound. */
  private static float cost(int r, float[] p, float bound) {
    float[] t = TABLE.parameters;
    int o = r * STRIDE;
    float cost = t[o + 10] * t[o + 10];
    for (int k = 0; k < 5 && cost <= bound; k++) {
      float lo = t[o + 2 * k], hi = t[o + 2 * k + 1], v = p[k];
      float d = v < lo ? lo - v : v > hi ? v - hi : 0f;
      cost += d * d;
    }
    return cost;
  }

  /** The generated table: biomes with their parameter ranges, vanilla 1.18's climate noises and their shares. */
  private static final class Table {
    final String[] names;
    final float[] parameters;
    final JsonObject noises;
    final float temperatureShare, vegetationShare, erosionShare;
    /**
     * Exact lookup grid. The entries' interval bounds split each parameter into a few intervals (59535 cells for
     * 1.18.2's table); every entry contains a cell whole or misses its interior, so inside a cell the zero-cost
     * entries, and the first of them, are fixed. With all offsets 0, a parameter beyond the table's range picks the
     * same entry as at the range's edge, so it is clamped. A point exactly on an inner bound (a tie between cells),
     * or a cell no entry covers, falls back to the full scan.
     */
    final float[][] bounds = new float[5][];
    final int[] strides = new int[5];
    final AtomicIntegerArray cells;
    final boolean gridExact;

    private Table(JsonObject json) {
      JsonArray rows = json.getAsJsonArray("biomes");
      names = new String[rows.size()];
      parameters = new float[rows.size() * STRIDE];
      for (int r = 0; r < rows.size(); r++) {
        JsonArray row = rows.get(r).getAsJsonArray();
        names[r] = row.get(0).getAsString();
        for (int k = 0; k < STRIDE; k++) parameters[r * STRIDE + k] = row.get(k + 1).getAsFloat();
      }
      noises = json.getAsJsonObject("noises");
      boolean zeroOffsets = true;
      for (int r = 0; r < names.length; r++) zeroOffsets &= parameters[r * STRIDE + 10] == 0f;
      gridExact = zeroOffsets;
      int count = 1;
      for (int k = 0; k < 5; k++) {
        java.util.TreeSet<Float> set = new java.util.TreeSet<>();
        for (int r = 0; r < names.length; r++) {
          set.add(parameters[r * STRIDE + 2 * k]);
          set.add(parameters[r * STRIDE + 2 * k + 1]);
        }
        bounds[k] = new float[set.size()];
        int i = 0;
        for (float b : set) bounds[k][i++] = b;
        strides[k] = count;
        count *= set.size() - 1;
      }
      cells = new AtomicIntegerArray(count);
      for (int c = 0; c < count; c++) cells.set(c, UNKNOWN);
      JsonObject share = json.getAsJsonObject("vanilla_noise_share");
      temperatureShare = share.get("temperature").getAsFloat();
      vegetationShare = share.get("vegetation").getAsFloat();
      erosionShare = share.get("erosion").getAsFloat();
    }

    static Table load() {
      try (InputStream in = TerrainDiffusionBiomeSource.class.getResourceAsStream(TABLE_PATH)) {
        if (in == null) throw new IllegalStateException("missing " + TABLE_PATH);
        return new Table(new JsonParser().parse(new InputStreamReader(in, StandardCharsets.UTF_8)).getAsJsonObject());
      } catch (java.io.IOException e) {
        throw new IllegalStateException("cannot read " + TABLE_PATH, e);
      }
    }

    /** The grid cell holding p (clamped to the table's range), or -1 for the full scan. */
    int cell(float[] p) {
      if (!gridExact) return -1;
      int cell = 0;
      for (int k = 0; k < 5; k++) {
        float[] b = bounds[k];
        float v = Math.max(b[0], Math.min(b[b.length - 1], p[k]));
        int i = Arrays.binarySearch(b, v);
        if (i >= 0) {
          if (i != 0 && i != b.length - 1) return -1; // on an inner bound: a tie the scan breaks by table order
          i = i == 0 ? 0 : b.length - 2;
        } else {
          i = -i - 2;
        }
        cell += i * strides[k];
      }
      return cell;
    }

    /** The first entry containing the whole cell (zero cost), computed once per cell; -1 if none does. */
    int cellEntry(int cell) {
      int entry = cells.get(cell);
      if (entry == UNKNOWN) {
        entry = NONE;
        for (int r = 0; r < names.length && entry == NONE; r++) {
          boolean covers = true;
          for (int k = 0, c = cell; k < 5 && covers; k++) {
            int i = (c / strides[k]) % (bounds[k].length - 1);
            covers = parameters[r * STRIDE + 2 * k] <= bounds[k][i] && parameters[r * STRIDE + 2 * k + 1] >= bounds[k][i + 1];
          }
          if (covers) entry = r;
        }
        cells.set(cell, entry);
      }
      return entry != NONE ? entry : -1;
    }

    NormalNoise noise(String name, long seed) {
      JsonObject spec = noises.getAsJsonObject(name);
      DoubleArrayList amplitudes = new DoubleArrayList();
      for (var a : spec.getAsJsonArray("amplitudes")) amplitudes.add(a.getAsDouble());
      return NormalNoise.create(new SimpleRandomSource(seed ^ name.hashCode() * 0x9E3779B97F4A7C15L),
          spec.get("firstOctave").getAsInt(), amplitudes);
    }
  }
}
