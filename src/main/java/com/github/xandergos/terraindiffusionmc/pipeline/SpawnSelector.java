package com.github.xandergos.terraindiffusionmc.pipeline;

import com.github.xandergos.terraindiffusionmc.Logs;
import com.github.xandergos.terraindiffusionmc.config.TerrainDiffusionConfig;
import com.github.xandergos.terraindiffusionmc.world.CoarseClimate;
import com.github.xandergos.terraindiffusionmc.world.TerrainQuery;
import com.github.xandergos.terraindiffusionmc.world.WorldScaleManager;
import java.util.ArrayList;
import java.util.List;
import org.slf4j.Logger;

/**
 * Picks the spawn of a new world: on land, with the sea and a mountain both in view if the map allows it.
 *
 * <p>Candidates come from the coarse map ({@link CoarseClimate}: bilinear coarse elevation, cheap anywhere), sampled
 * every {@link #MIN_STEP} or more blocks over a square around the origin that doubles from
 * {@code spawn_search.initial_size} up to {@code spawn_search.max_size} coarse pixels. A sample's tier, best first:
 * <ol>
 *   <li>low land with sea within {@link #OCEAN_VIEW} blocks and a mountain within {@link #MOUNTAIN_VIEW};
 *   <li>the same with both distances doubled;
 *   <li>low land with sea within {@link #OCEAN_VIEW};
 *   <li>any land.
 * </ol>
 * A coarse pixel averages ~7.7 km, too blurry to say what is in view, so up to {@link #MAX_CHECKS} candidates of the
 * best tier, nearest the origin first, are checked on the full-resolution terrain: sea within {@link #OCEAN_VIEW}
 * blocks and a peak within {@link #MOUNTAIN_VIEW} at least {@link #PEAK_M} metres high and {@link #RISE_M} above the
 * spawn. The first that passes wins, else the one that came closest. The spawn goes on the nearest dry, fairly level
 * block, facing the highest point in view.
 */
public final class SpawnSelector {
    private static final Logger LOG = Logs.get(SpawnSelector.class);

    /** Blocks between coarse samples, at least: wider searches sample more sparsely. */
    private static final int MIN_STEP = 32;
    /** Sea this close (blocks) counts as in view. */
    private static final int OCEAN_VIEW = 384;
    /** A mountain this close (blocks) counts as in view: they are seen from further than the shore. */
    private static final int MOUNTAIN_VIEW = 768;
    /** Coarse elevation (metres) of sea: below the coastline. */
    private static final float SEA_M = -20f;
    /** Coarse elevation of mountains: averages this high carry higher peaks. */
    private static final float MOUNTAIN_M = 900f;
    /** Spawn ground between these coarse elevations: dry land below the mountains. */
    private static final float LAND_MIN_M = 10f, LAND_MAX_M = 450f;
    /** Full-resolution check: a mountain peaks at least this high, and this far above the spawn. */
    private static final float PEAK_M = 1000f, RISE_M = 600f;
    /** Full-resolution checks, at most: each generates the terrain around a candidate. */
    private static final int MAX_CHECKS = 4;
    /** Blocks between sampled columns in a full-resolution check. */
    private static final int CHECK_STEP = 16;
    /** Full-resolution placement: search this far (blocks) from the chosen point for dry, level ground. */
    private static final int PLACE_RADIUS = 128;

    /** A block position and the direction (yaw, degrees) the player faces, kept free of Minecraft types. */
    public record Spawn(int x, int y, int z, float yaw) {}

    private SpawnSelector() {}

    public static Spawn findSpawn() {
        int scale = WorldScaleManager.getCurrentScale();
        int coarseBlocks = 32 * WorldPipelineModelConfig.latentCompression() * scale;
        int initial = Math.max(2, TerrainDiffusionConfig.spawnSearchInitialSize());
        int max = Math.max(initial, TerrainDiffusionConfig.spawnSearchMaxSize());
        List<Candidate> best = List.of();
        for (int size = initial; ; size = Math.min(max, size * 2)) {
            int half = size * coarseBlocks / 2;
            LOG.info("Searching the coarse map for a spawn within {} blocks of the origin", half);
            try {
                List<Candidate> found = search(half);
                if (!found.isEmpty() && (best.isEmpty() || found.get(0).tier < best.get(0).tier)) best = found;
            } catch (RuntimeException e) {
                LOG.error("SpawnSelector: coarse search failed at {} blocks", half, e);
            }
            if ((!best.isEmpty() && best.get(0).tier == 0) || size >= max) break;
        }
        if (best.isEmpty()) {
            LOG.warn("SpawnSelector: no land within the search region, falling back to the origin");
            return place(0, 0, 0f, "fallback");
        }
        String why = TIER_NAMES[best.get(0).tier];
        if (best.get(0).tier > 2) return place(best.get(0).x, best.get(0).z, best.get(0).yaw, why);

        // Check candidates on the real terrain, skipping any within view of one already checked.
        float resolution = WorldPipelineModelConfig.nativeResolution() / WorldScaleManager.getVerticalScale(); // vertical
        List<Candidate> checked = new ArrayList<>();
        Check bestCheck = null;
        Candidate bestCandidate = best.get(0);
        for (Candidate c : best) {
            if (checked.size() >= MAX_CHECKS) break;
            boolean near = false;
            for (Candidate d : checked) near |= Math.max(Math.abs(c.x - d.x), Math.abs(c.z - d.z)) < MOUNTAIN_VIEW;
            if (near) continue;
            checked.add(c);
            Check check;
            try {
                check = check(c.x, c.z, resolution);
            } catch (RuntimeException e) {
                LOG.error("SpawnSelector: terrain unavailable near ({}, {})", c.x, c.z, e);
                break;
            }
            LOG.info("SpawnSelector: candidate ({}, {}): {}", c.x, c.z, check);
            if (bestCheck == null || check.score() > bestCheck.score()) {
                bestCheck = check;
                bestCandidate = c;
            }
            if (check.sea && check.mountain) break;
        }
        if (bestCheck == null) return place(bestCandidate.x, bestCandidate.z, bestCandidate.yaw, why);
        why = bestCheck.sea && bestCheck.mountain ? "sea and mountain in view"
                : bestCheck.sea ? "sea in view" : bestCheck.mountain ? "mountain in view" : "land";
        return place(bestCandidate.x, bestCandidate.z, bestCheck.yaw, why);
    }

    private static final String[] TIER_NAMES = {"sea and mountain in view", "sea and mountain nearby", "sea in view", "land"};

    private record Candidate(int tier, int x, int z, float yaw) {}

    /** What the full-resolution terrain around a candidate shows. */
    private record Check(boolean sea, boolean mountain, int peakY, float yaw) {
        int score() {
            return (sea ? 1 : 0) + (mountain ? 1 : 0);
        }
    }

    /** Samples the full-resolution surface around (x, z): sea in view, the highest peak in view and its direction. */
    private static Check check(int x, int z, float resolution) {
        int here = TerrainQuery.surfaceY(x, z);
        boolean sea = false;
        int peak = Integer.MIN_VALUE, px = x, pz = z;
        for (int dz = -MOUNTAIN_VIEW; dz <= MOUNTAIN_VIEW; dz += CHECK_STEP) {
            for (int dx = -MOUNTAIN_VIEW; dx <= MOUNTAIN_VIEW; dx += CHECK_STEP) {
                long d2 = (long) dx * dx + (long) dz * dz;
                if (d2 > (long) MOUNTAIN_VIEW * MOUNTAIN_VIEW) continue;
                int y = TerrainQuery.surfaceY(x + dx, z + dz);
                if (y == Integer.MIN_VALUE) continue;
                if (y < SEA_LEVEL && d2 <= (long) OCEAN_VIEW * OCEAN_VIEW) sea = true;
                if (y > peak) {
                    peak = y;
                    px = x + dx;
                    pz = z + dz;
                }
            }
        }
        boolean mountain = peak >= SEA_LEVEL + PEAK_M / resolution && peak - Math.max(here, SEA_LEVEL) >= RISE_M / resolution;
        return new Check(sea, mountain, peak, yaw(px - x, pz - z));
    }

    private static final int SEA_LEVEL = 63;

    /** Minecraft yaw facing along (dx, dz): 0 faces +Z (south), 90 faces -X (west). */
    private static float yaw(int dx, int dz) {
        if (dx == 0 && dz == 0) return 0f;
        return (float) Math.toDegrees(Math.atan2(-dx, dz));
    }

    /** Candidates of the best tier in the square of half-width {@code half} blocks around the origin, nearest first. */
    private static List<Candidate> search(int half) {
        int step = Math.max(MIN_STEP, half / 256);
        int margin = 2 * MOUNTAIN_VIEW;
        int n = 2 * ((half + margin) / step) + 1;
        int origin = -(n / 2) * step;
        float[] elev = new float[n * n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                elev[i * n + j] = CoarseClimate.elevation(origin + j * step, origin + i * step);
            }
        }
        int oceanR = Math.max(1, OCEAN_VIEW / step), mountainR = Math.max(1, MOUNTAIN_VIEW / step);
        float[] minNear = windowed(elev, n, oceanR, false), minFar = windowed(elev, n, 2 * oceanR, false);
        float[] maxNear = windowed(elev, n, mountainR, true), maxFar = windowed(elev, n, 2 * mountainR, true);

        int inner = half / step, centre = n / 2;
        int bestTier = Integer.MAX_VALUE;
        List<long[]> found = new ArrayList<>(); // {dist, i, j}
        for (int i = centre - inner; i <= centre + inner; i++) {
            for (int j = centre - inner; j <= centre + inner; j++) {
                int k = i * n + j;
                float e = elev[k];
                if (e < LAND_MIN_M) continue;
                boolean low = e <= LAND_MAX_M;
                int tier;
                if (low && minNear[k] <= SEA_M && maxNear[k] >= MOUNTAIN_M) tier = 0;
                else if (low && minFar[k] <= SEA_M && maxFar[k] >= MOUNTAIN_M) tier = 1;
                else if (low && minNear[k] <= SEA_M) tier = 2;
                else tier = 3;
                if (tier > bestTier) continue;
                if (tier < bestTier) {
                    bestTier = tier;
                    found.clear();
                }
                found.add(new long[]{(long) (i - centre) * (i - centre) + (long) (j - centre) * (j - centre), i, j});
            }
        }
        found.sort((p, q) -> Long.compare(p[0], q[0]));
        List<Candidate> out = new ArrayList<>();
        for (long[] f : found) {
            int i = (int) f[1], j = (int) f[2];
            out.add(new Candidate(bestTier, origin + j * step, origin + i * step, facing(elev, n, i, j, 2 * mountainR)));
        }
        return out;
    }

    /** Yaw towards the highest sample within {@code r} samples of (i, j). */
    private static float facing(float[] elev, int n, int i, int j, int r) {
        float top = Float.NEGATIVE_INFINITY;
        int ti = i, tj = j;
        for (int a = Math.max(0, i - r); a <= Math.min(n - 1, i + r); a++) {
            for (int b = Math.max(0, j - r); b <= Math.min(n - 1, j + r); b++) {
                if (elev[a * n + b] > top) {
                    top = elev[a * n + b];
                    ti = a;
                    tj = b;
                }
            }
        }
        return yaw(tj - j, ti - i);
    }

    /** Minimum (or maximum) over the (2r+1)^2 square around each sample: separable, so O(n^2 r). */
    private static float[] windowed(float[] v, int n, int r, boolean max) {
        float[] rows = new float[n * n], out = new float[n * n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                float m = max ? Float.NEGATIVE_INFINITY : Float.POSITIVE_INFINITY;
                for (int b = Math.max(0, j - r); b <= Math.min(n - 1, j + r); b++) {
                    m = max ? Math.max(m, v[i * n + b]) : Math.min(m, v[i * n + b]);
                }
                rows[i * n + j] = m;
            }
        }
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                float m = max ? Float.NEGATIVE_INFINITY : Float.POSITIVE_INFINITY;
                for (int a = Math.max(0, i - r); a <= Math.min(n - 1, i + r); a++) {
                    m = max ? Math.max(m, rows[a * n + j]) : Math.min(m, rows[a * n + j]);
                }
                out[i * n + j] = m;
            }
        }
        return out;
    }

    /**
     * The spawn block at or near (x, z) on the full-resolution terrain: the nearest dry column whose neighbours 4
     * blocks away are within 2 blocks of its height, else the nearest dry column, else (x, z) itself.
     */
    private static Spawn place(int x, int z, float yaw, String why) {
        int fallbackY = Integer.MIN_VALUE, fx = x, fz = z;
        try {
            for (int r = 0; r <= PLACE_RADIUS; r += 4) {
                for (int dz = -r; dz <= r; dz += 4) {
                    for (int dx = -r; dx <= r; dx += 4) {
                        if (Math.max(Math.abs(dx), Math.abs(dz)) != r) continue;
                        int px = x + dx, pz = z + dz;
                        int y = TerrainQuery.surfaceY(px, pz);
                        if (y < 64) continue;
                        if (fallbackY == Integer.MIN_VALUE) {
                            fallbackY = y;
                            fx = px;
                            fz = pz;
                        }
                        if (level(px, pz, y)) {
                            Spawn spawn = new Spawn(px, y, pz, yaw);
                            LOG.info("SpawnSelector: spawn at {} ({})", spawn, why);
                            return spawn;
                        }
                    }
                }
            }
        } catch (RuntimeException e) {
            LOG.error("SpawnSelector: terrain unavailable near ({}, {})", x, z, e);
        }
        Spawn spawn = new Spawn(fx, fallbackY == Integer.MIN_VALUE ? 64 : fallbackY, fz, yaw);
        LOG.info("SpawnSelector: spawn at {} ({}, no level ground nearby)", spawn, why);
        return spawn;
    }

    private static boolean level(int x, int z, int y) {
        int[][] around = {{4, 0}, {-4, 0}, {0, 4}, {0, -4}};
        for (int[] d : around) {
            int ny = TerrainQuery.surfaceY(x + d[0], z + d[1]);
            if (ny < 64 || Math.abs(ny - y) > 2) return false;
        }
        return true;
    }
}
