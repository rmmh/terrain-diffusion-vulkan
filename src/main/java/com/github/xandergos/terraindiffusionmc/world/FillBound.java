package com.github.xandergos.terraindiffusionmc.world;

/**
 * How high a chunk's terrain fill can place anything but air, so the fill can stop there instead of evaluating the
 * density and aquifer up to the build limit (our worlds are 800-2000 blocks tall; most of a column is air).
 *
 * <p>Exact, not a heuristic. Above the highest surface S of the chunk and a {@link #RING}-block ring around it, every
 * term of our final density (mc/datagen.py) is at most our surface density, which is negative there: vanilla's cave
 * terms only take minima with it, and the exact-surface correction S' - interpolated(S') is non-positive above every
 * cell corner's surface. A non-positive density is air unless the aquifer places fluid, and aquifer fluid levels are
 * capped by sea level and by the preliminary surface level (our surface) of aquifer grid points within 16 blocks.
 * {@link #MARGIN} covers the 8-block interpolation cells. Callers must not bound chunks that blend with old chunks or
 * that terrain-adapting structures (beardifier) reference.
 *
 * <p>{@code -Dterraindiffusion.fillBound=false} disables it (to compare against the full fill); {@code =verify}
 * fills everything and logs blocks the bound would have dropped.
 */
public final class FillBound {
    /** No bound: fill the whole column. */
    public static final int UNBOUNDED = Integer.MAX_VALUE;
    public static final boolean ENABLED = !"false".equals(System.getProperty("terraindiffusion.fillBound"));
    /** Compute the bound but fill everything, and log any non-air block above it (where supported: 26.3+). */
    public static final boolean VERIFY = "verify".equals(System.getProperty("terraindiffusion.fillBound"));
    private static final java.util.concurrent.atomic.AtomicLong CHECKED = new java.util.concurrent.atomic.AtomicLong();
    private static final java.util.concurrent.atomic.AtomicLong VIOLATIONS = new java.util.concurrent.atomic.AtomicLong();
    /** Aquifer grid points that can serve a block of the chunk lie within this many blocks of it. */
    private static final int RING = 16;
    /** Above the highest surface: one interpolation cell. */
    private static final int MARGIN = 8;

    private FillBound() {
    }

    /**
     * The highest block y that can be non-air in the chunk whose minimum corner is (chunkMinX, chunkMinZ), or
     * {@link #UNBOUNDED} (disabled, or terrain not available).
     */
    public static int top(int chunkMinX, int chunkMinZ, int seaLevel) {
        if (!ENABLED) return UNBOUNDED;
        int max = Integer.MIN_VALUE;
        for (int z = chunkMinZ - RING; z < chunkMinZ + 16 + RING; z++) {
            for (int x = chunkMinX - RING; x < chunkMinX + 16 + RING; x++) {
                int surface = TerrainQuery.surfaceY(x, z);
                if (surface == Integer.MIN_VALUE) return UNBOUNDED;
                if (surface > max) max = surface;
            }
        }
        // Solid blocks are y < surface; sea water y < seaLevel.
        return Math.max(max, seaLevel) + MARGIN;
    }

    /** Verify mode: one checked chunk with {@code violations} non-air blocks above its bound. */
    public static void verified(int chunkX, int chunkZ, int top, int violations) {
        long n = CHECKED.incrementAndGet();
        if (violations > 0) {
            VIOLATIONS.incrementAndGet();
            com.github.xandergos.terraindiffusionmc.Logs.get(FillBound.class).warn(
                    "Fill bound: chunk [{}, {}] has {} non-air blocks above y={}", chunkX, chunkZ, violations, top);
        }
        if (n % 256 == 0) {
            com.github.xandergos.terraindiffusionmc.Logs.get(FillBound.class).info(
                    "Fill bound verify: {} chunks checked, {} with blocks above the bound", n, VIOLATIONS.get());
        }
    }

    /**
     * Height in blocks of a fill from {@code minY} that covers block {@code top}, rounded up to whole sections (so to
     * whole interpolation cells too), at most {@code fullHeight}.
     */
    public static int height(int minY, int fullHeight, int top) {
        if (top == UNBOUNDED) return fullHeight;
        long h = ((long) top - minY + 1 + 15) / 16 * 16;
        return (int) Math.max(16, Math.min(fullHeight, h));
    }

    /** Cell count for a cell-based fill starting at cell {@code minCellY}, at most {@code cellCountY}. */
    public static int cells(int minCellY, int cellHeight, int cellCountY, int top) {
        if (top == UNBOUNDED) return cellCountY;
        long cells = Math.floorDiv((long) top - (long) minCellY * cellHeight, cellHeight) + 1;
        return (int) Math.max(1, Math.min(cellCountY, cells));
    }
}
