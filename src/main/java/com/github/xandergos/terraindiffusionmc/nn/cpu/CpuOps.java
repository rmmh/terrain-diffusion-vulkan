package com.github.xandergos.terraindiffusionmc.nn.cpu;

import com.github.xandergos.terraindiffusionmc.nn.ConvWeight;
import com.github.xandergos.terraindiffusionmc.nn.Modulation;
import com.github.xandergos.terraindiffusionmc.nn.Ops;
import com.github.xandergos.terraindiffusionmc.nn.Tensor;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.Future;

/**
 * Pure-Java CPU implementation of {@link Ops}. Used as the fallback when no Vulkan device is
 * available, and as the numerical reference for the GPU backend.
 *
 * <p>Convolutions use L1-blocked im2col + a 4x2 FMA micro-kernel with weights lazily packed as
 * {@code [cout/4][K][4]} so weight reads are contiguous and HotSpot C2 SuperWord auto-vectorizes
 * the inner loop to 256-bit AVX2 FMA instructions.
 */
public final class CpuOps implements Ops, AutoCloseable {

    private static final float SILU_SCALE = 1f / 0.596f;
    private static final int MAX_NR = 256;
    /** Target floats for packed B slice in L1d (24 KB leaves headroom for cBuf & weights in 32 KB L1d). */
    private static final int L1_B_FLOATS = 6 * 1024;
    private static final boolean PROFILE = Boolean.getBoolean("terraindiffusion.cpu.profile");

    private final ForkJoinPool pool;
    private final boolean ownsPool;
    private float[] prepBuf = new float[0];
    private final Map<Integer, ArrayDeque<float[]>> bufferPool = new HashMap<>();
    private final ThreadLocal<Scratch> scratchLocal = ThreadLocal.withInitial(Scratch::new);

    private long tPrep, tConv, tPixelNorm;
    private int nConv;

    private record ConcatView(Tensor a, float sa, Tensor b, float sb) {}

    /** Weights repacked as [cout/4][K][4] for full 4-channel blocks, followed by any tail rows as [rem][K]. */
    private record CpuWeight(float[] data, int cout, int Ktot) {}

    private static final class Scratch {
        float[][] B;
        int bRows, bLen;
        float[][] cBuf;
        int cRows, cLen;

        float[][] getB(int rows, int len) {
            if (B == null || bLen != len || bRows < rows) {
                B = new float[rows][len];
                bRows = rows;
                bLen = len;
            }
            return B;
        }

        float[][] getC(int rows, int len) {
            if (cBuf == null || cLen != len || cRows < rows) {
                cBuf = new float[rows][len];
                cRows = rows;
                cLen = len;
            } else {
                for (int i = 0; i < rows; i++) Arrays.fill(cBuf[i], 0f);
            }
            return cBuf;
        }
    }

    public CpuOps(int threads) {
        this.pool = new ForkJoinPool(Math.max(1, threads), p -> {
            var t = ForkJoinPool.defaultForkJoinWorkerThreadFactory.newThread(p);
            t.setName("terrain-diffusion-cpu-" + t.getPoolIndex());
            t.setDaemon(true);
            return t;
        }, null, false);
        this.ownsPool = true;
    }

    public static int defaultThreads() {
        String prop = System.getProperty("terraindiffusion.cpu.threads");
        if (prop != null && !prop.isBlank()) {
            return Math.max(1, Integer.parseInt(prop.trim()));
        }
        return Math.max(1, Runtime.getRuntime().availableProcessors() - 2);
    }

    @Override
    public void begin(Object key) {
        if (PROFILE) { tPrep = tConv = tPixelNorm = 0; nConv = 0; }
    }

    @Override
    public void end() {
        if (PROFILE) {
            System.out.printf("    [cpu profile] prep=%.1fms conv(%d)=%.1fms pnorm=%.1fms%n",
                    tPrep / 1e6, nConv, tConv / 1e6, tPixelNorm / 1e6);
        }
    }

    private float[] data(Tensor t) {
        if (t.payload instanceof float[] arr) return arr;
        if (t.payload instanceof ConcatView cv) {
            return (float[]) concat(cv.a, cv.sa, cv.b, cv.sb).payload;
        }
        throw new IllegalStateException("Unexpected tensor payload: " + t.payload);
    }

    private Tensor make(int n, int c, int h, int w) {
        int len = n * c * h * w;
        ArrayDeque<float[]> q = bufferPool.get(len);
        float[] buf = (q != null && !q.isEmpty()) ? q.pop() : new float[len];
        return new Tensor(n, c, h, w, buf);
    }

    @Override
    public void release(Tensor t) {
        if (t != null && t.payload instanceof float[] arr) {
            ArrayDeque<float[]> q = bufferPool.computeIfAbsent(arr.length, k -> new ArrayDeque<>());
            if (q.size() < 16) q.push(arr);
        }
    }

    /** Packs all conv weights into the CPU kernel layout and drops the raw copies to save heap. */
    public void prepare(com.github.xandergos.terraindiffusionmc.nn.UNet model) {
        for (ConvWeight w : model.convWeights()) {
            packedWeights(w);
            w.releaseHostData();
        }
    }

    private static float[] packedWeights(ConvWeight w) {
        if (w.backendData instanceof CpuWeight cw) return cw.data;
        int cout = w.cout, Ktot = w.cin * w.k * w.k;
        float[] src = w.data;
        float[] dst = new float[src.length];
        int m = 0;
        for (; m + 4 <= cout; m += 4) {
            int s0 = m * Ktot, s1 = s0 + Ktot, s2 = s1 + Ktot, s3 = s2 + Ktot;
            int d = m * Ktot;
            for (int k = 0; k < Ktot; k++) {
                dst[d]     = src[s0 + k];
                dst[d + 1] = src[s1 + k];
                dst[d + 2] = src[s2 + k];
                dst[d + 3] = src[s3 + k];
                d += 4;
            }
        }
        if (m < cout) {
            System.arraycopy(src, m * Ktot, dst, m * Ktot, (cout - m) * Ktot);
        }
        CpuWeight cw = new CpuWeight(dst, cout, Ktot);
        w.backendData = cw;
        return dst;
    }

    @Override
    public Tensor upload(float[] data, int n, int c, int h, int w) {
        if (data.length != n * c * h * w) throw new IllegalArgumentException("upload size mismatch");
        return new Tensor(n, c, h, w, data.clone());
    }

    @Override
    public float[] download(Tensor t) {
        return data(t).clone();
    }

    // ---------------------------------------------------------------------------------
    // Convolution (fused virtual concat, input SiLU, and modSilu / residual+clip epilogues)
    // ---------------------------------------------------------------------------------

    @Override
    public Tensor conv(Tensor x, ConvWeight w, boolean siluInput) {
        return convFused(x, w, siluInput, 0, null, 0, null, 0f, 0f, 0f);
    }

    @Override
    public Tensor modulation(float[] emb, int n, Modulation m) {
        float[] all = m.computeCpu(emb, n);
        return new Tensor(1, all.length, 1, 1, all);
    }

    @Override
    public Tensor convModSilu(Tensor x, ConvWeight w, boolean siluInput, Tensor scales, Modulation m, int segment) {
        int len = m.segLen[segment];
        if (len != w.cout) throw new IllegalArgumentException("modulation segment size mismatch");
        return convFused(x, w, siluInput, 1, data(scales), m.segStart[segment] * x.n, null, 0f, 0f, 0f);
    }

    @Override
    public Tensor convResidual(Tensor x, ConvWeight w, boolean siluInput, Tensor residual, float t, float clip) {
        float norm = (float) Math.sqrt((1 - t) * (1 - t) + t * t);
        float wa = (1 - t) / norm, wb = t / norm;
        return convFused(x, w, siluInput, 2, null, 0, data(residual), wa, wb, clip);
    }

    @Override
    public Tensor concatView(Tensor a, float sa, Tensor b, float sb) {
        if (a.n != b.n || a.h != b.h || a.w != b.w) throw new IllegalArgumentException("concat shape mismatch");
        return new Tensor(a.n, a.c + b.c, a.h, a.w, new ConcatView(a, sa, b, sb));
    }

    /**
     * Fused convolution: optional virtual concat + optional input mp_silu + conv + optional epilogue.
     * epi == 0: none; epi == 1: modSilu (scales at scaleOff); epi == 2: mpSum(res, y) + clip.
     */
    private Tensor convFused(Tensor x, ConvWeight w, boolean siluInput,
                             int epi, float[] scales, int scaleOff,
                             float[] res, float wa, float wb, float clip) {
        if (x.c != w.cin) throw new IllegalArgumentException("conv " + w.name + ": cin " + x.c + " != " + w.cin);
        int n = x.n, H = x.h, W = x.w, cin = x.c, cout = w.cout, k = w.k;
        int HW = H * W;
        int NP = n * HW;
        int pad = k / 2;
        int Wp = W + 2 * pad, Hp = H + 2 * pad;
        int taps = k * k;
        int Ktot = cin * taps;

        long t0 = PROFILE ? System.nanoTime() : 0;
        final float[] in;
        boolean directUnpadded = (k == 1 && !siluInput && !(x.payload instanceof ConcatView));
        if (directUnpadded) {
            in = (float[]) x.payload;
        } else {
            int needed = n * cin * Hp * Wp;
            if (prepBuf.length < needed) prepBuf = new float[needed];
            in = prepBuf;
            if (x.payload instanceof ConcatView cv) {
                float[] srcA = data(cv.a), srcB = data(cv.b);
                int cA = cv.a.c, cB = cv.b.c;
                float sA = cv.sa, sB = cv.sb;
                parallelFor(n * cin, idx -> {
                    int b = idx / cin, c = idx - b * cin;
                    int dOff = idx * Hp * Wp;
                    if (c < cA) {
                        copyAndActivate(srcA, (b * cA + c) * HW, in, dOff, H, W, Hp, Wp, pad, sA, siluInput);
                    } else {
                        copyAndActivate(srcB, (b * cB + (c - cA)) * HW, in, dOff, H, W, Hp, Wp, pad, sB, siluInput);
                    }
                });
            } else {
                float[] src = (float[]) x.payload;
                parallelFor(n * cin, idx -> {
                    copyAndActivate(src, idx * HW, in, idx * Hp * Wp, H, W, Hp, Wp, pad, 1f, siluInput);
                });
            }
        }
        long t1 = PROFILE ? System.nanoTime() : 0;
        if (PROFILE) tPrep += t1 - t0;

        Tensor out = make(n, cout, H, W);
        float[] dst = (float[]) out.payload;
        float[] pw = packedWeights(w);

        int threads = pool.getParallelism();
        // Tile over all NP = n * H * W pixels together so small maps (e.g. 8x8 at B=3 -> 192 pixels)
        // share a single pass over the weights instead of reading weights n separate times.
        int nr = Math.min(MAX_NR, NP);
        int totalTiles = (NP + nr - 1) / nr;

        // If spatial tiles alone don't saturate all threads, split cout across threads.
        int coSplits = 1;
        if (totalTiles < threads && cout >= 8) {
            int want = (threads + totalTiles - 1) / totalTiles;
            coSplits = Math.min(cout / 4, want);
        }
        int coPerSplit = (((cout + coSplits - 1) / coSplits) + 3) & ~3;
        coSplits = (cout + coPerSplit - 1) / coPerSplit;

        // Choose K block size so B[kb][nr] fits in L1d (24 KB), rounded to even for k4x2.
        int kb = Math.max(8, (L1_B_FLOATS / Math.max(1, nr)) & ~1);

        final int fNr = nr, fCoSplits = coSplits, fCoPerSplit = coPerSplit, fKb = kb;
        parallelFor(totalTiles * coSplits, task -> {
            int cs = task % fCoSplits;
            int tile = task / fCoSplits;
            int p0 = tile * fNr;
            int len = Math.min(fNr, NP - p0);
            int m0 = cs * fCoPerSplit;
            int m1 = Math.min(cout, m0 + fCoPerSplit);
            int mc = m1 - m0;

            Scratch sc = scratchLocal.get();
            float[][] B = sc.getB(fKb, len);
            float[][] cBuf = sc.getC(mc, len);

            for (int k0 = 0; k0 < Ktot; k0 += fKb) {
                int kLen = Math.min(fKb, Ktot - k0);
                packBChunk(in, B, p0, len, cin, H, W, HW, Hp, Wp, k, taps, k0, kLen);
                gemmBlock(pw, Ktot, B, cBuf, m0, m1, k0, kLen);
            }
            writeEpilogue(cBuf, m0, m1, dst, cout, HW, p0, len, epi, scales, scaleOff, res, wa, wb, clip);
        });
        if (PROFILE) { tConv += System.nanoTime() - t1; nConv++; }
        return out;
    }

    /** Fast mp_silu(v) = v / (1 + exp(-v)) / 0.596 using a minimax degree-4 2^f polynomial (rel err ~1e-6). */
    private static float mpSiluFast(float v) {
        if (v < -20f) return 0f;
        if (v > 20f) return v * SILU_SCALE;
        float t = -v * 1.44269504f;
        int n = (int) t;
        if (t < n) n--;
        float f = t - n;
        float p = Math.fma(f, Math.fma(f, Math.fma(f, Math.fma(f, 0.009618129f, 0.055504109f), 0.240226507f), 0.693147181f), 1.0f);
        float e = Float.intBitsToFloat((n + 127) << 23) * p;
        return v / (1f + e) * SILU_SCALE;
    }

    private static void copyAndActivate(float[] src, int so, float[] dst, int dOff,
                                        int H, int W, int Hp, int Wp, int pad, float scale, boolean silu) {
        if (pad > 0) {
            Arrays.fill(dst, dOff, dOff + pad * Wp, 0f);
            Arrays.fill(dst, dOff + (H + pad) * Wp, dOff + Hp * Wp, 0f);
        }
        if (!silu && scale == 1f) {
            if (pad == 0) {
                System.arraycopy(src, so, dst, dOff, H * W);
            } else {
                for (int y = 0; y < H; y++) {
                    int row = dOff + (y + pad) * Wp;
                    for (int p = 0; p < pad; p++) { dst[row + p] = 0f; dst[row + pad + W + p] = 0f; }
                    System.arraycopy(src, so + y * W, dst, row + pad, W);
                }
            }
            return;
        }
        if (!silu) {
            for (int y = 0; y < H; y++) {
                int row = dOff + (y + pad) * Wp;
                for (int p = 0; p < pad; p++) { dst[row + p] = 0f; dst[row + pad + W + p] = 0f; }
                int s = so + y * W, d = row + pad;
                for (int x = 0; x < W; x++) dst[d + x] = src[s + x] * scale;
            }
            return;
        }
        if (scale == 1f) {
            for (int y = 0; y < H; y++) {
                int row = dOff + (y + pad) * Wp;
                for (int p = 0; p < pad; p++) { dst[row + p] = 0f; dst[row + pad + W + p] = 0f; }
                int s = so + y * W, d = row + pad;
                for (int x = 0; x < W; x++) dst[d + x] = mpSiluFast(src[s + x]);
            }
        } else {
            for (int y = 0; y < H; y++) {
                int row = dOff + (y + pad) * Wp;
                for (int p = 0; p < pad; p++) { dst[row + p] = 0f; dst[row + pad + W + p] = 0f; }
                int s = so + y * W, d = row + pad;
                for (int x = 0; x < W; x++) dst[d + x] = mpSiluFast(src[s + x] * scale);
            }
        }
    }

    private static void packBChunk(float[] in, float[][] B, int p0, int len,
                                   int cin, int H, int W, int HW, int Hp, int Wp, int k, int taps, int k0, int kLen) {
        int plane = Hp * Wp;
        int imgStride = cin * plane;
        int b0 = p0 / HW;
        int yx0 = p0 - b0 * HW;
        if (k == 1) {
            if (yx0 + len <= HW) {
                int base = b0 * imgStride + yx0;
                for (int kk = 0; kk < kLen; kk++) {
                    System.arraycopy(in, base + (k0 + kk) * plane, B[kk], 0, len);
                }
            } else {
                for (int kk = 0; kk < kLen; kk++) {
                    int ci = k0 + kk;
                    float[] bRow = B[kk];
                    int rem = len, dst = 0, b = b0, yx = yx0;
                    while (rem > 0) {
                        int take = Math.min(rem, HW - yx);
                        System.arraycopy(in, b * imgStride + ci * plane + yx, bRow, dst, take);
                        dst += take; rem -= take; b++; yx = 0;
                    }
                }
            }
            return;
        }
        int y0 = yx0 / W, x0 = yx0 - y0 * W;
        if (yx0 + len <= HW) {
            int imgBase = b0 * imgStride;
            for (int kk = 0; kk < kLen; kk++) {
                int kidx = k0 + kk;
                int ci = kidx / taps;
                int t = kidx - ci * taps;
                int ky = t / k, kx = t - ky * k;
                int inBase = imgBase + ci * plane;
                float[] bRow = B[kk];
                int rem = len, dst = 0, y = y0, x = x0;
                while (rem > 0) {
                    int take = Math.min(rem, W - x);
                    System.arraycopy(in, inBase + (y + ky) * Wp + (x + kx), bRow, dst, take);
                    dst += take; rem -= take; x = 0; y++;
                }
            }
        } else {
            for (int kk = 0; kk < kLen; kk++) {
                int kidx = k0 + kk;
                int ci = kidx / taps;
                int t = kidx - ci * taps;
                int ky = t / k, kx = t - ky * k;
                float[] bRow = B[kk];
                int rem = len, dst = 0, b = b0, y = y0, x = x0;
                while (rem > 0) {
                    int inBase = b * imgStride + ci * plane;
                    int rowsLeft = H - y;
                    while (rem > 0 && rowsLeft > 0) {
                        int take = Math.min(rem, W - x);
                        System.arraycopy(in, inBase + (y + ky) * Wp + (x + kx), bRow, dst, take);
                        dst += take; rem -= take; x = 0; y++; rowsLeft--;
                    }
                    b++; y = 0; x = 0;
                }
            }
        }
    }

    private static void gemmBlock(float[] pw, int Ktot, float[][] B, float[][] cBuf,
                                  int mStart, int mEnd, int k0, int kLen) {
        int m = mStart;
        for (; m + 4 <= mEnd; m += 4) {
            float[] r0 = cBuf[m - mStart], r1 = cBuf[m - mStart + 1];
            float[] r2 = cBuf[m - mStart + 2], r3 = cBuf[m - mStart + 3];
            int p = m * Ktot + k0 * 4;
            int kk = 0;
            for (; kk + 2 <= kLen; kk += 2) {
                k4x2(r0, r1, r2, r3, B[kk], B[kk + 1],
                     pw[p],     pw[p + 4],
                     pw[p + 1], pw[p + 5],
                     pw[p + 2], pw[p + 6],
                     pw[p + 3], pw[p + 7]);
                p += 8;
            }
            for (; kk < kLen; kk++) {
                k4x1(r0, r1, r2, r3, B[kk], pw[p], pw[p + 1], pw[p + 2], pw[p + 3]);
                p += 4;
            }
        }
        for (; m < mEnd; m++) {
            float[] r0 = cBuf[m - mStart];
            int a0 = m * Ktot + k0;
            int kk = 0;
            for (; kk + 4 <= kLen; kk += 4) {
                k1x4(r0, B[kk], B[kk + 1], B[kk + 2], B[kk + 3],
                     pw[a0 + kk], pw[a0 + kk + 1], pw[a0 + kk + 2], pw[a0 + kk + 3]);
            }
            for (; kk < kLen; kk++) k1x1(r0, B[kk], pw[a0 + kk]);
        }
    }

    private static void writeEpilogue(float[][] cBuf, int mStart, int mEnd, float[] dst,
                                      int cout, int HW, int p0, int len,
                                      int epi, float[] scales, int scaleOff,
                                      float[] res, float wa, float wb, float clip) {
        int b0 = p0 / HW;
        int yx0 = p0 - b0 * HW;
        int rem = len, srcPos = 0, b = b0, yx = yx0;
        while (rem > 0) {
            int take = Math.min(rem, HW - yx);
            if (epi == 0) {
                for (int m = mStart; m < mEnd; m++) {
                    System.arraycopy(cBuf[m - mStart], srcPos, dst, (b * cout + m) * HW + yx, take);
                }
            } else if (epi == 1) {
                for (int m = mStart; m < mEnd; m++) {
                    float sc = scales[scaleOff + b * cout + m];
                    float[] row = cBuf[m - mStart];
                    int dOff = (b * cout + m) * HW + yx;
                    for (int j = 0; j < take; j++) {
                        dst[dOff + j] = mpSiluFast(row[srcPos + j] * sc);
                    }
                }
            } else {
                for (int m = mStart; m < mEnd; m++) {
                    float[] row = cBuf[m - mStart];
                    int off = (b * cout + m) * HW + yx;
                    if (clip > 0f) {
                        for (int j = 0; j < take; j++) {
                            float v = Math.fma(row[srcPos + j], wb, res[off + j] * wa);
                            dst[off + j] = Math.max(-clip, Math.min(clip, v));
                        }
                    } else {
                        for (int j = 0; j < take; j++) {
                            dst[off + j] = Math.fma(row[srcPos + j], wb, res[off + j] * wa);
                        }
                    }
                }
            }
            srcPos += take;
            rem -= take;
            b++;
            yx = 0;
        }
    }

    // --- AVX2-FMA auto-vectorizable micro-kernels (0-offset separate arrays, under C2 unroll limit) ---

    private static void k4x2(float[] c0, float[] c1, float[] c2, float[] c3, float[] b0, float[] b1,
                             float w00, float w01, float w10, float w11, float w20, float w21, float w30, float w31) {
        for (int j = 0; j < c0.length; j++) {
            float v0 = b0[j], v1 = b1[j];
            c0[j] = Math.fma(w01, v1, Math.fma(w00, v0, c0[j]));
            c1[j] = Math.fma(w11, v1, Math.fma(w10, v0, c1[j]));
            c2[j] = Math.fma(w21, v1, Math.fma(w20, v0, c2[j]));
            c3[j] = Math.fma(w31, v1, Math.fma(w30, v0, c3[j]));
        }
    }

    private static void k4x1(float[] c0, float[] c1, float[] c2, float[] c3, float[] b0,
                             float w0, float w1, float w2, float w3) {
        for (int j = 0; j < c0.length; j++) {
            float v0 = b0[j];
            c0[j] = Math.fma(w0, v0, c0[j]);
            c1[j] = Math.fma(w1, v0, c1[j]);
            c2[j] = Math.fma(w2, v0, c2[j]);
            c3[j] = Math.fma(w3, v0, c3[j]);
        }
    }

    private static void k1x4(float[] c0, float[] b0, float[] b1, float[] b2, float[] b3,
                             float w0, float w1, float w2, float w3) {
        for (int j = 0; j < c0.length; j++) {
            c0[j] = Math.fma(w3, b3[j], Math.fma(w2, b2[j], Math.fma(w1, b1[j], Math.fma(w0, b0[j], c0[j]))));
        }
    }

    private static void k1x1(float[] c0, float[] b0, float w0) {
        for (int j = 0; j < c0.length; j++) {
            c0[j] = Math.fma(w0, b0[j], c0[j]);
        }
    }

    // ---------------------------------------------------------------------------------
    // Elementwise / reshaping ops
    // ---------------------------------------------------------------------------------

    @Override
    public Tensor modSilu(Tensor x, float[] scale) {
        if (scale.length != x.n * x.c) throw new IllegalArgumentException("modSilu scale size mismatch");
        Tensor out = make(x.n, x.c, x.h, x.w);
        float[] s = data(x), d = (float[]) out.payload;
        int hw = x.plane();
        parallelFor(x.n * x.c, idx -> {
            float sc = scale[idx];
            int o = idx * hw;
            for (int i = 0; i < hw; i++) d[o + i] = mpSiluFast(s[o + i] * sc);
        });
        return out;
    }

    @Override
    public Tensor pixelNorm(Tensor x) {
        long t0 = PROFILE ? System.nanoTime() : 0;
        Tensor out = make(x.n, x.c, x.h, x.w);
        float[] s = data(x), d = (float[]) out.payload;
        int hw = x.plane(), C = x.c;
        float alpha = (float) Math.sqrt(1.0 / C);
        int chunk = Math.min(hw, 256);
        int chunks = (hw + chunk - 1) / chunk;
        parallelFor(x.n * chunks, task -> {
            int b = task / chunks;
            int p0 = (task - b * chunks) * chunk;
            int len = Math.min(chunk, hw - p0);
            float[] ss = new float[len];
            int base = b * C * hw + p0;
            for (int c = 0; c < C; c++) {
                int o = base + c * hw;
                for (int i = 0; i < len; i++) {
                    float v = s[o + i];
                    ss[i] = Math.fma(v, v, ss[i]);
                }
            }
            for (int i = 0; i < len; i++) ss[i] = 1f / (1e-4f + (float) Math.sqrt(ss[i]) * alpha);
            for (int c = 0; c < C; c++) {
                int o = base + c * hw;
                for (int i = 0; i < len; i++) d[o + i] = s[o + i] * ss[i];
            }
        });
        if (PROFILE) tPixelNorm += System.nanoTime() - t0;
        return out;
    }

    @Override
    public Tensor mpSum(Tensor a, Tensor b, float t, float clip) {
        if (a.numel() != b.numel()) throw new IllegalArgumentException("mpSum shape mismatch " + a + " " + b);
        Tensor out = make(a.n, a.c, a.h, a.w);
        float[] x = data(a), y = data(b), d = (float[]) out.payload;
        float norm = (float) Math.sqrt((1 - t) * (1 - t) + t * t);
        float wa = (1 - t) / norm, wb = t / norm;
        int hw = a.plane();
        parallelFor(a.n * a.c, idx -> {
            int o = idx * hw;
            if (clip > 0) {
                for (int i = 0; i < hw; i++) {
                    float v = Math.fma(y[o + i], wb, x[o + i] * wa);
                    d[o + i] = Math.max(-clip, Math.min(clip, v));
                }
            } else {
                for (int i = 0; i < hw; i++) d[o + i] = Math.fma(y[o + i], wb, x[o + i] * wa);
            }
        });
        return out;
    }

    @Override
    public Tensor down2(Tensor x) {
        int H = x.h / 2, W = x.w / 2;
        Tensor out = make(x.n, x.c, H, W);
        float[] s = data(x), d = (float[]) out.payload;
        parallelFor(x.n * x.c, idx -> {
            int so = idx * x.h * x.w, dOff = idx * H * W;
            for (int y = 0; y < H; y++)
                for (int xx = 0; xx < W; xx++)
                    d[dOff + y * W + xx] = s[so + (2 * y) * x.w + 2 * xx];
        });
        return out;
    }

    @Override
    public Tensor up2(Tensor x) {
        int H = x.h * 2, W = x.w * 2;
        Tensor out = make(x.n, x.c, H, W);
        float[] s = data(x), d = (float[]) out.payload;
        parallelFor(x.n * x.c, idx -> {
            int so = idx * x.h * x.w, dOff = idx * H * W;
            for (int y = 0; y < H; y++)
                for (int xx = 0; xx < W; xx++)
                    d[dOff + y * W + xx] = s[so + (y >> 1) * x.w + (xx >> 1)];
        });
        return out;
    }

    @Override
    public Tensor concat(Tensor a, float sa, Tensor b, float sb) {
        if (a.n != b.n || a.h != b.h || a.w != b.w) throw new IllegalArgumentException("concat shape mismatch");
        int C = a.c + b.c, hw = a.plane();
        Tensor out = make(a.n, C, a.h, a.w);
        float[] x = data(a), y = data(b), d = (float[]) out.payload;
        parallelFor(a.n * C, idx -> {
            int bn = idx / C, c = idx % C;
            int dOff = idx * hw;
            if (c < a.c) {
                int so = (bn * a.c + c) * hw;
                for (int i = 0; i < hw; i++) d[dOff + i] = x[so + i] * sa;
            } else {
                int so = (bn * b.c + (c - a.c)) * hw;
                for (int i = 0; i < hw; i++) d[dOff + i] = y[so + i] * sb;
            }
        });
        return out;
    }

    @Override
    public Tensor attention(Tensor qkv, int heads) {
        int C = qkv.c / 3, cph = C / heads, P = qkv.plane(), n = qkv.n;
        Tensor out = make(n, C, qkv.h, qkv.w);
        float[] s = data(qkv), d = (float[]) out.payload;
        float alpha = (float) Math.sqrt(1.0 / cph);
        float invSqrt = (float) (1 / Math.sqrt(cph));
        parallelFor(n * heads, task -> {
            int b = task / heads, hd = task % heads;
            float[][] qkvn = new float[3][cph * P];
            for (int sIdx = 0; sIdx < 3; sIdx++) {
                float[] dstArr = qkvn[sIdx];
                for (int c = 0; c < cph; c++) {
                    int ch = hd * cph * 3 + c * 3 + sIdx;
                    System.arraycopy(s, (b * qkv.c + ch) * P, dstArr, c * P, P);
                }
                for (int p = 0; p < P; p++) {
                    float ss = 0;
                    for (int c = 0; c < cph; c++) ss += dstArr[c * P + p] * dstArr[c * P + p];
                    float inv = 1f / (1e-4f + (float) Math.sqrt(ss) * alpha);
                    for (int c = 0; c < cph; c++) dstArr[c * P + p] *= inv;
                }
            }
            float[] q = qkvn[0], kk = qkvn[1], v = qkvn[2];
            float[] logits = new float[P];
            for (int qi = 0; qi < P; qi++) {
                float max = Float.NEGATIVE_INFINITY;
                for (int ki = 0; ki < P; ki++) {
                    float dot = 0;
                    for (int c = 0; c < cph; c++) dot += q[c * P + qi] * kk[c * P + ki];
                    dot *= invSqrt;
                    logits[ki] = dot;
                    max = Math.max(max, dot);
                }
                float sum = 0;
                for (int ki = 0; ki < P; ki++) {
                    logits[ki] = (float) Math.exp(logits[ki] - max);
                    sum += logits[ki];
                }
                float invSum = 1f / sum;
                for (int c = 0; c < cph; c++) {
                    float acc = 0;
                    for (int ki = 0; ki < P; ki++) acc += logits[ki] * v[c * P + ki];
                    d[(b * C + hd * cph + c) * P + qi] = acc * invSum;
                }
            }
        });
        return out;
    }

    // ---------------------------------------------------------------------------------

    private interface IntBody {
        void run(int i);
    }

    private void parallelFor(int count, IntBody body) {
        if (count <= 0) return;
        int parts = Math.min(count, pool.getParallelism() * 4);
        if (parts <= 1) {
            for (int i = 0; i < count; i++) body.run(i);
            return;
        }
        List<Future<?>> futures = new ArrayList<>(parts);
        for (int p = 0; p < parts; p++) {
            int from = (int) ((long) count * p / parts);
            int to = (int) ((long) count * (p + 1) / parts);
            futures.add(pool.submit(() -> {
                for (int i = from; i < to; i++) body.run(i);
            }));
        }
        try {
            for (Future<?> f : futures) f.get();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new RuntimeException("Interrupted during CPU inference", e);
        } catch (ExecutionException e) {
            Throwable c = e.getCause();
            if (c instanceof RuntimeException re) throw re;
            if (c instanceof Error err) throw err;
            throw new RuntimeException(c);
        }
    }

    @Override
    public void close() {
        bufferPool.clear();
        prepBuf = new float[0];
        if (ownsPool) pool.shutdownNow();
    }
}
