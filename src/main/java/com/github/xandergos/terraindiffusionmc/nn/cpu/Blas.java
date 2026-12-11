package com.github.xandergos.terraindiffusionmc.nn.cpu;

import com.github.xandergos.terraindiffusionmc.Logs;
import com.sun.jna.Function;
import com.sun.jna.Memory;
import com.sun.jna.NativeLibrary;
import com.sun.jna.Platform;
import com.sun.jna.Pointer;
import org.slf4j.Logger;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Single-precision GEMM through a system CBLAS, called with JNA (no native code of our own).
 *
 * <ul>
 *   <li>macOS: Apple Accelerate ({@code cblas_sgemm} runs on the AMX matrix units on Apple Silicon).</li>
 *   <li>Linux / Windows: OpenBLAS (also Intel MKL or BLIS) if one is installed.</li>
 * </ul>
 *
 * Under {@code auto}, only a library that identifies itself as an optimized BLAS is used, because the reference
 * netlib CBLAS that many Linux systems ship as {@code libcblas.so} is far slower than the Java kernel. An explicit
 * library path is used whatever it is. Both the plain and the {@code scipy_}-prefixed / ILP64 ({@code 64_}-suffixed)
 * symbol sets of the scipy-openblas wheels are recognized.
 */
public final class Blas {
    private static final Logger LOG = Logs.get(Blas.class);

    /** Accelerate's umbrella framework; on macOS 11+ it lives in the dyld shared cache, which dlopen still finds. */
    static final String ACCELERATE = "/System/Library/Frameworks/Accelerate.framework/Accelerate";

    private static final int ROW_MAJOR = 101, NO_TRANS = 111;

    private final Function sgemm;
    private final boolean ilp64;
    private final String description;
    /** openblas_set_num_threads / MKL_Set_Num_Threads / bli_thread_set_num_threads, or null (Accelerate). */
    private final Function setThreads;

    private Blas(Function sgemm, boolean ilp64, String description, Function setThreads) {
        this.sgemm = sgemm;
        this.ilp64 = ilp64;
        this.description = description;
        this.setThreads = setThreads;
    }

    /** E.g. "Accelerate" or "OpenBLAS 0.3.28 (libopenblas.so.0)". */
    public String description() {
        return description;
    }

    /**
     * {@code C[M][N] = A[M][K] * B[K][N] (+ C if accumulate)}, all row-major with leading dimensions lda/ldb/ldc.
     * The pointers must stay valid for the duration of the call (JNA {@link Memory} or slices of it).
     */
    public void sgemm(int M, int N, int K, Pointer A, int lda, Pointer B, int ldb, boolean accumulate, Pointer C, int ldc) {
        float beta = accumulate ? 1f : 0f;
        if (ilp64) {
            sgemm.invokeVoid(new Object[]{ROW_MAJOR, NO_TRANS, NO_TRANS, (long) M, (long) N, (long) K, 1f,
                    A, (long) lda, B, (long) ldb, beta, C, (long) ldc});
        } else {
            sgemm.invokeVoid(new Object[]{ROW_MAJOR, NO_TRANS, NO_TRANS, M, N, K, 1f, A, lda, B, ldb, beta, C, ldc});
        }
    }

    /**
     * Loads a BLAS according to {@code setting}: "off" returns null; "auto" returns the platform's optimized BLAS
     * or null if none is found; "on" is the same but throws if none is found; anything else is a library path or
     * name to load (throws if it can't be loaded).
     */
    public static Blas load(String setting) {
        String s = setting == null ? "auto" : setting.trim();
        String lower = s.toLowerCase(Locale.ROOT);
        switch (lower) {
            case "", "auto", "true", "on" -> {
                Blas b = loadPlatformDefault();
                if (b == null && (lower.equals("on") || lower.equals("true"))) {
                    throw new IllegalStateException("cpu_blas=on but no optimized BLAS was found ("
                            + (Platform.isMac() ? "Accelerate failed to load" : "install OpenBLAS, or give its path")
                            + ")");
                }
                return b;
            }
            case "off", "false", "none", "java" -> {
                return null;
            }
            default -> {
                Blas b = tryLoad(s, false);
                if (b == null) throw new IllegalStateException("cpu_blas: could not use '" + s + "' as a CBLAS library");
                return b;
            }
        }
    }

    private static Blas loadPlatformDefault() {
        List<String> candidates = new ArrayList<>();
        if (Platform.isMac()) {
            candidates.add(ACCELERATE);
            // Homebrew / MacPorts OpenBLAS, only if Accelerate somehow failed.
            candidates.add("/opt/homebrew/opt/openblas/lib/libopenblas.dylib");
            candidates.add("/usr/local/opt/openblas/lib/libopenblas.dylib");
        } else if (Platform.isWindows()) {
            candidates.add("libopenblas");
            candidates.add("openblas");
            candidates.add("mkl_rt.2");
            candidates.add("mkl_rt");
        } else {
            // Fedora splits OpenBLAS into openblasp (pthreads) / openblaso (OpenMP) / openblas (serial).
            candidates.add("libopenblasp.so.0");
            candidates.add("libopenblaso.so.0");
            candidates.add("libopenblas.so.0");
            candidates.add("openblas");
            candidates.add("libmkl_rt.so.3");
            candidates.add("libmkl_rt.so.2");
            candidates.add("mkl_rt");
            candidates.add("libblis.so.4");
            candidates.add("blis");
            // Debian/Ubuntu alternatives may point libcblas/libblas at OpenBLAS; accepted only if it identifies as such.
            candidates.add("libcblas.so.3");
            candidates.add("libblas.so.3");
        }
        for (String c : candidates) {
            Blas b = tryLoad(c, true);
            if (b != null) return b;
        }
        return null;
    }

    /** Symbol naming schemes: plain, scipy-openblas32 ("scipy_"), scipy-openblas64 / ILP64 builds ("64_" suffix). */
    private record Scheme(String prefix, String suffix, boolean ilp64) {
        String name(String base) {
            return prefix + base + suffix;
        }
    }

    private static final Scheme[] SCHEMES = {
            new Scheme("", "", false),
            new Scheme("scipy_", "", false),
            new Scheme("scipy_", "64_", true),
            new Scheme("", "64_", true),
    };

    private static Blas tryLoad(String name, boolean requireOptimized) {
        NativeLibrary lib;
        try {
            lib = NativeLibrary.getInstance(name);
        } catch (Throwable t) {
            LOG.debug("BLAS candidate {} not loadable: {}", name, t.toString());
            return null;
        }
        for (Scheme sc : SCHEMES) {
            Function sgemm = find(lib, sc.name("cblas_sgemm"));
            if (sgemm == null) continue;
            String kind = identify(lib, sc, name);
            if (kind == null && requireOptimized) {
                LOG.debug("BLAS candidate {} has cblas_sgemm but isn't a known optimized BLAS; skipped", name);
                return null;
            }
            if (kind == null) kind = "CBLAS";
            Function threadsFn = find(lib, sc.name("openblas_set_num_threads"));
            if (threadsFn == null) threadsFn = find(lib, "MKL_Set_Num_Threads");
            if (threadsFn == null) threadsFn = find(lib, "bli_thread_set_num_threads");
            Blas b = new Blas(sgemm, sc.ilp64, kind + " (" + (lib.getFile() != null ? lib.getFile() : name)
                    + (sc.ilp64 ? ", ILP64" : "") + ")", threadsFn);
            if (!b.selfTest()) {
                LOG.warn("BLAS {} failed its self-test; not used", b.description);
                return null;
            }
            return b;
        }
        return null;
    }

    private static Function find(NativeLibrary lib, String symbol) {
        try {
            return lib.getFunction(symbol);
        } catch (UnsatisfiedLinkError e) {
            return null;
        }
    }

    /** Name of the optimized BLAS {@code lib} is, or null if it isn't recognizably one. */
    private static String identify(NativeLibrary lib, Scheme sc, String name) {
        if (name.equals(ACCELERATE)) return "Accelerate";
        Function cfg = find(lib, sc.name("openblas_get_config"));
        if (cfg != null) {
            try {
                return "OpenBLAS " + cfg.invokeString(new Object[0], false).trim();
            } catch (Throwable t) {
                return "OpenBLAS";
            }
        }
        if (find(lib, "mkl_get_version_string") != null || find(lib, "MKL_Get_Version_String") != null) return "Intel MKL";
        if (find(lib, "bli_info_get_version_str") != null) return "BLIS";
        // vecLib-style Accelerate loaded by another name.
        if (find(lib, "vDSP_mmul") != null) return "Accelerate";
        return null;
    }

    /**
     * Sets the library's own (process-wide) thread count, where it has an API for it (OpenBLAS, MKL, BLIS;
     * Accelerate manages its threads itself). Returns false if it couldn't be set.
     */
    public boolean setThreads(int threads) {
        Function f = setThreads;
        if (f == null || threads <= 0) return false;
        try {
            // openblas_set_num_threads takes int even in ILP64 builds; bli_thread_set_num_threads takes dim_t (64-bit),
            // passing an int there leaves the upper half of the register undefined, so widen it.
            if (f.getName().startsWith("bli_")) f.invokeVoid(new Object[]{(long) threads});
            else f.invokeVoid(new Object[]{threads});
            return true;
        } catch (Throwable t) {
            LOG.debug("Could not set BLAS threads: {}", t.toString());
            return false;
        }
    }

    /** Multiplies two small odd-sized matrices and compares with a Java product (catches ABI mix-ups). */
    private boolean selfTest() {
        int M = 5, N = 7, K = 3;
        float[] a = new float[M * K], b = new float[K * N], c = new float[M * N];
        for (int i = 0; i < a.length; i++) a[i] = (i % 7) - 3;
        for (int i = 0; i < b.length; i++) b[i] = (i % 5) * 0.5f - 1;
        Memory ma = new Memory(4L * a.length), mb = new Memory(4L * b.length), mc = new Memory(4L * c.length);
        ma.write(0, a, 0, a.length);
        mb.write(0, b, 0, b.length);
        mc.write(0, new float[c.length], 0, c.length);
        try {
            sgemm(M, N, K, ma, K, mb, N, false, mc, N);
            sgemm(M, N, K, ma, K, mb, N, true, mc, N); // accumulate: result doubles
        } catch (Throwable t) {
            LOG.warn("BLAS self-test call failed: {}", t.toString());
            return false;
        }
        mc.read(0, c, 0, c.length);
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                float ref = 0;
                for (int k = 0; k < K; k++) ref += a[i * K + k] * b[k * N + j];
                if (Math.abs(c[i * N + j] - 2 * ref) > 1e-4f) return false;
            }
        }
        return true;
    }
}
