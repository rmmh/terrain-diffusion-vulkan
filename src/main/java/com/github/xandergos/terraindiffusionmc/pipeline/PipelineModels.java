package com.github.xandergos.terraindiffusionmc.pipeline;

import com.github.xandergos.terraindiffusionmc.Logs;
import org.slf4j.Logger;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

/**
 * Holds the three diffusion models used by WorldPipeline. Loaded once at mod init
 * and shared across pipeline instances. Load runs on a background thread so
 * the game thread is not blocked during startup.
 */
public final class PipelineModels implements AutoCloseable {

    private static final Logger LOG = Logs.get(PipelineModels.class);

    private static volatile PipelineModels INSTANCE;
    private static volatile CountDownLatch loadDone;
    private static volatile boolean loadStarted;
    private static volatile Throwable loadFailure;

    private final NnModel coarseModel;
    private final NnModel baseModel;
    private final NnModel decoderModel;

    /** Starts loading models on a background thread. Returns immediately. */
    public static synchronized void load() {
        if (INSTANCE != null) return;
        if (loadStarted) return;
        loadStarted = true;
        loadFailure = null;
        loadDone = new CountDownLatch(1);
        // This load's own latch: a retry after a failure replaces loadDone, and must not be counted down by us.
        final CountDownLatch latch = loadDone;
        Thread t = new Thread(() -> {
            try {
                LOG.info("Loading terrain-diffusion ML models (background)...");
                long start = System.currentTimeMillis();
                INSTANCE = new PipelineModels();
                long elapsed = System.currentTimeMillis() - start;
                LOG.info("Terrain-diffusion ML models loaded in {} ms", elapsed);
            } catch (Throwable e) {
                loadFailure = e;
                LOG.error("Failed to load terrain-diffusion models", e);
            } finally {
                latch.countDown();
                // Allow a retry only once this load's waiters are released.
                synchronized (PipelineModels.class) {
                    if (INSTANCE == null) loadStarted = false;
                }
            }
        }, "terrain-diffusion-models");
        t.setDaemon(true);
        t.start();
    }

    /** Blocks until models are loaded (or load failed). Starts load if not started. */
    public static void awaitLoad() {
        synchronized (PipelineModels.class) {
            if (INSTANCE != null) return;
            if (!loadStarted) load();
        }
        CountDownLatch latch = loadDone;
        if (latch != null) {
            try {
                if (!latch.await(10, TimeUnit.MINUTES)) {
                    throw new RuntimeException("Timed out waiting for terrain-diffusion models");
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new RuntimeException("Interrupted waiting for terrain-diffusion models", e);
            }
        }
        if (INSTANCE == null) {
            Throwable failureCause = loadFailure;
            if (failureCause != null) {
                throw new IllegalStateException("Failed to load terrain-diffusion models", failureCause);
            }
            throw new IllegalStateException("Terrain-diffusion models did not load");
        }
    }

    public static PipelineModels getInstance() {
        return INSTANCE;
    }

    private PipelineModels() {
        ModelAssetManager.ensureAssetsReady();
        this.coarseModel = new NnModel("coarse");
        this.baseModel = new NnModel("base");
        this.decoderModel = new NnModel("decoder");
    }

    public NnModel getCoarseModel() { return coarseModel; }
    public NnModel getBaseModel() { return baseModel; }
    public NnModel getDecoderModel() { return decoderModel; }

    @Override
    public synchronized void close() {
        if (INSTANCE != this) return;
        LOG.info("Closing terrain-diffusion ML models");
        try {
            InferenceBackend.close();
        } finally {
            INSTANCE = null;
            loadStarted = false;
            loadFailure = null;
        }
    }
}
