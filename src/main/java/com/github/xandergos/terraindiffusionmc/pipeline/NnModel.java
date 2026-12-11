package com.github.xandergos.terraindiffusionmc.pipeline;

import com.github.xandergos.terraindiffusionmc.nn.UNet;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/** One of the pipeline's diffusion models, run on the shared {@link InferenceBackend}. */
public final class NnModel {
    private final UNet net;

    /**
     * Loads {@code <name>_model.config.json} and the weights from the model directory: the {@code <name>_model.}
     * tensors of the weights bundle ({@link ModelAssetManager#weightsBundle}), else {@code <name>_model.safetensors}.
     */
    public NnModel(String name) {
        long start = System.currentTimeMillis();
        Path config = ModelAssetManager.resolveAssetPath(name + "_model.config.json");
        Path bundle = ModelAssetManager.weightsBundle();
        Path weights = bundle != null ? bundle : ModelAssetManager.resolveAssetPath(name + "_model.safetensors");
        // GPU backends cache the converted weights; with a cache the fp32 conv weights needn't be read at all.
        Path cache = com.github.xandergos.terraindiffusionmc.nn.QuantSim.enabled() ? null
                : InferenceBackend.weightCacheFile(name, weights);
        UNet loaded = null;
        if (cache != null && Files.isRegularFile(cache)) {
            try {
                loaded = UNet.load(name, config, open(weights, bundle != null, name), false);
                InferenceBackend.prepare(loaded, cache);
            } catch (IOException | RuntimeException e) {
                com.github.xandergos.terraindiffusionmc.Logs.get(NnModel.class)
                        .warn("Ignoring prepared weight cache {} ({}); converting again", cache, e.toString());
                try {
                    Files.deleteIfExists(cache);
                } catch (IOException ignored) {
                    // rewritten below anyway
                }
                loaded = null;
            }
        }
        if (loaded == null) {
            try {
                loaded = UNet.load(name, config, open(weights, bundle != null, name), true);
            } catch (IOException e) {
                throw new IllegalStateException("Failed to load model '" + name + "'", e);
            }
            InferenceBackend.prepare(loaded, cache);
        }
        this.net = loaded;
        com.github.xandergos.terraindiffusionmc.Logs.get(NnModel.class)
                .info("Model '{}' ready in {} ms", name, System.currentTimeMillis() - start);
    }

    private static com.github.xandergos.terraindiffusionmc.nn.Safetensors open(Path weights, boolean bundle, String name)
            throws IOException {
        var st = com.github.xandergos.terraindiffusionmc.nn.Safetensors.open(weights);
        return bundle ? st.prefixed(name + "_model.") : st;
    }

    /**
     * Runs the model.
     *
     * @param x           input, {@code xShape = [n, c, h, w]}
     * @param noiseLabels length n
     * @param condInputs  conditional inputs: [n] for float conditions, [n * dim] for tensor conditions; may be null
     * @param condShapes  shapes of condInputs (only checked for consistency)
     */
    public float[] runModel(float[] x, long[] xShape, float[] noiseLabels, float[][] condInputs, long[][] condShapes) {
        int n = (int) xShape[0];
        if (condInputs != null && condShapes != null) {
            for (int i = 0; i < condInputs.length; i++) {
                long size = 1;
                for (long d : condShapes[i]) size *= d;
                if (size != condInputs[i].length) throw new IllegalArgumentException("cond_" + i + " shape mismatch");
            }
        }
        return InferenceBackend.forward(net, x, n, (int) xShape[2], (int) xShape[3], noiseLabels,
                condInputs == null ? new float[0][] : condInputs);
    }
}
