package com.github.xandergos.terraindiffusionmc.nn;

/**
 * The tensor operations the EDM UNet needs. Implemented by the CPU and Vulkan backends.
 *
 * <p>Calls are made in a fixed order for a given input shape, which lets a backend record the
 * sequence once and replay it. Per-call float[] arguments (inputs, modulation scales) may change
 * between replays; everything else (shapes, weights, scalars) must not.
 */
public interface Ops {

    /** Begins one forward pass. {@code key} identifies the call sequence (model + input shape). */
    default void begin(Object key) {}

    /** Ends the forward pass started by {@link #begin}. */
    default void end() {}

    Tensor upload(float[] data, int n, int c, int h, int w);

    float[] download(Tensor t);

    /** Signals that {@code t} will not be used again in this forward pass. */
    void release(Tensor t);

    /** Zero-padded convolution with kernel {@code w.k}; applies mp_silu to the input first if {@code siluInput}. */
    Tensor conv(Tensor x, ConvWeight w, boolean siluInput);

    /** {@code mp_silu(x * scale[n][c])}, with {@code scale} of length {@code n * c}. */
    Tensor modSilu(Tensor x, float[] scale);

    /** Normalizes each pixel's channel vector: {@code x / (1e-4 + ||x||_c / sqrt(C))}. */
    Tensor pixelNorm(Tensor x);

    /** {@code clip((a * (1 - t) + b * t) / sqrt((1 - t)^2 + t^2), -clip, clip)}; clip <= 0 disables clipping. */
    Tensor mpSum(Tensor a, Tensor b, float t, float clip);

    /** Stride-2 subsampling ({@code x[:, :, ::2, ::2]}). */
    Tensor down2(Tensor x);

    /** Nearest-neighbour 2x upsampling. */
    Tensor up2(Tensor x);

    /** Channel concatenation {@code [a * sa, b * sb]}. */
    Tensor concat(Tensor a, float sa, Tensor b, float sb);

    /**
     * Multi-head self attention over pixels. {@code qkv} has {@code 3 * C} channels laid out as
     * {@code [head][channelInHead][q|k|v]}; q, k, v are pixel-normalized over channelInHead.
     * Returns {@code [n, C, h, w]} with channel index {@code head * cph + channelInHead}.
     */
    Tensor attention(Tensor qkv, int heads);

    // ---------------------------------------------------------------------------------
    // Fused forms. Defaults compose the primitives above; GPU backends implement each as a
    // single dispatch so the intermediate tensors are never written to memory.
    // ---------------------------------------------------------------------------------

    /** {@code concat(a * sa, b * sb)} that may stay virtual until consumed by {@link #conv}. */
    default Tensor concatView(Tensor a, float sa, Tensor b, float sb) {
        return concat(a, sa, b, sb);
    }

    /**
     * Computes all block modulation scales from the flattened embedding ({@code [n][emb]}); the result is
     * consumed by {@link #convModSilu} and laid out as described by {@link Modulation#index}.
     */
    Tensor modulation(float[] emb, int n, Modulation m);

    /** {@code mp_silu(conv(x) * scale)} with the scale of modulation segment {@code segment}. */
    Tensor convModSilu(Tensor x, ConvWeight w, boolean siluInput, Tensor scales, Modulation m, int segment);

    /** {@code mpSum(residual, conv(x), t, clip)}. */
    default Tensor convResidual(Tensor x, ConvWeight w, boolean siluInput, Tensor residual, float t, float clip) {
        Tensor y = conv(x, w, siluInput);
        Tensor r = mpSum(residual, y, t, clip);
        release(y);
        return r;
    }
}
