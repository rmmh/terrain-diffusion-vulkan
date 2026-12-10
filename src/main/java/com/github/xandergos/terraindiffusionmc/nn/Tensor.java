package com.github.xandergos.terraindiffusionmc.nn;

/**
 * A backend-owned NCHW float tensor. The payload is opaque to the network code:
 * a {@code float[]} for the CPU backend, a device allocation for the Vulkan backend.
 */
public final class Tensor {
    public final int n, c, h, w;
    public final Object payload;

    public Tensor(int n, int c, int h, int w, Object payload) {
        this.n = n;
        this.c = c;
        this.h = h;
        this.w = w;
        this.payload = payload;
    }

    public int numel() {
        return n * c * h * w;
    }

    public int plane() {
        return h * w;
    }

    @Override
    public String toString() {
        return "Tensor[" + n + "," + c + "," + h + "," + w + "]";
    }
}
