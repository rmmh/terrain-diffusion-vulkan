// Shared pieces of the fused implicit-GEMM conv kernels (included by conv_cm_*.comp).
//
// GEMM view: C[co][p] = sum_k A[co][k] * B[k][p]
//   co: output channel, p = n*H*W + y*W + x: output pixel,
//   k = t*cin + ci (TAP-MAJOR): t = ky*ksize + kx is the filter tap, ci the input channel of the
//   virtual concatenation [inA * sA, inB * sB]. B = pre(input) gathered at (y+ky-pad, x+kx-pad).
// Activations inA, inB, outp, aux are fp16 (float16_t); accumulation and epilogue math are fp32.
//
// Requires: buffers inA, inB, outp, aux (float16_t[]); push constants pc; constants BN, BK, WG_SIZE, BS_STRIDE;
//           shared float16_t Bs[...][BK * BS_STRIDE].

const float SILU_SCALE = 1.0 / 0.596;

struct PixelCoord {
    int b, y, x;
    bool valid;
};

PixelCoord decodePixel(int p, int HW) {
    PixelCoord c;
    c.valid = p < pc.N * HW;
    int pp = c.valid ? p : 0;
    c.b = pp / HW;
    int yx = pp - c.b * HW;
    c.y = yx / pc.W;
    c.x = yx - c.y * pc.W;
    return c;
}

float mpSilu(float v) {
    return v / (1.0 + exp(-v)) * SILU_SCALE;
}

// Stages the BK x BN im2col tile for K offset k0 into Bs[buf] (element (kk, nn) at kk*BS_STRIDE + nn) as fp16.
// Each invocation owns one pixel column nn = tid % BN (requires WG_SIZE % BN == 0).
void stageB(uint buf, int k0, uint tid, PixelCoord pc0, int HW, int cin, int K) {
    const uint nn = tid % BN;
    const uint kStart = tid / BN;
    const uint kStep = WG_SIZE / BN;
    int pad = pc.k / 2;
    bool doSilu = (pc.flags & 1) != 0;
    bool fast = (cin % int(BK)) == 0 && (pc.cA % int(BK)) == 0;
    if (fast) {
        int t = k0 / cin;                // uniform across the workgroup
        int c0 = k0 - t * cin;
        int ky = t / pc.k, kx = t - ky * pc.k;
        int iy = pc0.y + ky - pad, ix = pc0.x + kx - pad;
        bool inside = pc0.valid && iy >= 0 && iy < pc.H && ix >= 0 && ix < pc.W;
        if (c0 < pc.cA) {
            int base = ((pc0.b * pc.cA + c0) * pc.H + iy) * pc.W + ix;
            if (doSilu) {
                for (uint kk = kStart; kk < BK; kk += kStep) {
                    float v = inside ? mpSilu(float(inA[base + int(kk) * HW]) * pc.sA) : 0.0;
                    Bs[buf][kk * BS_STRIDE + nn] = float16_t(v);
                }
            } else if (pc.sA == 1.0) {
                for (uint kk = kStart; kk < BK; kk += kStep) {
                    Bs[buf][kk * BS_STRIDE + nn] = inside ? inA[base + int(kk) * HW] : float16_t(0.0);
                }
            } else {
                for (uint kk = kStart; kk < BK; kk += kStep) {
                    float v = inside ? float(inA[base + int(kk) * HW]) * pc.sA : 0.0;
                    Bs[buf][kk * BS_STRIDE + nn] = float16_t(v);
                }
            }
        } else {
            int base = ((pc0.b * pc.cB + (c0 - pc.cA)) * pc.H + iy) * pc.W + ix;
            if (doSilu) {
                for (uint kk = kStart; kk < BK; kk += kStep) {
                    float v = inside ? mpSilu(float(inB[base + int(kk) * HW]) * pc.sB) : 0.0;
                    Bs[buf][kk * BS_STRIDE + nn] = float16_t(v);
                }
            } else {
                for (uint kk = kStart; kk < BK; kk += kStep) {
                    float v = inside ? float(inB[base + int(kk) * HW]) * pc.sB : 0.0;
                    Bs[buf][kk * BS_STRIDE + nn] = float16_t(v);
                }
            }
        }
        return;
    }
    // Generic path (e.g. the first conv, cin = in_channels + 1).
    for (uint kk = kStart; kk < BK; kk += kStep) {
        int kidx = k0 + int(kk);
        float v = 0.0;
        if (kidx < K && pc0.valid) {
            int t = kidx / cin;
            int ci = kidx - t * cin;
            int ky = t / pc.k, kx = t - ky * pc.k;
            int iy = pc0.y + ky - pad, ix = pc0.x + kx - pad;
            if (iy >= 0 && iy < pc.H && ix >= 0 && ix < pc.W) {
                v = ci < pc.cA
                    ? float(inA[((pc0.b * pc.cA + ci) * pc.H + iy) * pc.W + ix]) * pc.sA
                    : float(inB[((pc0.b * pc.cB + (ci - pc.cA)) * pc.H + iy) * pc.W + ix]) * pc.sB;
                if (doSilu) v = mpSilu(v);
            }
        }
        Bs[buf][kk * BS_STRIDE + nn] = float16_t(v);
    }
}

// K range of this workgroup's split-K slice.
void kRange(int K, out int kBegin, out int kEnd) {
    if (pc.kSplit <= 0) {
        kBegin = 0;
        kEnd = K;
    } else {
        kBegin = int(gl_WorkGroupID.z) * pc.kSplit;
        kEnd = min(K, kBegin + pc.kSplit);
    }
}

// Applies the fused epilogue to accumulator value v for (co, p) and stores it as fp16. With flag bit 3
// (split-K partial), stores the raw value into slice gl_WorkGroupID.z of the partial buffer instead.
void storeOutput(int co, int p, int HW, float v) {
    int b = p / HW;
    int yx = p - b * HW;
    int o = (b * pc.cout + co) * HW + yx;
    if ((pc.flags & 8) != 0) {
        outp[int(gl_WorkGroupID.z) * pc.N * pc.cout * HW + o] = float16_t(v);
        return;
    }
    int epi = (pc.flags >> 1) & 3;
    if (epi == 1) {
        v *= float(aux[b * pc.cout + co]);
        v = mpSilu(v);
    } else if (epi == 2) {
        v = float(aux[o]) * pc.wa + v * pc.wb;
        if (pc.clipv > 0.0) v = clamp(v, -pc.clipv, pc.clipv);
    }
    outp[o] = float16_t(v);
}
