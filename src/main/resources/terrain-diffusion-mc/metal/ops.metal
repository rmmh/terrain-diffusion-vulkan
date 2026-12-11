// Metal kernels for MetalOps (see MetalOps.java). Compiled at runtime with the Metal framework: MSL 4.0 with
// Metal Performance Primitives (matmul2d on the GPU's matrix hardware) where the OS has it, else MSL 3.0 with
// simdgroup_matrix. Activations are fp32 NCHW; conv GEMM operands are fp16 with fp32 accumulation.
//
// Buffer indices follow the Vulkan kernels' bindings (0 inA, 1 inB, 2 weights, 3 out, 4 aux); parameters are at 7.
#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

constant float SILU_SCALE = 1.0f / 0.596f;

static inline float mp_silu(float v) { return v / (1.0f + exp(-v)) * SILU_SCALE; }

// ---------------------------------------------------------------------------------------------------------------
// Convolution = im2col (fp16) -> GEMM C[Mpad][Ppad] = W[Mpad][Kpad] * B[Kpad][Ppad] -> epilogue.
// The GEMM runs over a chunk of pixels [p0, p0 + Pc) of the whole batch (Ppad = Pc rounded up to 64).
// K is tap-major (row t * cin + ci). W rows are zero-padded to Mpad (multiple of 128) and K to Kpad (multiple of 64).
// ---------------------------------------------------------------------------------------------------------------

struct ConvP {
    int N, H, W, cA, cB, cout, k, flags;   // flags: 1 = mp_silu input; (flags >> 1) & 3 = epilogue
    float sA, sB, wa, wb, clipv;
    int K, Kpad, p0, Pc, Ppad, Mpad;
};

// K is tap-major: row t * cin + ci (weights are laid out to match). One thread per (input channel, pixel) writes
// that channel's k*k rows; grid y covers ceil(Kpad / taps) "channels" so that the K padding rows get zeros.
kernel void im2col(device const float* inA [[buffer(0)]], device const float* inB [[buffer(1)]],
                   device half* Bm [[buffer(3)]], constant ConvP& p [[buffer(7)]], uint2 gid [[thread_position_in_grid]]) {
    int pp = int(gid.x), ci = int(gid.y);
    int taps = p.k * p.k, cin = p.cA + p.cB;
    if (pp >= p.Ppad) return;
    if (ci >= cin) {
        for (int t = 0; t < taps; t++) {
            int row = p.K + (ci - cin) * taps + t;
            if (row < p.Kpad) Bm[row * p.Ppad + pp] = half(0.0f);
        }
        return;
    }
    if (pp >= p.Pc) {
        for (int t = 0; t < taps; t++) Bm[(t * cin + ci) * p.Ppad + pp] = half(0.0f);
        return;
    }
    int HW = p.H * p.W;
    int pix = p.p0 + pp;
    int b = pix / HW, yx = pix - b * HW;
    int y = yx / p.W, x = yx - y * p.W;
    device const float* src = ci < p.cA ? inA + (b * p.cA + ci) * HW : inB + (b * p.cB + (ci - p.cA)) * HW;
    float s = ci < p.cA ? p.sA : p.sB;
    bool silu = (p.flags & 1) != 0;
    int pad = p.k / 2;
    int t = 0;
    for (int ky = 0; ky < p.k; ky++) {
        int iy = y + ky - pad;
        for (int kx = 0; kx < p.k; kx++, t++) {
            int ix = x + kx - pad;
            float v = 0.0f;
            if (iy >= 0 && iy < p.H && ix >= 0 && ix < p.W) {
                v = src[iy * p.W + ix] * s;
                if (silu) v = mp_silu(v);
            }
            Bm[(t * cin + ci) * p.Ppad + pp] = half(v);
        }
    }
}

#if __METAL_VERSION__ >= 400
using namespace mpp::tensor_ops;

// One 64x64 output tile per threadgroup of 4 simdgroups. Tensor extents are (innermost, outer).
kernel void gemm(device half* Wm [[buffer(2)]], device half* Bm [[buffer(0)]], device float* Cm [[buffer(3)]],
                 constant ConvP& p [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]]) {
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Wm, dextents<int32_t, 2>(p.Kpad, p.Mpad));
    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Bm, dextents<int32_t, 2>(p.Ppad, p.Kpad));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Cm, dextents<int32_t, 2>(p.Ppad, p.Mpad));
    constexpr auto d = matmul2d_descriptor(64, 64, dynamic_length_v<int>);
    matmul2d<d, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, int(tg.y) * 64);
    auto mB = tB.slice(int(tg.x) * 64, 0);
    auto mC = tC.slice(int(tg.x) * 64, int(tg.y) * 64);
    op.run(mA, mB, mC);
}

#else
// simdgroup_matrix fallback: 64x64 tile, 4 simdgroups of 32x32, operands straight from device memory.
kernel void gemm(device const half* Wm [[buffer(2)]], device const half* Bm [[buffer(0)]], device float* Cm [[buffer(3)]],
                 constant ConvP& p [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
                 uint sg [[simdgroup_index_in_threadgroup]]) {
    int m0 = int(tg.y) * 64 + int(sg >> 1) * 32, n0 = int(tg.x) * 64 + int(sg & 1) * 32;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int k = 0; k < p.Kpad; k += 8) {
        simdgroup_half8x8 a[4], b[4];
        for (int i = 0; i < 4; i++) simdgroup_load(a[i], Wm + (m0 + 8 * i) * p.Kpad + k, p.Kpad);
        for (int j = 0; j < 4; j++) simdgroup_load(b[j], Bm + k * p.Ppad + n0 + 8 * j, p.Ppad);
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) simdgroup_store(acc[i][j], Cm + (m0 + 8 * i) * p.Ppad + n0 + 8 * j, p.Ppad);
}
#endif

// Epilogue 0: none. 1: mp_silu(v * aux[n][co]). 2: clip(aux[n][co][y][x] * wa + v * wb).
kernel void conv_epilogue(device const float* Cm [[buffer(0)]], device float* outp [[buffer(3)]],
                          device const float* aux [[buffer(4)]], constant ConvP& p [[buffer(7)]],
                          uint2 gid [[thread_position_in_grid]]) {
    int pp = int(gid.x), co = int(gid.y);
    if (pp >= p.Pc || co >= p.cout) return;
    float v = Cm[co * p.Ppad + pp];
    int HW = p.H * p.W;
    int pix = p.p0 + pp;
    int b = pix / HW, yx = pix - b * HW;
    int o = (b * p.cout + co) * HW + yx;
    int epi = (p.flags >> 1) & 3;
    if (epi == 1) {
        v = mp_silu(v * aux[b * p.cout + co]);
    } else if (epi == 2) {
        v = aux[o] * p.wa + v * p.wb;
        if (p.clipv > 0.0f) v = clamp(v, -p.clipv, p.clipv);
    }
    outp[o] = v;
}

// ---------------------------------------------------------------------------------------------------------------
// Elementwise and small kernels (ports of the fp32 GLSL shaders).
// ---------------------------------------------------------------------------------------------------------------

struct PixelNormP { int N, C, HW; };

// out = x / (1e-4 + ||x||_channels / sqrt(C)), per pixel.
kernel void pixelnorm(device const float* inA [[buffer(0)]], device float* outp [[buffer(3)]],
                      constant PixelNormP& p [[buffer(7)]], uint gid [[thread_position_in_grid]]) {
    int idx = int(gid);
    if (idx >= p.N * p.HW) return;
    int b = idx / p.HW, px = idx - b * p.HW;
    int base = b * p.C * p.HW + px;
    float ss = 0.0f;
    for (int c = 0; c < p.C; c++) {
        float v = inA[base + c * p.HW];
        ss += v * v;
    }
    float inv = 1.0f / (1e-4f + sqrt(ss) * sqrt(1.0f / float(p.C)));
    for (int c = 0; c < p.C; c++) outp[base + c * p.HW] = inA[base + c * p.HW] * inv;
}

struct ResampleP { int NC, Hin, Win, mode; };

// mode 0: out = x[:, :, ::2, ::2];  mode 1: nearest 2x upsample.
kernel void resample(device const float* inA [[buffer(0)]], device float* outp [[buffer(3)]],
                     constant ResampleP& p [[buffer(7)]], uint gid [[thread_position_in_grid]]) {
    int idx = int(gid);
    int Ho = p.mode == 0 ? p.Hin / 2 : p.Hin * 2;
    int Wo = p.mode == 0 ? p.Win / 2 : p.Win * 2;
    if (idx >= p.NC * Ho * Wo) return;
    int plane = idx / (Ho * Wo);
    int r = idx - plane * Ho * Wo;
    int y = r / Wo, x = r - y * Wo;
    int sy = p.mode == 0 ? 2 * y : y >> 1;
    int sx = p.mode == 0 ? 2 * x : x >> 1;
    outp[idx] = inA[(plane * p.Hin + sy) * p.Win + sx];
}

struct ModulationP { int n, E, rows; };

// c = W_seg emb_b + 1;  out = c / sqrt(mean(c^2) + 1e-8). One threadgroup (256) per (segment, sample).
// Weights are [E][rows]; output index start*n + b*len + r (see Modulation.java).
// Modulation matvec: tmp[b][row] = 1 + dot(w[row], emb[b]), fp16 weights [rows][E] (E % 4 == 0), one simdgroup per
// row and all batch entries per weight read. Grid: ceil(rows / 8) threadgroups of 256.
kernel void modulation(device const float* embv [[buffer(0)]], device const half4* wt [[buffer(2)]],
                       device float* tmp [[buffer(3)]], constant ModulationP& p [[buffer(7)]],
                       uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int MAXN = 8;
    threadgroup float4 e[2048];
    int e4 = p.E / 4;
    device const float4* ev = (device const float4*) embv;
    for (int k = int(tid); k < p.n * e4; k += 256) e[k] = ev[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int row = int(tg) * 8 + int(sg);
    if (row >= p.rows) return;
    float acc[MAXN];
    for (int b = 0; b < MAXN; b++) acc[b] = 0.0f;
    device const half4* w = wt + row * e4;
    for (int k = int(lane); k < e4; k += 32) {
        float4 wv = float4(w[k]);
        for (int b = 0; b < MAXN; b++)
            if (b < p.n) acc[b] += dot(wv, e[b * e4 + k]);
    }
    for (int b = 0; b < MAXN; b++) {
        if (b >= p.n) break;
        float v = simd_sum(acc[b]);
        if (lane == 0) tmp[b * p.rows + row] = 1.0f + v;
    }
}

// Normalizes each (segment, batch) slice of the matvec to unit RMS. Output layout: segment-major, then batch.
// Grid: (segments, n) threadgroups of 256.
kernel void modulation_norm(device const float* tmp [[buffer(0)]], device const int* segs [[buffer(1)]],
                            device float* outp [[buffer(3)]], constant ModulationP& p [[buffer(7)]],
                            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float red[256];
    int seg = int(tg.x), b = int(tg.y);
    int start = segs[2 * seg], len = segs[2 * seg + 1];
    device const float* c = tmp + b * p.rows + start;
    float ss = 0.0f;
    for (int r = int(tid); r < len; r += 256) ss += c[r] * c[r];
    red[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = 1.0f / sqrt(red[0] / float(len) + 1e-8f);
    int o = start * p.n + b * len;
    for (int r = int(tid); r < len; r += 256) outp[o + r] = c[r] * inv;
}

struct AttentionP { int N, heads, P; };

// Multi-head self-attention with pixel-normalized q/k/v, online softmax. qkv: [N][heads][64][3][P];
// out: [N][heads*64][P]. One thread per query, threadgroups of 64; keys/values staged in blocks of 32.
kernel void attention(device const float* qkv [[buffer(0)]], device float* outp [[buffer(3)]],
                      constant AttentionP& p [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    constexpr int CPH = 64, KB = 32;
    threadgroup float Ks[KB][CPH + 1];
    threadgroup float Vs[KB][CPH + 1];
    int qi = int(tg.x) * 64 + int(tid);
    int h = int(tg.y), b = int(tg.z);
    int C = p.heads * CPH;
    int base = (b * 3 * C + h * CPH * 3) * p.P;
    float alpha = sqrt(1.0f / float(CPH));
    bool valid = qi < p.P;
    float q[CPH], o[CPH];
    float ss = 0.0f;
    for (int c = 0; c < CPH; c++) {
        q[c] = valid ? qkv[base + (c * 3 + 0) * p.P + qi] : 0.0f;
        ss += q[c] * q[c];
        o[c] = 0.0f;
    }
    float qs = 1.0f / (1e-4f + sqrt(ss) * alpha) / sqrt(float(CPH));
    for (int c = 0; c < CPH; c++) q[c] *= qs;
    float m = -1e30f, l = 0.0f;
    for (int k0 = 0; k0 < p.P; k0 += KB) {
        int j = int(tid) & (KB - 1);
        int s = int(tid) < KB ? 1 : 2;
        int key = k0 + j;
        if (key < p.P) {
            float kss = 0.0f;
            for (int c = 0; c < CPH; c++) {
                float v = qkv[base + (c * 3 + s) * p.P + key];
                kss += v * v;
            }
            float inv = 1.0f / (1e-4f + sqrt(kss) * alpha);
            for (int c = 0; c < CPH; c++) {
                float v = qkv[base + (c * 3 + s) * p.P + key] * inv;
                if (s == 1) Ks[j][c] = v; else Vs[j][c] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int cnt = min(KB, p.P - k0);
        for (int jj = 0; jj < cnt; jj++) {
            float d = 0.0f;
            for (int c = 0; c < CPH; c++) d += q[c] * Ks[jj][c];
            float mn = max(m, d);
            float corr = exp(m - mn), e = exp(d - mn);
            l = l * corr + e;
            for (int c = 0; c < CPH; c++) o[c] = o[c] * corr + e * Vs[jj][c];
            m = mn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!valid) return;
    float invl = 1.0f / l;
    int ob = (b * C + h * CPH) * p.P + qi;
    for (int c = 0; c < CPH; c++) outp[ob + c * p.P] = o[c] * invl;
}
