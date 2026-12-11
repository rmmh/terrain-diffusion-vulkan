// Channels-last Metal kernels for MetalOps on MSL 4 (see MetalOps.java).
//
// Activations are fp16 NHWC with a one-pixel zero border: [N][H+2][W+2][cs], cs = channels rounded up to 64, or 16
// for at most 16 channels (the extra channels are zero). Every kernel that produces an activation writes its border and padding channels as
// zeros, so 3x3 convolutions need no bounds checks. Allocations carry guard margins on both sides, so that the
// shifted tap views of the first and last tiles stay inside the buffer (they only feed border outputs, which are
// discarded).
//
// A convolution runs over the flat padded pixel index q in [0, N*(H+2)*(W+2)): for tap (ky, kx) the input rows
// are q + (ky-1)*(W+2) + (kx-1), a contiguous [pixels][channels] matrix. So each threadgroup's 64-pixel x TN
// output-channel tile is a sum of plain matmul2d products (Metal 4 tensor ops on the GPU's matrix units) over
// (input part, tap, 64-channel chunk), accumulated in registers; the epilogue runs from registers too.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#ifndef STAGED
#define STAGED 1
#endif

constant float SILU_SCALE = 1.0f / 0.596f;

static inline float mp_silu(float v) { return v / (1.0f + exp(-v)) * SILU_SCALE; }

struct NConvP {
    int N, H, W;
    int csA, csB;        // storage channels of the two inputs (csB = 0: single input)
    int cinS;            // weight rows per tap (csA + csB)
    int cout, coS;       // real and storage output channels
    int k;               // kernel size, 1 or 3
    int flags;           // (flags >> 1) & 3: epilogue 0 none, 1 mp_silu(v * scale[n][co]), 2 residual; 8: split-K partial
    float sA, sB, wa, wb, clipv;
    int chunksPerSlice;  // split-K: K chunks per slice (0 = all); the reduce kernel gets the slice count here
    int total;           // N * (H+2) * (W+2)
};


// Batch index of padded pixel q, or -1 on the border.
static inline int row_batch(constant NConvP& p, int q) {
    int Hp = p.H + 2, Wp = p.W + 2, HWp = Hp * Wp;
    int b = q / HWp, r = q - b * HWp;
    int yp = r / Wp, xp = r - yp * Wp;
    return (yp == 0 || yp == Hp - 1 || xp == 0 || xp == Wp - 1) ? -1 : b;
}

// Border positions (b < 0) and padding channels are written as zero.
static inline void conv_store(constant NConvP& p, int q, int b, int co, float v, device half* outp,
                              device const half* res, device const float* scale) {
    if (b < 0 || co >= p.cout) {
        v = 0.0f;
    } else {
        int epi = (p.flags >> 1) & 3;
        if (epi == 1) {
            v = mp_silu(v * scale[b * p.cout + co]);
        } else if (epi == 2) {
            v = float(res[q * p.coS + co]) * p.wa + v * p.wb;
            if (p.clipv > 0.0f) v = clamp(v, -p.clipv, p.clipv);
        }
    }
    outp[q * p.coS + co] = half(v);
}

template <int TM, int TN, int SG, int TK>
static void conv_nhwc_impl(device half* inA, device half* inB, device half* Wt, device half* outp,
                           device const half* res, device const float* scale, device float* part,
                           constant NConvP& p, uint3 tg, uint tid, threadgroup int* rowB, threadgroup float* tile) {
    int q0 = int(tg.x) * TM, co0 = int(tg.y) * TN;
    // Per-row batch index (or -1 for border rows), so the epilogue needs no integer division per element.
    for (int i = int(tid); i < TM; i += SG * 32) rowB[i] = row_batch(p, q0 + i);
    int Wp = p.W + 2;
    int taps = p.k * p.k;
    int perA = p.csA / TK, perB = p.csB / TK;
    int chA = taps * perA, nch = chA + taps * perB;
    int c0 = 0, c1 = nch;
    if (p.chunksPerSlice > 0) {
        c0 = int(tg.z) * p.chunksPerSlice;
        c1 = min(nch, c0 + p.chunksPerSlice);
    }
    auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Wt, dextents<int32_t, 2>(p.coS, taps * p.cinS));
    constexpr auto d = matmul2d_descriptor(TM, TN, TK, false, false, false,
                                           matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, execution_simdgroups<SG>> op;
    auto tA0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(inA, dextents<int32_t, 2>(p.csA, TM));
    auto wS0 = tW.slice(co0, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(wS0), float>();
#pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    // Chunks in order (input part, tap, 64-channel step); split-K slices take the chunk range [c0, c1).
    bool inB_ = false;
    int c = 0;
    for (int part = 0; part < (p.csB > 0 ? 2 : 1); part++) {
        device half* src = part ? inB : inA;
        int cs = part ? p.csB : p.csA, woff = part ? p.csA : 0;
        if (part && c < c1 && c + taps * perB > c0) {
            // Concat scales: A's sum is scaled by sA/sB now, and everything by sB at the end.
            float f = p.sA / p.sB;
#pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i)
                if (cT.is_valid_element(i)) cT[i] *= f;
            inB_ = true;
        }
        for (int t = 0; t < taps; t++) {
            int off = p.k == 3 ? (t / 3 - 1) * Wp + (t % 3 - 1) : 0;
            auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(src + (q0 + off) * cs,
                                                                              dextents<int32_t, 2>(cs, TM));
            for (int kc = 0; kc < cs; kc += TK, c++) {
                if (c < c0 || c >= c1) continue;
                auto aS = tA.slice(kc, 0);
                auto wS = tW.slice(co0, t * p.cinS + woff + kc);
                op.run(aS, wS, cT);
            }
        }
    }
    float fin = inB_ ? p.sB : p.sA;
    bool partial = (p.flags & 8) != 0;
    if constexpr (STAGED && TM * TN <= 4096) {
        // Stage the tile in threadgroup memory (a cooperative store), then apply the epilogue four channels at a
        // time with vector loads and stores: ~25% faster than per-element stores from the cooperative tensor.
        auto tT = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(tile, dextents<int32_t, 2>(TN, TM));
        cT.store(tT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int epi = (p.flags >> 1) & 3;
        for (int e = int(tid) * 4; e < TM * TN; e += SG * 32 * 4) {
            int row = e / TN, col = e - row * TN;
            int q = q0 + row, co = co0 + col;
            if (q >= p.total) continue;
            float4 v = *(threadgroup float4*) (tile + e) * fin;
            if (partial) {
                *(device float4*) (part + (int(tg.z) * p.total + q) * p.coS + co) = v;
                continue;
            }
            int b = rowB[row];
            if (b < 0) {
                v = 0.0f;
            } else {
                if (epi == 1) {
                    for (int j = 0; j < 4; j++) v[j] = co + j < p.cout ? mp_silu(v[j] * scale[b * p.cout + co + j]) : 0.0f;
                } else {
                    if (epi == 2) {
                        v = float4(*(device const half4*) (res + q * p.coS + co)) * p.wa + v * p.wb;
                        if (p.clipv > 0.0f) v = clamp(v, -p.clipv, p.clipv);
                    }
                    for (int j = 0; j < 4; j++)
                        if (co + j >= p.cout) v[j] = 0.0f;
                }
            }
            *(device half4*) (outp + q * p.coS + co) = half4(v);
        }
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        auto idx = cT.get_multidimensional_index(i);
        int co = co0 + int(idx[0]), q = q0 + int(idx[1]);
        if (q >= p.total) continue;
        float v = cT[i] * fin;
        if (partial) part[(int(tg.z) * p.total + q) * p.coS + co] = v;
        else conv_store(p, q, rowB[idx[1]], co, v, outp, res, scale);
    }
}

#define CONV_NHWC(TM, TN, SG, TK)                                                                                  \
    kernel void conv_nhwc_##TM##_##TN##_##SG##_##TK(device half* inA [[buffer(0)]], device half* inB [[buffer(1)]],                  \
                               device half* Wt [[buffer(2)]], device half* outp [[buffer(3)]],                  \
                               device const half* res [[buffer(4)]], device const float* scale [[buffer(5)]],   \
                               device float* part [[buffer(6)]], constant NConvP& p [[buffer(7)]],              \
                               uint3 tg [[threadgroup_position_in_grid]],                                       \
                               uint tid [[thread_index_in_threadgroup]]) {                                      \
        threadgroup int rowB[TM];                                                                                \
        threadgroup float tile[TM * TN <= 4096 ? TM * TN : 4];                                                  \
        conv_nhwc_impl<TM, TN, SG, TK>(inA, inB, Wt, outp, res, scale, part, p, tg, tid, rowB, tile);            \
    }
CONV_NHWC(32, 64, 2, 64)
CONV_NHWC(64, 64, 2, 64)
CONV_NHWC(64, 64, 2, 128)
CONV_NHWC(64, 64, 4, 64)
CONV_NHWC(32, 128, 4, 64)
CONV_NHWC(64, 128, 4, 64)
// Narrow tensors (<= 16 channels, stored with 16): the network's input and output convs.
CONV_NHWC(64, 64, 2, 16)
CONV_NHWC(64, 16, 2, 64)
CONV_NHWC(64, 16, 2, 16)

// Split-K: sums the slices' partials ([slices][total][coS], fp32) and applies the epilogue.
kernel void conv_nhwc_reduce(device const float* part [[buffer(6)]], device half* outp [[buffer(3)]],
                             device const half* res [[buffer(4)]], device const float* scale [[buffer(5)]],
                             constant NConvP& p [[buffer(7)]], uint2 gid [[thread_position_in_grid]]) {
    int co = int(gid.x), q = int(gid.y);
    if (co >= p.coS || q >= p.total) return;
    float v = 0.0f;
    for (int s = 0; s < p.chunksPerSlice; s++) v += part[(s * p.total + q) * p.coS + co];
    conv_store(p, q, row_batch(p, q), co, v, outp, res, scale);
}

// ---------------------------------------------------------------------------------------------------------------

struct LayoutP { int N, C, H, W, cs; };

// NCHW fp32 -> padded NHWC fp16 (zero border and padding channels). Grid: (cs, total).
kernel void to_nhwc(device const float* src [[buffer(0)]], device half* dst [[buffer(3)]],
                    constant LayoutP& p [[buffer(7)]], uint2 gid [[thread_position_in_grid]]) {
    int c = int(gid.x), q = int(gid.y);
    int Hp = p.H + 2, Wp = p.W + 2, HWp = Hp * Wp;
    if (c >= p.cs || q >= p.N * HWp) return;
    int b = q / HWp, r = q - b * HWp;
    int y = r / Wp - 1, x = r - (r / Wp) * Wp - 1;
    float v = 0.0f;
    if (c < p.C && y >= 0 && y < p.H && x >= 0 && x < p.W) v = src[((b * p.C + c) * p.H + y) * p.W + x];
    dst[q * p.cs + c] = half(v);
}

// Padded NHWC fp16 -> NCHW fp32. Grid: N*C*H*W.
kernel void from_nhwc(device const half* src [[buffer(0)]], device float* dst [[buffer(3)]],
                      constant LayoutP& p [[buffer(7)]], uint gid [[thread_position_in_grid]]) {
    int i = int(gid);
    if (i >= p.N * p.C * p.H * p.W) return;
    int x = i % p.W, t = i / p.W;
    int y = t % p.H;
    t /= p.H;
    int c = t % p.C, b = t / p.C;
    dst[i] = float(src[((b * (p.H + 2) + y + 1) * (p.W + 2) + x + 1) * p.cs + c]);
}

struct EltP { int count; float s; };

// out = mp_silu(in * s) over a whole padded tensor (border and padding stay zero). Grid: count / 4.
kernel void silu_scale(device const half4* src [[buffer(0)]], device half4* dst [[buffer(3)]],
                       constant EltP& p [[buffer(7)]], uint gid [[thread_position_in_grid]]) {
    int i = int(gid);
    if (i >= p.count / 4) return;
    float4 v = float4(src[i]) * p.s;
    dst[i] = half4(v / (1.0f + exp(-v)) * SILU_SCALE);
}

// out = x / (1e-4 + ||x||_C / sqrt(C)) per pixel; zero pixels (border) stay zero. Grid: total.
kernel void pixelnorm_nhwc(device const half4* src [[buffer(0)]], device half4* dst [[buffer(3)]],
                           constant LayoutP& p [[buffer(7)]], uint gid [[thread_position_in_grid]]) {
    int q = int(gid);
    if (q >= p.N * (p.H + 2) * (p.W + 2)) return;
    int n4 = p.cs / 4;
    device const half4* s = src + q * n4;
    float ss = 0.0f;
    for (int i = 0; i < n4; i++) {
        float4 v = float4(s[i]);
        ss += dot(v, v);
    }
    float inv = 1.0f / (1e-4f + sqrt(ss) * sqrt(1.0f / float(p.C)));
    device half4* d = dst + q * n4;
    for (int i = 0; i < n4; i++) d[i] = half4(float4(s[i]) * inv);
}

struct ResampleNP { int N, Hin, Win, cs, mode; };

// mode 0: x[:, :, ::2, ::2]; mode 1: nearest 2x upsample. Grid: (cs / 4, output total).
kernel void resample_nhwc(device const half4* src [[buffer(0)]], device half4* dst [[buffer(3)]],
                          constant ResampleNP& p [[buffer(7)]], uint2 gid [[thread_position_in_grid]]) {
    int c4 = int(gid.x), q = int(gid.y);
    int Ho = p.mode == 0 ? p.Hin / 2 : p.Hin * 2, Wo = p.mode == 0 ? p.Win / 2 : p.Win * 2;
    int Hp = Ho + 2, Wp = Wo + 2, HWp = Hp * Wp, n4 = p.cs / 4;
    if (c4 >= n4 || q >= p.N * HWp) return;
    int b = q / HWp, r = q - b * HWp;
    int y = r / Wp - 1, x = r - (r / Wp) * Wp - 1;
    half4 v = half4(0.0h);
    if (y >= 0 && y < Ho && x >= 0 && x < Wo) {
        int sy = p.mode == 0 ? 2 * y : y >> 1, sx = p.mode == 0 ? 2 * x : x >> 1;
        v = src[((b * (p.Hin + 2) + sy + 1) * (p.Win + 2) + sx + 1) * n4 + c4];
    }
    dst[q * n4 + c4] = v;
}

struct AttnNP { int N, heads, H, W, csIn, csOut; };

// Multi-head self-attention with pixel-normalized q/k/v, online softmax. qkv channel h*64*3 + c*3 + s;
// output channel h*64 + c. Grid: (ceil((H+2)*(W+2) / 64), heads, N) threadgroups of 64; one thread per padded
// position (border positions write zeros but help stage keys/values).
kernel void attention_nhwc(device const half* qkv [[buffer(0)]], device half* outp [[buffer(3)]],
                           constant AttnNP& p [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    constexpr int CPH = 64, KB = 32;
    threadgroup float Ks[KB][CPH + 1];
    threadgroup float Vs[KB][CPH + 1];
    int Wp = p.W + 2, HWp = (p.H + 2) * Wp, P = p.H * p.W;
    int r = int(tg.x) * 64 + int(tid);
    int h = int(tg.y), b = int(tg.z);
    int yp = r / Wp, xp = r - yp * Wp;
    bool inside = r < HWp;
    bool valid = inside && yp >= 1 && yp <= p.H && xp >= 1 && xp <= p.W;
    device const half* base = qkv + b * HWp * p.csIn + h * CPH * 3;
    float alpha = sqrt(1.0f / float(CPH));
    float q[CPH], o[CPH];
    float ss = 0.0f;
    for (int c = 0; c < CPH; c++) {
        q[c] = valid ? float(base[r * p.csIn + c * 3]) : 0.0f;
        ss += q[c] * q[c];
        o[c] = 0.0f;
    }
    float qs = 1.0f / (1e-4f + sqrt(ss) * alpha) / sqrt(float(CPH));
    for (int c = 0; c < CPH; c++) q[c] *= qs;
    float m = -1e30f, l = 0.0f;
    for (int k0 = 0; k0 < P; k0 += KB) {
        int j = int(tid) & (KB - 1);
        int s = int(tid) < KB ? 1 : 2;
        int key = k0 + j;
        if (key < P) {
            int ky = key / p.W, kx = key - ky * p.W;
            device const half* kp = base + ((ky + 1) * Wp + kx + 1) * p.csIn + s;
            float kss = 0.0f;
            for (int c = 0; c < CPH; c++) {
                float v = float(kp[c * 3]);
                kss += v * v;
            }
            float inv = 1.0f / (1e-4f + sqrt(kss) * alpha);
            for (int c = 0; c < CPH; c++) {
                float v = float(kp[c * 3]) * inv;
                if (s == 1) Ks[j][c] = v; else Vs[j][c] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int cnt = min(KB, P - k0);
        if (valid) {
            for (int jj = 0; jj < cnt; jj++) {
                float d = 0.0f;
                for (int c = 0; c < CPH; c++) d += q[c] * Ks[jj][c];
                float mn = max(m, d);
                float corr = exp(m - mn), e = exp(d - mn);
                l = l * corr + e;
                for (int c = 0; c < CPH; c++) o[c] = o[c] * corr + e * Vs[jj][c];
                m = mn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!inside) return;
    device half* op = outp + (b * HWp + r) * p.csOut + h * CPH;
    float invl = valid ? 1.0f / l : 0.0f;
    for (int c = 0; c < CPH; c++) op[c] = half(o[c] * invl);
}
