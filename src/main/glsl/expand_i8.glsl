// Int8 weights (Int8Weights) -> the conv's fp32 weights, elementwise in the conv's own layout. The int8 values are
// stored in that layout's element order, followed by one fp32 scale per group of 64 along each output channel's
// tap-major K (k = tap * cin + ci).
// layout 0: [cout][K] tap-major (NV2); 1: [K][cout] tap-major (KHR); 2: [K][cout] channel-major (F32).
layout(local_size_x = 256) in;

layout(std430, binding = 2) readonly buffer BufW { uint wq[]; };
#ifdef F16
layout(std430, binding = 3) writeonly buffer BufO { f16vec4 outp[]; };
#else
layout(std430, binding = 3) writeonly buffer BufO { vec4 outp[]; };
#endif

layout(push_constant) uniform PC { uint words; uint scaleWord; uint K; uint cout; uint cin; uint taps; uint layoutKind; } pc;

uint scaleIndex(uint e) {
    uint co, kt;
    if (pc.layoutKind == 0u) {
        co = e / pc.K;
        kt = e - co * pc.K;
    } else {
        uint kk = e / pc.cout;
        co = e - kk * pc.cout;
        if (pc.layoutKind == 1u) {
            kt = kk;
        } else {
            uint ci = kk / pc.taps;
            kt = (kk - ci * pc.taps) * pc.cin + ci;
        }
    }
    return co * (pc.K / 64u) + kt / 64u;
}

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.words) return;
    int w = int(wq[i]);
    vec4 v;
    for (int j = 0; j < 4; j++) {
        float s = uintBitsToFloat(wq[pc.scaleWord + scaleIndex(4u * i + uint(j))]);
        v[j] = float(bitfieldExtract(w, 8 * j, 8)) * s;
    }
#ifdef F16
    outp[i] = f16vec4(v);
#else
    outp[i] = v;
#endif
}
