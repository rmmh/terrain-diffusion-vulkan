// Per-block embedding modulation for all blocks at once (see Modulation.java):
//   c = W_seg emb_b + 1;  out = c / sqrt(mean(c^2) + 1e-8)
// One workgroup per (segment, sample). Weights are transposed to [E][rows] so that adjacent invocations
// (adjacent rows) read adjacent addresses. Variants: F16 (fp16 output for the fp16 activation arena), W16 (fp16
// weights; int8 here roughly doubles the terrain error, see NN_OPT.md).
layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer BufE { float embv[]; };   // [n][E]
layout(std430, binding = 1) readonly buffer BufS { int segs[]; };     // [segments][2] = {start, len}
#ifdef W16
layout(std430, binding = 2) readonly buffer BufW { float16_t wt[]; }; // [E][rows]
#else
layout(std430, binding = 2) readonly buffer BufW { float wt[]; };     // [E][rows]
#endif
#ifdef F16
layout(std430, binding = 3) writeonly buffer BufO { float16_t outp[]; }; // [start*n + b*len + r]
#else
layout(std430, binding = 3) writeonly buffer BufO { float outp[]; };  // [start*n + b*len + r]
#endif

layout(push_constant) uniform PC { int n; int E; int rows; } pc;

const int MAX_E = 2048;
const int MAX_LEN = 1024;
shared float e[MAX_E];
shared float c[MAX_LEN];
shared float red[256];

void main() {
    int seg = int(gl_WorkGroupID.x);
    int b = int(gl_WorkGroupID.y);
    int tid = int(gl_LocalInvocationID.x);
    int start = segs[2 * seg], len = segs[2 * seg + 1];

    for (int k = tid; k < pc.E; k += 256) e[k] = embv[b * pc.E + k];
    barrier();

    float ss = 0.0;
    for (int r = tid; r < len; r += 256) {
        float s = 0.0;
        int col = start + r;
        for (int k = 0; k < pc.E; k++) s += float(wt[k * pc.rows + col]) * e[k];
        s += 1.0;
        c[r] = s;
        ss += s * s;
    }
    red[tid] = ss;
    barrier();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        barrier();
    }
    float inv = 1.0 / sqrt(red[0] / float(len) + 1e-8);
    int o = start * pc.n + b * len;
#ifdef F16
    for (int r = tid; r < len; r += 256) outp[o + r] = float16_t(c[r] * inv);
#else
    for (int r = tid; r < len; r += 256) outp[o + r] = c[r] * inv;
#endif
}
