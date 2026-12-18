package kernels

// WhisperDecoderMSL is the two kernels the Whisper decoder adds to the grid towers' set. A decode step has one query row,
// where the towers' GEMM and attention work in tiles of 64 and 32 rows; here a threadgroup is one row's work, and each of
// its 8 simdgroups walks one matrix row.
const WhisperDecoderMSL = `
#include <metal_stdlib>
using namespace metal;

#define WD_NT 256u
#define WD_SG 8u
#define WD_MAX_KEYS 1536u   // whisperDecMaxKeys
#define WD_MAX_HD 128u      // whisperDecMaxHeadDim

// whisper_linear: out[m, N] = a[m, K] x w[N, K] transposed, plus bias[N] when hasBias. Threadgroup (x, y) writes outputs
// 8x..8x+7 of row y, one output a simdgroup.
kernel void whisper_linear(device const float* a [[buffer(0)]], device const float* w [[buffer(1)]], device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]], constant uint& N [[buffer(4)]], constant uint& K [[buffer(5)]], constant uint& hasBias [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint j = tg.x * WD_SG + sg;
    if (j >= N) return;
    device const float* ar = a + tg.y * K;
    device const float* wr = w + j * K;
    float s = 0.0f;
    for (uint c = lane * 4u; c < K; c += 128u) {
        if (c + 4u <= K) {
            s += dot(float4(ar[c], ar[c + 1u], ar[c + 2u], ar[c + 3u]), float4(wr[c], wr[c + 1u], wr[c + 2u], wr[c + 3u]));
        } else {
            for (uint e = c; e < K; e++) s += ar[e] * wr[e];
        }
    }
    s = simd_sum(s);
    if (lane == 0u) out[tg.y * N + j] = hasBias != 0u ? s + bias[j] : s;
}

// whisper_attn: softmax(scale * q k^T) v for head tg.x of query row tg.y; q and out are [m, nH*hd], k and v [n, nH*hd], the
// heads in place. With base >= 0 row i sees keys 0 .. base+i (self-attention over a cache that ends with these rows); with
// base < 0 it sees all n.
kernel void whisper_attn(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]], constant uint& nH [[buffer(4)]], constant uint& hd [[buffer(5)]], constant uint& n [[buffer(6)]],
    constant int& base [[buffer(7)]], constant float& scale [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float sc[WD_MAX_KEYS];
    threadgroup float red[WD_SG];
    threadgroup float part[WD_SG * WD_MAX_HD];
    const uint D = nH * hd, off = tg.x * hd, row = tg.y;
    const uint lim = base < 0 ? n : uint(base) + row + 1u;
    device const float* qr = q + row * D + off;

    for (uint j = sg; j < lim; j += WD_SG) {
        device const float* kr = k + j * D + off;
        float s = 0.0f;
        for (uint c = lane; c < hd; c += 32u) s += qr[c] * kr[c];
        s = simd_sum(s);
        if (lane == 0u) sc[j] = s * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mx = -INFINITY;
    for (uint j = tid; j < lim; j += WD_NT) mx = max(mx, sc[j]);
    mx = simd_max(mx);
    if (lane == 0u) red[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < WD_SG; i++) mx = max(mx, red[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum = 0.0f;
    for (uint j = tid; j < lim; j += WD_NT) {
        const float p = exp(sc[j] - mx);
        sc[j] = p;
        sum += p;
    }
    sum = simd_sum(sum);
    if (lane == 0u) red[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0.0f;
    for (uint i = 0; i < WD_SG; i++) sum += red[i];

    for (uint c = lane; c < hd; c += 32u) {
        float acc = 0.0f;
        for (uint j = sg; j < lim; j += WD_SG) acc += sc[j] * v[j * D + off + c];
        part[sg * WD_MAX_HD + c] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < hd) {
        float o = 0.0f;
        for (uint i = 0; i < WD_SG; i++) o += part[i * WD_MAX_HD + tid];
        out[row * D + off + tid] = o / sum;
    }
}
`
