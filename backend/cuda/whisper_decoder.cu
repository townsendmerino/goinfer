// whisper_decoder.cu — the two kernels the CUDA Whisper decoder (internal/towers/whisper_decoder.go) adds to the tower base. A decode step has one query
// row, where the tower's GEMM and attention kernels work in tiles of 64 rows and would compute 63 rows of padding; here a block is one row's work.
//
// Both walk their operand one matrix row per warp: a warp's lanes read 32 neighbouring floats (one 128-byte line) and add up by shuffles. Every float
// multiply and add is an explicit intrinsic (kernel_fma_lint_test.go).
//
// A separate .cu from tower_base.cu for the reason in testdata/REGEN.md: a new kernel is a new file, and the audited artifacts are not regenerated.

#define WD_NT 256
#define WD_WARPS (WD_NT / 32)
#define WD_MAX_KEYS 1536   // whisperDecMaxKeys in whisper_decoder.go: Whisper's 1500 source positions
#define WD_MAX_HD 128      // whisperDecMaxHeadDim
#define WD_NEG_INF __int_as_float(0xff800000)

__device__ __forceinline__ float wd_warp_sum(float s)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
    return s;
}

__device__ __forceinline__ float wd_warp_max(float s)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s = fmaxf(s, __shfl_xor_sync(0xffffffffu, s, o));
    return s;
}

// out[m, N] = a[m, K] · w[N, K]ᵀ, plus bias[N] when bias is not null. Block (x, y) writes outputs 8x..8x+7 of row y, one output per warp.
extern "C" __global__ void __launch_bounds__(WD_NT) whisper_linear(const float* __restrict__ a, const float* __restrict__ w, const float* __restrict__ bias,
                                                                  float* __restrict__ out, int N, int K)
{
    const int lane = threadIdx.x & 31, j = blockIdx.x * WD_WARPS + (threadIdx.x >> 5);
    if (j >= N) return;
    const float* ar = a + (long)blockIdx.y * K;
    const float* wr = w + (long)j * K;
    float s = 0.f;
#pragma unroll 4
    for (int c = lane; c < K; c += 32) s = __fmaf_rn(ar[c], wr[c], s);
    s = wd_warp_sum(s);
    if (lane == 0) out[(long)blockIdx.y * N + j] = bias ? __fadd_rn(s, bias[j]) : s;
}

// softmax(scale * q kᵀ) v for head blockIdx.x of query row blockIdx.y; q and out are [m, nH*hd], k and v [n, nH*hd], the heads in place. With base >= 0
// row i sees keys 0 .. base+i (self-attention over a cache that ends with these rows); with base < 0 it sees all n.
extern "C" __global__ void __launch_bounds__(WD_NT) whisper_attn(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                                                float* __restrict__ out, int nH, int hd, int n, int base, float scale)
{
    __shared__ float sc[WD_MAX_KEYS];
    __shared__ float red[WD_WARPS];
    __shared__ float part[WD_WARPS * WD_MAX_HD];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const long D = (long)nH * hd, off = (long)blockIdx.x * hd, row = blockIdx.y;
    const int lim = base < 0 ? n : base + (int)row + 1;
    const float* qr = q + row * D + off;

    for (int j = warp; j < lim; j += WD_WARPS) {
        const float* kr = k + j * D + off;
        float s = 0.f;
        for (int c = lane; c < hd; c += 32) s = __fmaf_rn(qr[c], kr[c], s);
        s = wd_warp_sum(s);
        if (lane == 0) sc[j] = __fmul_rn(s, scale);
    }
    __syncthreads();

    float mx = WD_NEG_INF;
    for (int j = tid; j < lim; j += WD_NT) mx = fmaxf(mx, sc[j]);
    mx = wd_warp_max(mx);
    if (lane == 0) red[warp] = mx;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < WD_WARPS; ++w) mx = fmaxf(mx, red[w]);
    __syncthreads();

    float sum = 0.f;
    for (int j = tid; j < lim; j += WD_NT) {
        const float p = expf(__fsub_rn(sc[j], mx));
        sc[j] = p;
        sum = __fadd_rn(sum, p);
    }
    sum = wd_warp_sum(sum);
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    sum = 0.f;
#pragma unroll
    for (int w = 0; w < WD_WARPS; ++w) sum = __fadd_rn(sum, red[w]);

    for (int c = lane; c < hd; c += 32) {
        float acc = 0.f;
        for (int j = warp; j < lim; j += WD_WARPS) acc = __fmaf_rn(sc[j], v[j * D + off + c], acc);
        part[warp * WD_MAX_HD + c] = acc;
    }
    __syncthreads();
    if (tid < hd) {
        float o = 0.f;
#pragma unroll
        for (int w = 0; w < WD_WARPS; ++w) o = __fadd_rn(o, part[w * WD_MAX_HD + tid]);
        out[row * D + off + tid] = __fdiv_rn(o, sum);
    }
}
