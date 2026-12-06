// native_moe: slot-indexed MoE expert GEMVs over GGUF native low-bit blocks (Inkling 2's C′ slots under
// Options.NativeExperts). One warp per output row; f32 activations; every product and sum rounded explicitly
// (no contraction), so the only difference from the CPU reference (aikit linalg's native kinds: ggml's
// dequantization, then an f32 dot) is the order of the f32 sums. Lookup tables (IQ2_S's grid, NVFP4's e2m1
// values and ue4m3 scales) are uploaded by the caller from aikit's public dequantization, not copied here.
//
// Slot layout: expert slot s holds rowsPerExpert rows of rowBytes each, starting at W + idx[slot]*rowsPerExpert*rowBytes.
// outScale is indexed by the expert id (eid[slot]); a tensor without a scale passes a table of ones.
#include <cuda_fp16.h>

extern "C" {

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float h2f(const unsigned char* p) {
    return __half2float(__ushort_as_half((unsigned short)(p[0] | (p[1] << 8))));
}

// iq2s_row: the f32 dot of one IQ2_S row (Kblocks blocks of 256 elements, 82 bytes each) with a, this lane's share.
__device__ __forceinline__ float iq2s_row(const unsigned char* __restrict__ wr, const float* __restrict__ a,
                                          const signed char* __restrict__ grid, int Kblocks, int lane) {
    float acc = 0.f;
    int nGroups = Kblocks * 32;
    for (int g = lane; g < nGroups; g += 32) {
        const unsigned char* blk = wr + (g >> 5) * 82;
        int k = g & 31, ib = k >> 2, l = k & 3;
        float d = h2f(blk);
        unsigned char sc = blk[74 + ib];
        float db = __fmul_rn(__fmul_rn(d, 0.5f + (float)((l < 2) ? (sc & 15) : (sc >> 4))), 0.25f);
        int idx = blk[2 + k] | (((blk[66 + ib] >> (2 * l)) & 3) << 8);
        unsigned char sg = blk[34 + k];
        const signed char* gr = grid + (idx << 3);
        const float* ak = a + g * 8;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            float w = __fmul_rn(db, (float)gr[j]);
            w = ((sg >> j) & 1) ? -w : w;
            acc = __fadd_rn(acc, __fmul_rn(w, ak[j]));
        }
    }
    return acc;
}

// nvfp4_row: the f32 dot of one NVFP4 row (Kblocks blocks of 64 elements, 36 bytes each) with a, this lane's share.
// e2m1 holds the doubled e2m1 values (16 floats); ue4m3 the 256 half-scaled ue4m3 scales.
__device__ __forceinline__ float nvfp4_row(const unsigned char* __restrict__ wr, const float* __restrict__ a,
                                           const float* __restrict__ e2m1, const float* __restrict__ ue4m3,
                                           int Kblocks, int lane) {
    float acc = 0.f;
    int nSub = Kblocks * 4;
    for (int s = lane; s < nSub; s += 32) {
        const unsigned char* blk = wr + (s >> 2) * 36;
        int sb = s & 3;
        float d = ue4m3[blk[sb]];
        const unsigned char* qs = blk + 4 + 8 * sb;
        const float* ak = a + s * 16;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            unsigned char q = qs[j];
            acc = __fadd_rn(acc, __fmul_rn(__fmul_rn(e2m1[q & 15], d), ak[j]));
            acc = __fadd_rn(acc, __fmul_rn(__fmul_rn(e2m1[q >> 4], d), ak[j + 8]));
        }
    }
    return acc;
}

// gemv_iq2s_moe: dst[row] = outScale[eid[slot]] · Σ_k W[row,k]·a[k] over the routed expert's rows.
__global__ void gemv_iq2s_moe(const unsigned char* __restrict__ W, const float* __restrict__ a,
                              const signed char* __restrict__ grid, const float* __restrict__ outScale,
                              const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid, int slot,
                              int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (row >= N) return;
    int lane = threadIdx.x & 31;
    long rowBytes = (long)Kblocks * 82;
    const unsigned char* wr = W + ((long)idx[slot] * rowsPerExpert + row) * rowBytes;
    float acc = warp_sum(iq2s_row(wr, a, grid, Kblocks, lane));
    if (lane == 0) dst[row] = __fmul_rn(acc, outScale[eid[slot]]);
}

// gemv_nvfp4_moe_wacc: dst[row] += wgt[slot] · (outScale[eid[slot]] · Σ_k W[row,k]·a[k]).
__global__ void gemv_nvfp4_moe_wacc(const unsigned char* __restrict__ W, const float* __restrict__ a,
                                    const float* __restrict__ e2m1, const float* __restrict__ ue4m3,
                                    const float* __restrict__ outScale, const unsigned int* __restrict__ idx,
                                    const unsigned int* __restrict__ eid, const float* __restrict__ wgt, int slot,
                                    int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (row >= N) return;
    int lane = threadIdx.x & 31;
    long rowBytes = (long)Kblocks * 36;
    const unsigned char* wr = W + ((long)idx[slot] * rowsPerExpert + row) * rowBytes;
    float acc = warp_sum(nvfp4_row(wr, a, e2m1, ue4m3, Kblocks, lane));
    if (lane == 0) dst[row] = __fadd_rn(dst[row], __fmul_rn(wgt[slot], __fmul_rn(outScale[eid[slot]], acc)));
}

} // extern "C"
