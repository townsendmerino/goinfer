// native_moe: slot-indexed MoE expert GEMVs over GGUF native low-bit blocks (Inkling 2's C′ slots under
// Options.NativeExperts). f32 activations; every product and sum rounded explicitly (no contraction), so the only
// difference from the CPU reference (aikit linalg's native kinds: ggml's dequantization, then an f32 dot) is the order
// of the f32 sums. Lookup tables (IQ2_S's grid, NVFP4's e2m1 values and ue4m3 scales) are uploaded by the caller from
// aikit's public dequantization, not copied here.
//
// Work mapping: sixteen lanes per output row, each taking half of every 32-element (IQ2_S) or 16-element (NVFP4)
// sub-block, so a block of NATIVE_ROWS_PER_BLOCK rows is NATIVE_THREADS threads. Launch with blockDim.x ==
// NATIVE_THREADS and gridDim.x == ceil(N / NATIVE_ROWS_PER_BLOCK); gemv_iq2s_moe also takes SharedMemBytes = K*4 for
// its activation. The lookup tables are staged in shared memory once per block.
//
// Slot layout: expert slot s holds rowsPerExpert rows of rowBytes each, starting at W + idx[slot]*rowsPerExpert*rowBytes;
// rowBytes must be even (IQ2_S) or a multiple of 4 (NVFP4), which every whole number of blocks is. outScale is indexed
// by the expert id (eid[slot]); a tensor without a scale passes a table of ones.
#include <cuda_fp16.h>

#define NATIVE_THREADS 512
#define NATIVE_ROWS_PER_BLOCK (NATIVE_THREADS / 16)

extern "C" {

// sum16: the sum over the sixteen lanes of a row group (lanes 16r..16r+15 of a warp).
__device__ __forceinline__ float sum16(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float signflip(float w, unsigned int bit) {
    return __int_as_float(__float_as_int(w) ^ (int)(bit << 31));
}

// iq2s_group: the f32 dot of one 8-element IQ2_S group (grid row g, sign byte s, scale db) with x[0..8).
__device__ __forceinline__ float iq2s_group(unsigned long long g, unsigned int s, float db, float4 x0, float4 x1) {
    float xs[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    float acc = 0.f;
    #pragma unroll
    for (int e = 0; e < 8; e++) {
        float w = signflip(__fmul_rn(db, (float)(signed char)(g >> (8 * e))), (s >> e) & 1);
        acc = __fadd_rn(acc, __fmul_rn(w, xs[e]));
    }
    return acc;
}

// gemv_iq2s_moe: dst[row] = outScale[eid[slot]] · Σ_k W[row,k]·a[k] over the routed expert's rows. IQ2_S blocks are 256
// elements in 82 bytes: d (f16), qs[32], signs[32], qh[8], scales[8]. A group of sixteen lanes takes two adjacent rows, so
// each activation read serves both; lane h takes groups 4j+2p and 4j+2p+1 of every block (j = h/2, p = h%2), which share
// one 4-bit scale. Launch with blockDim.x == IQ2S_THREADS (NATIVE_ROWS_PER_BLOCK rows) and SharedMemBytes = K*4.
#define IQ2S_THREADS (NATIVE_ROWS_PER_BLOCK * 8)
__global__ void __launch_bounds__(IQ2S_THREADS)
gemv_iq2s_moe(const unsigned char* __restrict__ W, const float* __restrict__ a,
              const signed char* __restrict__ grid, const float* __restrict__ outScale,
              const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid, int slot,
              int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    __shared__ unsigned long long sgrid[1024];
    extern __shared__ float4 sa4[]; // the activation, Kblocks*64 float4s
    {
        const uint4* g4 = reinterpret_cast<const uint4*>(grid);
        uint4* s4 = reinterpret_cast<uint4*>(sgrid);
        for (int i = threadIdx.x; i < 512; i += blockDim.x) s4[i] = g4[i];
        const float4* a4 = reinterpret_cast<const float4*>(a);
        for (int i = threadIdx.x; i < Kblocks * 64; i += blockDim.x) sa4[i] = a4[i];
    }
    __syncthreads();
    int row0 = blockIdx.x * NATIVE_ROWS_PER_BLOCK + 2 * (threadIdx.x >> 4);
    if (row0 >= N) return;
    bool two = row0 + 1 < N;
    int h = threadIdx.x & 15, j = h >> 1, p = h & 1;
    long rowBytes = (long)Kblocks * 82;
    const unsigned char* wr0 = W + ((long)idx[slot] * rowsPerExpert + row0) * rowBytes;
    const unsigned char* wr1 = two ? wr0 + rowBytes : wr0;
    float acc[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
    #pragma unroll 3
    for (int b = 0; b < Kblocks; b++) {
        const float4* x = sa4 + b * 64 + 8 * j + 4 * p;
        float4 x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            const unsigned char* blk = (r ? wr1 : wr0) + b * 82;
            float d = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(blk)));
            unsigned int qs = *reinterpret_cast<const unsigned short*>(blk + 2 + 4 * j + 2 * p);
            unsigned int sg = *reinterpret_cast<const unsigned short*>(blk + 34 + 4 * j + 2 * p);
            unsigned int qh = blk[66 + j] >> (4 * p);
            unsigned int sc = (blk[74 + j] >> (4 * p)) & 15;
            float db = __fmul_rn(__fmul_rn(d, 0.5f + (float)sc), 0.25f);
            unsigned int g0 = (qs & 255) | ((qh & 3) << 8);
            unsigned int g1 = (qs >> 8) | (((qh >> 2) & 3) << 8);
            acc[r][0] = __fadd_rn(acc[r][0], iq2s_group(sgrid[g0], sg & 255, db, x0, x1));
            acc[r][1] = __fadd_rn(acc[r][1], iq2s_group(sgrid[g1], sg >> 8, db, x2, x3));
        }
    }
    float s = outScale[eid[slot]];
    float acc0 = sum16(__fadd_rn(acc[0][0], acc[0][1]));
    float acc1 = sum16(__fadd_rn(acc[1][0], acc[1][1]));
    if (h == 0) {
        dst[row0] = __fmul_rn(acc0, s);
        if (two) dst[row0 + 1] = __fmul_rn(acc1, s);
    }
}

// gemv_nvfp4_moe_wacc: dst[row] += wgt[slot] · (outScale[eid[slot]] · Σ_k W[row,k]·a[k]). NVFP4 blocks are 64 elements in
// 36 bytes: four ue4m3 sub-block scales, then 8 bytes per 16-element sub-block, byte i holding element i in its low
// nibble and i+8 in its high one. A group of sixteen lanes takes two adjacent rows; lane h takes half-sub-blocks h, h+16,
// ...: bytes 4p..4p+3 of sub-block u = hs/2 (p = hs%2), which hold elements 4p..4p+3 and 4p+8..4p+11. Launch with
// blockDim.x == NVFP4_THREADS (NATIVE_ROWS_PER_BLOCK rows). The e2m1 table is sixteen floats, so its reads never conflict.
#define NVFP4_THREADS (NATIVE_ROWS_PER_BLOCK * 8)
__global__ void __launch_bounds__(NVFP4_THREADS)
gemv_nvfp4_moe_wacc(const unsigned char* __restrict__ W, const float* __restrict__ a,
                    const float* __restrict__ e2m1, const float* __restrict__ ue4m3,
                    const float* __restrict__ outScale, const unsigned int* __restrict__ idx,
                    const unsigned int* __restrict__ eid, const float* __restrict__ wgt, int slot,
                    int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    __shared__ float se2m1[16];
    __shared__ float sue4m3[256];
    if (threadIdx.x < 16) se2m1[threadIdx.x] = e2m1[threadIdx.x];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sue4m3[i] = ue4m3[i];
    __syncthreads();
    int row0 = blockIdx.x * NATIVE_ROWS_PER_BLOCK + 2 * (threadIdx.x >> 4);
    if (row0 >= N) return;
    bool two = row0 + 1 < N;
    int h = threadIdx.x & 15;
    long rowBytes = (long)Kblocks * 36;
    const unsigned char* wr0 = W + ((long)idx[slot] * rowsPerExpert + row0) * rowBytes;
    const unsigned char* wr1 = two ? wr0 + rowBytes : wr0;
    int nHalf = Kblocks * 8;
    float acc[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
    #pragma unroll 3
    for (int hs = h; hs < nHalf; hs += 16) {
        int u = hs >> 1, p = hs & 1;
        const float4* a4 = reinterpret_cast<const float4*>(a + u * 16 + 4 * p);
        float4 xl = a4[0], xh = a4[2];
        float lo[4] = {xl.x, xl.y, xl.z, xl.w};
        float hi[4] = {xh.x, xh.y, xh.z, xh.w};
        int off = (u >> 2) * 36;
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            const unsigned char* blk = (r ? wr1 : wr0) + off;
            float d = sue4m3[blk[u & 3]];
            unsigned int q4 = *reinterpret_cast<const unsigned int*>(blk + 4 + 8 * (u & 3) + 4 * p);
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                unsigned int q = (q4 >> (8 * i)) & 255;
                acc[r][0] = __fadd_rn(acc[r][0], __fmul_rn(__fmul_rn(se2m1[q & 15], d), lo[i]));
                acc[r][1] = __fadd_rn(acc[r][1], __fmul_rn(__fmul_rn(se2m1[q >> 4], d), hi[i]));
            }
        }
    }
    float sw = __fmul_rn(wgt[slot], outScale[eid[slot]]);
    float acc0 = sum16(__fadd_rn(acc[0][0], acc[0][1]));
    float acc1 = sum16(__fadd_rn(acc[1][0], acc[1][1]));
    if (h == 0) {
        dst[row0] = __fadd_rn(dst[row0], __fmul_rn(sw, acc0));
        if (two) dst[row0 + 1] = __fadd_rn(dst[row0 + 1], __fmul_rn(sw, acc1));
    }
}

} // extern "C"
