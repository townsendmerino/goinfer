// gemm_g32_mma.cu — tensor-core s8xs8->s32 MMA GEMMs for GGUF K-quant weights (Q4_K, Q5_K, Q6_K)
// with per-32 activation quantization (the actG32 lane).
//
// Each kernel computes the same mathematical contract as its prefill_g32.cu rows twin
// (gemv_q4k_g32_rows, gemv_q5k_g32_rows, gemv_q6k_g32_rows) over M>=16 prompt rows using
// sm_75 mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32:
//   Q4_K: q_k in [0..15]  (fits s8 directly)  -> 2x m8n8k16 per 32-element sub-block
//   Q5_K: q_k in [0..31]  (fits s8 directly)  -> 2x m8n8k16 per 32-element sub-block
//   Q6_K: q_k in [-32..31] (fits s8 directly) -> 1x m8n8k16 per 16-element sub-block
//
// Each integer sub-block dot product is EXACT in int32; only the float32 accumulation across
// super-blocks is re-associated relative to the warp-reduced rows kernels. Every float op uses
// explicit __fmaf_rn / __fmul_rn / __fadd_rn intrinsics.
//
// SHARED MEMORY: one 256-element super-block (G32KSTEP) of the 64-row activation panel:
//   Ash  [G32BM][G32KSTEP/4 + G32APAD] int   (64 x 68 x 4 = 17408 B, bank-conflict-free)
//   aSsh [G32BM][8 + G32SPAD]          float (64 x  9 x 4 =  2304 B, bank-conflict-free)
//   aUsh [G32BM][8 + G32SPAD]          float (64 x  9 x 4 =  2304 B, bank-conflict-free; Q4_K/Q5_K)
// Total: 22016 B (< 48 KB default per-block limit; two 128-thread blocks fit in 64 KB per-SM shared memory on Turing).
//
// Regenerate with:  ./build_ptx.sh gemm_g32_mma

#define ACTGROUP_DEVICE_ONLY
#include "actgroup.cu"

#define G32BM 64      // M rows per block
#define G32BN 64      // N columns per block
#define G32WARPS 4    // warps per block (128 threads)
#define G32KSTEP 256  // K elements staged per shared-memory pass (1 super-block = 8 groups of 32)
#define G32APAD 4     // int-word padding on Ash row stride (68 words -> conflict-free)
#define G32SPAD 1     // float padding on aSsh / aUsh row stride (9 floats -> conflict-free)
#define G32MSUB 8     // m-subtiles per warp (64 rows / 8)
#define G32NSUB 2     // n-subtiles per warp (16 cols / 8)

__device__ __forceinline__ void mma_g32_m8n8k16_s32(int &d0, int &d1, unsigned int a, unsigned int b,
                                                    int c0, int c1) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1}, {%2}, {%3}, {%4,%5};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a), "r"(b), "r"(c0), "r"(c1));
}

// stageActSB stages super-block sb of M activation rows [m0..m0+64) into Ash, aSsh, and (when
// needSum is true) aUsh. Rows past M are zeroed. All pointer strides are 16-byte aligned.
template <bool needSum>
__device__ __forceinline__ void stageActSB(const int* __restrict__ A, const float* __restrict__ aS,
                                           int m0, int M, int sb, int Kw, int nG,
                                           int* Ash, float* aSsh, float* aUsh) {
    constexpr int aStride = G32KSTEP / 4 + G32APAD;
    constexpr int sStride = 8 + G32SPAD;
    // 64 rows x 16 int4s = 1024 int4 loads across 128 threads (8 per thread).
    for (int idx = threadIdx.x; idx < G32BM * 16; idx += G32WARPS * 32) {
        const int rr = idx >> 4;
        const int c4 = idx & 15;
        int4 v = make_int4(0, 0, 0, 0);
        if (m0 + rr < M) {
            v = *reinterpret_cast<const int4*>(A + (long)(m0 + rr) * Kw + (sb << 6) + (c4 << 2));
        }
        int* dst = Ash + rr * aStride + (c4 << 2);
        dst[0] = v.x;
        dst[1] = v.y;
        dst[2] = v.z;
        dst[3] = v.w;
    }
    // 64 rows x 2 float4s = 128 float4 loads across 128 threads (1 per thread).
    const int rr = threadIdx.x >> 1;
    const int halfG = (threadIdx.x & 1) << 2;
    float4 sv = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 uv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (m0 + rr < M) {
        const float* as = aS + (long)(m0 + rr) * 2 * nG + (sb << 3) + halfG;
        sv = *reinterpret_cast<const float4*>(as);
        if (needSum) {
            uv = *reinterpret_cast<const float4*>(as + nG);
        }
    }
    float* sd = aSsh + rr * sStride + halfG;
    sd[0] = sv.x; sd[1] = sv.y; sd[2] = sv.z; sd[3] = sv.w;
    if (needSum) {
        float* ud = aUsh + rr * sStride + halfG;
        ud[0] = uv.x; ud[1] = uv.y; ud[2] = uv.z; ud[3] = uv.w;
    }
}

// g32Epilogue writes facc[G32MSUB][G32NSUB][2] with optional bias and accumulate.
__device__ __forceinline__ void g32Epilogue(const float (&facc)[G32MSUB][G32NSUB][2],
                                            const float* __restrict__ bias,
                                            int m0, int M, int nWarp, int N, int lr, int q,
                                            float* __restrict__ dst, int accum) {
#pragma unroll
    for (int i = 0; i < G32MSUB; i++) {
        const int m = m0 + i * 8 + lr;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < G32NSUB; j++) {
            const int nA = nWarp + j * 8 + q * 2;
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int n = nA + e;
                if (n >= N) continue;
                const float val = __fadd_rn(facc[i][j][e], bias ? bias[n] : 0.f);
                const long o = (long)m * N + n;
                dst[o] = accum ? __fadd_rn(dst[o], val) : val;
            }
        }
    }
}

// q6kScaleByte extracts signed int8 sub-block scale idx (0..15) from a Q6_K block's 16 scale bytes.
__device__ __forceinline__ int q6kScaleByte(int idx, uint4 sc4) {
    unsigned int w = idx < 4 ? sc4.x : (idx < 8 ? sc4.y : (idx < 12 ? sc4.z : sc4.w));
    return (int)(signed char)((w >> ((idx & 3) << 3)) & 0xffu);
}

extern "C" {

// gemm_q4k_g32_mma: GGUF Q4_K weights x per-32 int8 activations on sm_75 s8 tensor cores.
__global__ void gemm_q4k_g32_mma(const unsigned int* __restrict__ W, const int* __restrict__ A,
                                 const float* __restrict__ aS, const float* __restrict__ bias,
                                 int N, int nSB, int M, float* __restrict__ dst, int accum) {
    const int m0 = blockIdx.y * G32BM;
    const int n0 = blockIdx.x * G32BN;
    if (m0 >= M || n0 >= N) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q = lane & 3;
    const int lr = lane >> 2;
    const int nWarp = n0 + warp * 16;
    const int Kw = nSB * 64;
    const int nG = nSB * 8;

    constexpr int aStride = G32KSTEP / 4 + G32APAD;
    constexpr int sStride = 8 + G32SPAD;
    extern __shared__ int shRaw[];
    int* Ash = shRaw;
    float* aSsh = reinterpret_cast<float*>(Ash + G32BM * aStride);
    float* aUsh = aSsh + G32BM * sStride;

    float facc[G32MSUB][G32NSUB][2];
#pragma unroll
    for (int i = 0; i < G32MSUB; i++)
#pragma unroll
        for (int j = 0; j < G32NSUB; j++) { facc[i][j][0] = 0.f; facc[i][j][1] = 0.f; }

    for (int sb = 0; sb < nSB; sb++) {
        __syncthreads();
        stageActSB<true>(A, aS, m0, M, sb, Kw, nG, Ash, aSsh, aUsh);
        __syncthreads();

        uint4 hdr[G32NSUB];
        float d[G32NSUB], dmin[G32NSUB];
#pragma unroll
        for (int j = 0; j < G32NSUB; j++) {
            const int n = nWarp + j * 8 + lr;
            if (n < N) {
                hdr[j] = *reinterpret_cast<const uint4*>(W + ((long)n * nSB + sb) * 36);
                d[j] = __half2float(__ushort_as_half((unsigned short)(hdr[j].x & 0xffffu)));
                dmin[j] = __half2float(__ushort_as_half((unsigned short)(hdr[j].x >> 16)));
            } else {
                hdr[j] = make_uint4(0u, 0u, 0u, 0u);
                d[j] = 0.f;
                dmin[j] = 0.f;
            }
        }

#pragma unroll
        for (int p = 0; p < 4; p++) {
            const int gLo = p << 1;
            const int gHi = gLo | 1;
            unsigned int bfLo[G32NSUB][2], bfHi[G32NSUB][2];
            float sLo[G32NSUB][2], mnLo[G32NSUB][2], sHi[G32NSUB][2], mnHi[G32NSUB][2];
#pragma unroll
            for (int j = 0; j < G32NSUB; j++) {
                const int n = nWarp + j * 8 + lr;
                int scL, mL, scH, mH;
                q4kScaleMin(gLo, hdr[j].y, hdr[j].z, hdr[j].w, &scL, &mL);
                q4kScaleMin(gHi, hdr[j].y, hdr[j].z, hdr[j].w, &scH, &mH);
                const float mySL = __fmul_rn(d[j], (float)scL);
                const float myML = -__fmul_rn(dmin[j], (float)mL);
                const float mySH = __fmul_rn(d[j], (float)scH);
                const float myMH = -__fmul_rn(dmin[j], (float)mH);
                const int l0 = q << 3;
                const int l1 = l0 | 4;
                sLo[j][0]  = __shfl_sync(0xffffffffu, mySL, l0);
                sLo[j][1]  = __shfl_sync(0xffffffffu, mySL, l1);
                mnLo[j][0] = __shfl_sync(0xffffffffu, myML, l0);
                mnLo[j][1] = __shfl_sync(0xffffffffu, myML, l1);
                sHi[j][0]  = __shfl_sync(0xffffffffu, mySH, l0);
                sHi[j][1]  = __shfl_sync(0xffffffffu, mySH, l1);
                mnHi[j][0] = __shfl_sync(0xffffffffu, myMH, l0);
                mnHi[j][1] = __shfl_sync(0xffffffffu, myMH, l1);

                unsigned int w0 = 0u, w1 = 0u;
                if (n < N) {
                    const unsigned int* qw = W + ((long)n * nSB + sb) * 36 + 4 + (p << 3);
                    w0 = qw[q];
                    w1 = qw[4 + q];
                }
                bfLo[j][0] = w0 & 0x0F0F0F0Fu;
                bfLo[j][1] = w1 & 0x0F0F0F0Fu;
                bfHi[j][0] = (w0 >> 4) & 0x0F0F0F0Fu;
                bfHi[j][1] = (w1 >> 4) & 0x0F0F0F0Fu;
            }

            // Sub-block gLo (low nibbles, 32 elements)
#pragma unroll
            for (int i = 0; i < G32MSUB; i++) {
                const int rr = i * 8 + lr;
                const unsigned int a0 = (unsigned int)Ash[rr * aStride + (p << 4) + q];
                const unsigned int a1 = (unsigned int)Ash[rr * aStride + (p << 4) + 4 + q];
                const float as = aSsh[rr * sStride + gLo];
                const float au = aUsh[rr * sStride + gLo];
#pragma unroll
                for (int j = 0; j < G32NSUB; j++) {
                    int c0 = 0, c1 = 0;
                    mma_g32_m8n8k16_s32(c0, c1, a0, bfLo[j][0], c0, c1);
                    mma_g32_m8n8k16_s32(c0, c1, a1, bfLo[j][1], c0, c1);
                    float f0 = facc[i][j][0], f1 = facc[i][j][1];
                    f0 = __fmaf_rn((float)c0, __fmul_rn(sLo[j][0], as), f0);
                    f0 = __fmaf_rn(mnLo[j][0], au, f0);
                    f1 = __fmaf_rn((float)c1, __fmul_rn(sLo[j][1], as), f1);
                    f1 = __fmaf_rn(mnLo[j][1], au, f1);
                    facc[i][j][0] = f0;
                    facc[i][j][1] = f1;
                }
            }

            // Sub-block gHi (high nibbles, 32 elements)
#pragma unroll
            for (int i = 0; i < G32MSUB; i++) {
                const int rr = i * 8 + lr;
                const unsigned int a0 = (unsigned int)Ash[rr * aStride + (p << 4) + 8 + q];
                const unsigned int a1 = (unsigned int)Ash[rr * aStride + (p << 4) + 12 + q];
                const float as = aSsh[rr * sStride + gHi];
                const float au = aUsh[rr * sStride + gHi];
#pragma unroll
                for (int j = 0; j < G32NSUB; j++) {
                    int c0 = 0, c1 = 0;
                    mma_g32_m8n8k16_s32(c0, c1, a0, bfHi[j][0], c0, c1);
                    mma_g32_m8n8k16_s32(c0, c1, a1, bfHi[j][1], c0, c1);
                    float f0 = facc[i][j][0], f1 = facc[i][j][1];
                    f0 = __fmaf_rn((float)c0, __fmul_rn(sHi[j][0], as), f0);
                    f0 = __fmaf_rn(mnHi[j][0], au, f0);
                    f1 = __fmaf_rn((float)c1, __fmul_rn(sHi[j][1], as), f1);
                    f1 = __fmaf_rn(mnHi[j][1], au, f1);
                    facc[i][j][0] = f0;
                    facc[i][j][1] = f1;
                }
            }
        }
    }

    g32Epilogue(facc, bias, m0, M, nWarp, N, lr, q, dst, accum);
}

// gemm_q5k_g32_mma: GGUF Q5_K weights x per-32 int8 activations on sm_75 s8 tensor cores.
__global__ void gemm_q5k_g32_mma(const unsigned int* __restrict__ W, const int* __restrict__ A,
                                 const float* __restrict__ aS, const float* __restrict__ bias,
                                 int N, int nSB, int M, float* __restrict__ dst, int accum) {
    const int m0 = blockIdx.y * G32BM;
    const int n0 = blockIdx.x * G32BN;
    if (m0 >= M || n0 >= N) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q = lane & 3;
    const int lr = lane >> 2;
    const int nWarp = n0 + warp * 16;
    const int Kw = nSB * 64;
    const int nG = nSB * 8;

    constexpr int aStride = G32KSTEP / 4 + G32APAD;
    constexpr int sStride = 8 + G32SPAD;
    extern __shared__ int shRaw[];
    int* Ash = shRaw;
    float* aSsh = reinterpret_cast<float*>(Ash + G32BM * aStride);
    float* aUsh = aSsh + G32BM * sStride;

    float facc[G32MSUB][G32NSUB][2];
#pragma unroll
    for (int i = 0; i < G32MSUB; i++)
#pragma unroll
        for (int j = 0; j < G32NSUB; j++) { facc[i][j][0] = 0.f; facc[i][j][1] = 0.f; }

    for (int sb = 0; sb < nSB; sb++) {
        __syncthreads();
        stageActSB<true>(A, aS, m0, M, sb, Kw, nG, Ash, aSsh, aUsh);
        __syncthreads();

        uint4 hdr[G32NSUB];
        unsigned int qh0[G32NSUB], qh1[G32NSUB];
        float d[G32NSUB], dmin[G32NSUB];
#pragma unroll
        for (int j = 0; j < G32NSUB; j++) {
            const int n = nWarp + j * 8 + lr;
            if (n < N) {
                const unsigned int* blk = W + ((long)n * nSB + sb) * 44;
                hdr[j] = *reinterpret_cast<const uint4*>(blk);
                d[j] = __half2float(__ushort_as_half((unsigned short)(hdr[j].x & 0xffffu)));
                dmin[j] = __half2float(__ushort_as_half((unsigned short)(hdr[j].x >> 16)));
                qh0[j] = blk[4 + q];
                qh1[j] = blk[8 + q];
            } else {
                hdr[j] = make_uint4(0u, 0u, 0u, 0u);
                d[j] = 0.f;
                dmin[j] = 0.f;
                qh0[j] = 0u;
                qh1[j] = 0u;
            }
        }

#pragma unroll
        for (int p = 0; p < 4; p++) {
            const int gLo = p << 1;
            const int gHi = gLo | 1;
            unsigned int bfLo[G32NSUB][2], bfHi[G32NSUB][2];
            float sLo[G32NSUB][2], mnLo[G32NSUB][2], sHi[G32NSUB][2], mnHi[G32NSUB][2];
#pragma unroll
            for (int j = 0; j < G32NSUB; j++) {
                const int n = nWarp + j * 8 + lr;
                int scL, mL, scH, mH;
                q4kScaleMin(gLo, hdr[j].y, hdr[j].z, hdr[j].w, &scL, &mL);
                q4kScaleMin(gHi, hdr[j].y, hdr[j].z, hdr[j].w, &scH, &mH);
                const float mySL = __fmul_rn(d[j], (float)scL);
                const float myML = -__fmul_rn(dmin[j], (float)mL);
                const float mySH = __fmul_rn(d[j], (float)scH);
                const float myMH = -__fmul_rn(dmin[j], (float)mH);
                const int l0 = q << 3;
                const int l1 = l0 | 4;
                sLo[j][0]  = __shfl_sync(0xffffffffu, mySL, l0);
                sLo[j][1]  = __shfl_sync(0xffffffffu, mySL, l1);
                mnLo[j][0] = __shfl_sync(0xffffffffu, myML, l0);
                mnLo[j][1] = __shfl_sync(0xffffffffu, myML, l1);
                sHi[j][0]  = __shfl_sync(0xffffffffu, mySH, l0);
                sHi[j][1]  = __shfl_sync(0xffffffffu, mySH, l1);
                mnHi[j][0] = __shfl_sync(0xffffffffu, myMH, l0);
                mnHi[j][1] = __shfl_sync(0xffffffffu, myMH, l1);

                unsigned int w0 = 0u, w1 = 0u;
                if (n < N) {
                    const unsigned int* qw = W + ((long)n * nSB + sb) * 44 + 12 + (p << 3);
                    w0 = qw[q];
                    w1 = qw[4 + q];
                }
                bfLo[j][0] = (n < N) ? (unsigned int)q5kLo(w0, qh0[j], gLo) : 0u;
                bfLo[j][1] = (n < N) ? (unsigned int)q5kLo(w1, qh1[j], gLo) : 0u;
                bfHi[j][0] = (n < N) ? (unsigned int)q5kHi(w0, qh0[j], gHi) : 0u;
                bfHi[j][1] = (n < N) ? (unsigned int)q5kHi(w1, qh1[j], gHi) : 0u;
            }

            // Sub-block gLo (low nibbles + 5th bit, 32 elements)
#pragma unroll
            for (int i = 0; i < G32MSUB; i++) {
                const int rr = i * 8 + lr;
                const unsigned int a0 = (unsigned int)Ash[rr * aStride + (p << 4) + q];
                const unsigned int a1 = (unsigned int)Ash[rr * aStride + (p << 4) + 4 + q];
                const float as = aSsh[rr * sStride + gLo];
                const float au = aUsh[rr * sStride + gLo];
#pragma unroll
                for (int j = 0; j < G32NSUB; j++) {
                    int c0 = 0, c1 = 0;
                    mma_g32_m8n8k16_s32(c0, c1, a0, bfLo[j][0], c0, c1);
                    mma_g32_m8n8k16_s32(c0, c1, a1, bfLo[j][1], c0, c1);
                    float f0 = facc[i][j][0], f1 = facc[i][j][1];
                    f0 = __fmaf_rn((float)c0, __fmul_rn(sLo[j][0], as), f0);
                    f0 = __fmaf_rn(mnLo[j][0], au, f0);
                    f1 = __fmaf_rn((float)c1, __fmul_rn(sLo[j][1], as), f1);
                    f1 = __fmaf_rn(mnLo[j][1], au, f1);
                    facc[i][j][0] = f0;
                    facc[i][j][1] = f1;
                }
            }

            // Sub-block gHi (high nibbles + 5th bit, 32 elements)
#pragma unroll
            for (int i = 0; i < G32MSUB; i++) {
                const int rr = i * 8 + lr;
                const unsigned int a0 = (unsigned int)Ash[rr * aStride + (p << 4) + 8 + q];
                const unsigned int a1 = (unsigned int)Ash[rr * aStride + (p << 4) + 12 + q];
                const float as = aSsh[rr * sStride + gHi];
                const float au = aUsh[rr * sStride + gHi];
#pragma unroll
                for (int j = 0; j < G32NSUB; j++) {
                    int c0 = 0, c1 = 0;
                    mma_g32_m8n8k16_s32(c0, c1, a0, bfHi[j][0], c0, c1);
                    mma_g32_m8n8k16_s32(c0, c1, a1, bfHi[j][1], c0, c1);
                    float f0 = facc[i][j][0], f1 = facc[i][j][1];
                    f0 = __fmaf_rn((float)c0, __fmul_rn(sHi[j][0], as), f0);
                    f0 = __fmaf_rn(mnHi[j][0], au, f0);
                    f1 = __fmaf_rn((float)c1, __fmul_rn(sHi[j][1], as), f1);
                    f1 = __fmaf_rn(mnHi[j][1], au, f1);
                    facc[i][j][0] = f0;
                    facc[i][j][1] = f1;
                }
            }
        }
    }

    g32Epilogue(facc, bias, m0, M, nWarp, N, lr, q, dst, accum);
}

// gemm_q6k_g32_mma: GGUF Q6_K weights (q6kPlanes layout) x per-32 int8 activations on sm_75 s8 tensor cores.
__global__ void gemm_q6k_g32_mma(const unsigned int* __restrict__ Wu, const int* __restrict__ A,
                                 const float* __restrict__ aS, const float* __restrict__ bias,
                                 int N, int nSB, int M, float* __restrict__ dst, int accum) {
    const int m0 = blockIdx.y * G32BM;
    const int n0 = blockIdx.x * G32BN;
    if (m0 >= M || n0 >= N) return;

    const unsigned char* W = reinterpret_cast<const unsigned char*>(Wu);
    const long T = (long)N * nSB;
    const unsigned char* ql = W;
    const unsigned char* qhp = W + 128 * T;
    const unsigned char* scp = W + 192 * T;
    const unsigned short* dp = reinterpret_cast<const unsigned short*>(W + 208 * T);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q = lane & 3;
    const int lr = lane >> 2;
    const int nWarp = n0 + warp * 16;
    const int Kw = nSB * 64;
    const int nG = nSB * 8;

    constexpr int aStride = G32KSTEP / 4 + G32APAD;
    constexpr int sStride = 8 + G32SPAD;
    extern __shared__ int shRaw[];
    int* Ash = shRaw;
    float* aSsh = reinterpret_cast<float*>(Ash + G32BM * aStride);

    float facc[G32MSUB][G32NSUB][2];
#pragma unroll
    for (int i = 0; i < G32MSUB; i++)
#pragma unroll
        for (int j = 0; j < G32NSUB; j++) { facc[i][j][0] = 0.f; facc[i][j][1] = 0.f; }

    for (int sb = 0; sb < nSB; sb++) {
        __syncthreads();
        stageActSB<false>(A, aS, m0, M, sb, Kw, nG, Ash, aSsh, (float*)0);
        __syncthreads();

        float dj[G32NSUB];
        uint4 sc4[G32NSUB];
#pragma unroll
        for (int j = 0; j < G32NSUB; j++) {
            const int n = nWarp + j * 8 + lr;
            if (n < N) {
                const long nb = (long)n * nSB + sb;
                dj[j] = __half2float(__ushort_as_half(dp[nb]));
                sc4[j] = *reinterpret_cast<const uint4*>(scp + (nb << 4));
            } else {
                dj[j] = 0.f;
                sc4[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        const int l0 = q << 3;
        const int l1 = l0 | 4;
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
#pragma unroll
            for (int sub16 = 0; sub16 < 2; sub16++) {
                // Load qa, qb, qhv once for this (hh, sub16): covers all 4 groups (grp 0..3).
                unsigned int v0[G32NSUB], v1[G32NSUB], v2[G32NSUB], v3[G32NSUB];
#pragma unroll
                for (int j = 0; j < G32NSUB; j++) {
                    const int n = nWarp + j * 8 + lr;
                    if (n < N) {
                        const long nb = (long)n * nSB + sb;
                        const unsigned char* qlb = ql + nb * 128 + (hh << 6) + (sub16 << 4) + (q << 2);
                        const unsigned char* qhb = qhp + nb * 64 + (hh << 5) + (sub16 << 4) + (q << 2);
                        const unsigned int qa = *reinterpret_cast<const unsigned int*>(qlb);
                        const unsigned int qb = *reinterpret_cast<const unsigned int*>(qlb + 32);
                        const unsigned int qhv = *reinterpret_cast<const unsigned int*>(qhb);
                        v0[j] = __vsub4((qa & 0x0F0F0F0Fu) | ((qhv & 0x03030303u) << 4), 0x20202020u);
                        v1[j] = __vsub4((qb & 0x0F0F0F0Fu) | (((qhv >> 2) & 0x03030303u) << 4), 0x20202020u);
                        v2[j] = __vsub4(((qa >> 4) & 0x0F0F0F0Fu) | (((qhv >> 4) & 0x03030303u) << 4), 0x20202020u);
                        v3[j] = __vsub4(((qb >> 4) & 0x0F0F0F0Fu) | (((qhv >> 6) & 0x03030303u) << 4), 0x20202020u);
                    } else {
                        v0[j] = 0u; v1[j] = 0u; v2[j] = 0u; v3[j] = 0u;
                    }
                }

#pragma unroll
                for (int grp = 0; grp < 4; grp++) {
                    const int g = (hh << 2) + grp;
                    const int scIdx = (hh << 3) + (grp << 1) + sub16;
                    float s0[G32NSUB], s1[G32NSUB];
                    unsigned int bf[G32NSUB];
#pragma unroll
                    for (int j = 0; j < G32NSUB; j++) {
                        const float myS = __fmul_rn(dj[j], (float)q6kScaleByte(scIdx, sc4[j]));
                        s0[j] = __shfl_sync(0xffffffffu, myS, l0);
                        s1[j] = __shfl_sync(0xffffffffu, myS, l1);
                        bf[j] = (grp == 0) ? v0[j] : ((grp == 1) ? v1[j] : ((grp == 2) ? v2[j] : v3[j]));
                    }

#pragma unroll
                    for (int i = 0; i < G32MSUB; i++) {
                        const int rr = i * 8 + lr;
                        const unsigned int a = (unsigned int)Ash[rr * aStride + (g << 3) + (sub16 << 2) + q];
                        const float as = aSsh[rr * sStride + g];
#pragma unroll
                        for (int j = 0; j < G32NSUB; j++) {
                            int c0 = 0, c1 = 0;
                            mma_g32_m8n8k16_s32(c0, c1, a, bf[j], c0, c1);
                            facc[i][j][0] = __fmaf_rn((float)c0, __fmul_rn(s0[j], as), facc[i][j][0]);
                            facc[i][j][1] = __fmaf_rn((float)c1, __fmul_rn(s1[j], as), facc[i][j][1]);
                        }
                    }
                }
            }
        }
    }

    g32Epilogue(facc, bias, m0, M, nWarp, N, lr, q, dst, accum);
}

} // extern "C"
