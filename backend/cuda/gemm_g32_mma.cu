// gemm_g32_mma.cu — tensor-core s8xs8->s32 MMA GEMMs for GGUF K-quant weights (Q4_K, Q5_K, Q6_K) with per-32 activation
// quantization (the actG32 lane), for prefill passes of M >= 16 rows.
//
// Each kernel computes its prefill_g32.cu rows twin's contract (gemv_q4k_g32_rows, gemv_q5k_g32_rows, gemv_q6k_g32_rows) on
// mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32. The stored codes fit s8 directly (Q6_K after its -32 offset): a 32-element
// sub-block of Q4_K or Q5_K is two MMAs, a 16-element one of Q6_K is one.
//
// NOT BIT-IDENTICAL to the rows kernels, in one way: a sub-block's dot is exact in int32, and the float sum across sub-blocks is
// re-associated. gemm_g32_exact.cu is the tensor-core kernel that keeps their order. Every float op is an explicit __fmaf_rn /
// __fmul_rn / __fadd_rn.
//
// SCHEDULE. The kernels wait on global loads, not on arithmetic. So every load is a vector, a super-block's loads are issued before
// the previous one's MMAs run (`fetch`), and weights and activations are both staged in shared memory.
//
// SHARED MEMORY, one super-block (G32KSTEP elements), in words a row of the 64 x 64 tile:
//   Q4_K, Q5_K: activations 64 + G32APAD, scales 8 + G32SPAD, scaled sums 8 + G32SPAD, code words 32 + G32WPAD = 31,232 bytes
//   Q6_K:       activations 64 + G32APAD, scales 8 + G32SPAD6, code words 48 = 32,256 bytes
// Both stay under 32 KB, so two blocks fit a Turing SM's 64 KB; more would halve the blocks resident.
//
// Regenerate with:  ./build_ptx.sh gemm_g32_mma

#define ACTGROUP_DEVICE_ONLY
#include "actgroup.cu"

#define G32BM 64      // M rows per block
#define G32BN 64      // N columns per block
#define G32WARPS 4    // warps per block (128 threads)
#define G32KSTEP 256  // K elements staged per shared-memory pass (1 super-block = 8 groups of 32)
#define G32APAD 4     // padding words on a staged activation row
#define G32SPAD 1     // padding floats on a row of scales or sums, Q4_K and Q5_K
#define G32SPAD6 2    // padding floats on a row of scales, Q6_K, which reads them as float2
#define G32WPAD 4     // padding words on a staged Q4_K or Q5_K weight row
#define G32W6 48      // words of a staged Q6_K weight row: 32 of low nibbles, 16 of high bits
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

// smallIntToFloat32 is (float)c for |c| < 2^22, exactly, on the integer and FP pipes, so the convert unit takes half the fold's
// conversions.
__device__ __forceinline__ float smallIntToFloat32(int c) {
    return __fsub_rn(__int_as_float(c + 0x4B400000), 12582912.0f);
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

// gemmQ45 is gemm_q4k_g32_mma (Q5 false) and gemm_q5k_g32_mma (Q5 true): blocks of BW words, a 16-byte header first, Q5_K's fifth
// bits next, then 32 words of codes, two sub-blocks to a nibble pair.
template <bool Q5>
__device__ __forceinline__ void gemmQ45(const unsigned int* __restrict__ W, const int* __restrict__ A,
                                        const float* __restrict__ aS, const float* __restrict__ bias,
                                        int N, int nSB, int M, float* __restrict__ dst, int accum) {
    constexpr int BW = Q5 ? 44 : 36, CODES = Q5 ? 12 : 4;
    constexpr int aStride = G32KSTEP / 4 + G32APAD, sStride = 8 + G32SPAD, wStride = G32KSTEP / 8 + G32WPAD;
    const int m0 = blockIdx.y * G32BM, n0 = blockIdx.x * G32BN;
    if (m0 >= M || n0 >= N) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, q = lane & 3, lr = lane >> 2;
    const int nWarp = n0 + warp * 16, Kw = nSB * 64, nG = nSB * 8;

    extern __shared__ __align__(16) int sh[];
    int* Ash = sh;                                                                 // [G32BM][aStride]
    float* aSsh = reinterpret_cast<float*>(Ash + G32BM * aStride);                 // [G32BM][sStride]
    float* aUsh = aSsh + G32BM * sStride;                                          // [G32BM][sStride]
    unsigned int* Wsh = reinterpret_cast<unsigned int*>(aUsh + G32BM * sStride);   // [G32BN][wStride]

    float facc[G32MSUB][G32NSUB][2];
#pragma unroll
    for (int i = 0; i < G32MSUB; i++)
#pragma unroll
        for (int j = 0; j < G32NSUB; j++) { facc[i][j][0] = 0.f; facc[i][j][1] = 0.f; }

    // One super-block's global loads, zero past M and N.
    int4 na[8];
    float4 nas, nau;
    uint4 nh[G32NSUB], nc[G32NSUB][2];
    unsigned int nf[G32NSUB][2];
    auto fetch = [&](int sb) {
#pragma unroll
        for (int x = 0; x < 8; x++) {
            const int m = m0 + warp * 16 + x * 2 + (lane >> 4);
            na[x] = make_int4(0, 0, 0, 0);
            if (m < M) na[x] = *reinterpret_cast<const int4*>(A + (long)m * Kw + (sb << 6) + ((lane & 15) << 2));
        }
        const int ms = m0 + (tid >> 1);
        nas = nau = make_float4(0.f, 0.f, 0.f, 0.f);
        if (ms < M) {
            const float* as = aS + (long)ms * 2 * nG + (sb << 3) + ((tid & 1) << 2);
            nas = *reinterpret_cast<const float4*>(as);
            nau = *reinterpret_cast<const float4*>(as + nG);
        }
#pragma unroll
        for (int j = 0; j < G32NSUB; j++) {
            const int n = nWarp + j * 8 + lr;
            nh[j] = nc[j][0] = nc[j][1] = make_uint4(0u, 0u, 0u, 0u);
            nf[j][0] = nf[j][1] = 0u;
            if (n < N) {
                const unsigned int* blk = W + ((long)n * nSB + sb) * BW;
                nh[j] = *reinterpret_cast<const uint4*>(blk);
                nc[j][0] = *reinterpret_cast<const uint4*>(blk + CODES + (q << 2));
                nc[j][1] = *reinterpret_cast<const uint4*>(blk + CODES + 16 + (q << 2));
                if (Q5) { nf[j][0] = blk[4 + q]; nf[j][1] = blk[8 + q]; }
            }
        }
    };

    fetch(0);
    for (int sb = 0; sb < nSB; sb++) {
        __syncthreads();
#pragma unroll
        for (int x = 0; x < 8; x++) {
            int* ad = Ash + (warp * 16 + x * 2 + (lane >> 4)) * aStride + ((lane & 15) << 2);
            *reinterpret_cast<int4*>(ad) = na[x];
        }
        // Words, not vectors: a row of 9 floats is not 16-byte aligned.
        float* sd = aSsh + (tid >> 1) * sStride + ((tid & 1) << 2);
        float* ud = aUsh + (tid >> 1) * sStride + ((tid & 1) << 2);
        sd[0] = nas.x; sd[1] = nas.y; sd[2] = nas.z; sd[3] = nas.w;
        ud[0] = nau.x; ud[1] = nau.y; ud[2] = nau.z; ud[3] = nau.w;
        uint4 hdr[G32NSUB];
        unsigned int fifth[G32NSUB][2];
        float d[G32NSUB], dmin[G32NSUB];
#pragma unroll
        for (int j = 0; j < G32NSUB; j++) {
            unsigned int* wd = Wsh + (warp * 16 + j * 8 + lr) * wStride + (q << 2);
            *reinterpret_cast<uint4*>(wd) = nc[j][0];
            *reinterpret_cast<uint4*>(wd + 16) = nc[j][1];
            hdr[j] = nh[j];
            fifth[j][0] = nf[j][0];
            fifth[j][1] = nf[j][1];
            d[j] = __half2float(__ushort_as_half((unsigned short)(hdr[j].x & 0xffffu)));
            dmin[j] = __half2float(__ushort_as_half((unsigned short)(hdr[j].x >> 16)));
        }
        __syncthreads();
        if (sb + 1 < nSB) fetch(sb + 1);

#pragma unroll
        for (int p = 0; p < 4; p++) { // sub-blocks 2p (low nibbles) and 2p + 1 (high)
            unsigned int bf[2][G32NSUB][2];
            float s[2][G32NSUB][2], mn[2][G32NSUB][2];
#pragma unroll
            for (int j = 0; j < G32NSUB; j++) {
                unsigned int sp, mp;
                q4kPairScales(p, hdr[j], &sp, &mp);
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    // Lane lr holds column nWarp + 8j + lr's header; the fragment's columns are 2q and 2q + 1.
                    const float myS = __fmul_rn(d[j], (float)(int)((sp >> (h << 3)) & 0xffu));
                    const float myM = -__fmul_rn(dmin[j], (float)(int)((mp >> (h << 3)) & 0xffu));
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        s[h][j][e] = __shfl_sync(0xffffffffu, myS, (q << 3) + (e << 2));
                        mn[h][j][e] = __shfl_sync(0xffffffffu, myM, (q << 3) + (e << 2));
                    }
                }
#pragma unroll
                for (int t = 0; t < 2; t++) {
                    const unsigned int w = Wsh[(warp * 16 + j * 8 + lr) * wStride + (p << 3) + (t << 2) + q];
                    if (Q5) {
                        bf[0][j][t] = (unsigned int)q5kLo(w, fifth[j][t], p << 1);
                        bf[1][j][t] = (unsigned int)q5kHi(w, fifth[j][t], (p << 1) | 1);
                    } else {
                        bf[0][j][t] = w & 0x0F0F0F0Fu;
                        bf[1][j][t] = (w >> 4) & 0x0F0F0F0Fu;
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < 2; h++) {
#pragma unroll
                for (int i = 0; i < G32MSUB; i++) {
                    const int rr = i * 8 + lr;
                    const int* ar = Ash + rr * aStride + (p << 4) + (h << 3) + q;
                    const unsigned int a0 = (unsigned int)ar[0], a1 = (unsigned int)ar[4];
                    const float as = aSsh[rr * sStride + (p << 1) + h], au = aUsh[rr * sStride + (p << 1) + h];
#pragma unroll
                    for (int j = 0; j < G32NSUB; j++) {
                        int c0 = 0, c1 = 0;
                        mma_g32_m8n8k16_s32(c0, c1, a0, bf[h][j][0], c0, c1);
                        mma_g32_m8n8k16_s32(c0, c1, a1, bf[h][j][1], c0, c1);
                        float f0 = facc[i][j][0], f1 = facc[i][j][1];
                        f0 = __fmaf_rn((float)c0, __fmul_rn(s[h][j][0], as), f0);
                        f0 = __fmaf_rn(mn[h][j][0], au, f0);
                        f1 = __fmaf_rn((float)c1, __fmul_rn(s[h][j][1], as), f1);
                        f1 = __fmaf_rn(mn[h][j][1], au, f1);
                        facc[i][j][0] = f0;
                        facc[i][j][1] = f1;
                    }
                }
            }
        }
    }
    g32Epilogue(facc, bias, m0, M, nWarp, N, lr, q, dst, accum);
}

extern "C" {

// gemm_q4k_g32_mma: GGUF Q4_K weights x per-32 int8 activations.
__global__ void gemm_q4k_g32_mma(const unsigned int* __restrict__ W, const int* __restrict__ A,
                                 const float* __restrict__ aS, const float* __restrict__ bias,
                                 int N, int nSB, int M, float* __restrict__ dst, int accum) {
    gemmQ45<false>(W, A, aS, bias, N, nSB, M, dst, accum);
}

// gemm_q5k_g32_mma: GGUF Q5_K weights x per-32 int8 activations.
__global__ void gemm_q5k_g32_mma(const unsigned int* __restrict__ W, const int* __restrict__ A,
                                 const float* __restrict__ aS, const float* __restrict__ bias,
                                 int N, int nSB, int M, float* __restrict__ dst, int accum) {
    gemmQ45<true>(W, A, aS, bias, N, nSB, M, dst, accum);
}

// gemm_q6k_g32_mma: GGUF Q6_K weights (q6kPlanes layout) x per-32 int8 activations. A super-block is 16 sub-blocks of 16. The kernel
// takes them as cell (hh, s16, pp): the s16-th 16 elements of the two neighbouring groups 4hh + 2pp and 4hh + 2pp + 1, whose
// activation words are staged side by side so a lane reads both in one 8-byte load.
__global__ void gemm_q6k_g32_mma(const unsigned int* __restrict__ Wu, const int* __restrict__ A,
                                 const float* __restrict__ aS, const float* __restrict__ bias,
                                 int N, int nSB, int M, float* __restrict__ dst, int accum) {
    constexpr int aStride = G32KSTEP / 4 + G32APAD, sStride = 8 + G32SPAD6;
    const int m0 = blockIdx.y * G32BM, n0 = blockIdx.x * G32BN;
    if (m0 >= M || n0 >= N) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, q = lane & 3, lr = lane >> 2;
    const int nWarp = n0 + warp * 16, Kw = nSB * 64, nG = nSB * 8;
    const long T = (long)N * nSB;
    const unsigned char* W = reinterpret_cast<const unsigned char*>(Wu);
    const unsigned char* qhp = W + 128 * T;
    const unsigned char* scp = W + 192 * T;
    const unsigned short* dp = reinterpret_cast<const unsigned short*>(W + 208 * T);

    extern __shared__ __align__(16) int sh[];
    int* Ash = sh;                                                                 // [G32BM][aStride]: 8 cells of [q][2 groups]
    float* aSsh = reinterpret_cast<float*>(Ash + G32BM * aStride);                 // [G32BM][sStride]
    unsigned int* Wsh = reinterpret_cast<unsigned int*>(aSsh + G32BM * sStride);   // [G32BN][G32W6]

    float facc[G32MSUB][G32NSUB][2];
#pragma unroll
    for (int i = 0; i < G32MSUB; i++)
#pragma unroll
        for (int j = 0; j < G32NSUB; j++) { facc[i][j][0] = 0.f; facc[i][j][1] = 0.f; }

    // One super-block's global loads, zero past M and N.
    int4 na[4][2];
    float4 nas;
    uint4 nsc[G32NSUB], nc[G32NSUB][3];
    unsigned short nd[G32NSUB];
    auto fetch = [&](int sb) {
#pragma unroll
        for (int x = 0; x < 4; x++) {
            const int idx = tid + 128 * x, m = m0 + (idx >> 3), cell = idx & 7; // cell = 4hh + 2·s16 + pp
            na[x][0] = na[x][1] = make_int4(0, 0, 0, 0);
            if (m < M) {
                const int4* row = reinterpret_cast<const int4*>(A + (long)m * Kw + (sb << 6));
                const int c = ((cell >> 2) << 3) + ((cell & 1) << 2) + ((cell >> 1) & 1);
                na[x][0] = row[c];
                na[x][1] = row[c + 2];
            }
        }
        const int ms = m0 + (tid >> 1);
        nas = make_float4(0.f, 0.f, 0.f, 0.f);
        if (ms < M) nas = *reinterpret_cast<const float4*>(aS + (long)ms * 2 * nG + (sb << 3) + ((tid & 1) << 2));
#pragma unroll
        for (int j = 0; j < G32NSUB; j++) {
            const int n = nWarp + j * 8 + lr;
            nsc[j] = nc[j][0] = nc[j][1] = nc[j][2] = make_uint4(0u, 0u, 0u, 0u);
            nd[j] = 0;
            if (n < N) {
                const long nb = (long)n * nSB + sb;
                const uint4* low = reinterpret_cast<const uint4*>(W + nb * 128);
                const uint4* high = reinterpret_cast<const uint4*>(qhp + nb * 64);
                nc[j][0] = low[q];
                nc[j][1] = low[4 + q];
                nc[j][2] = high[q];
                nsc[j] = *reinterpret_cast<const uint4*>(scp + (nb << 4));
                nd[j] = dp[nb];
            }
        }
    };

    fetch(0);
    for (int sb = 0; sb < nSB; sb++) {
        __syncthreads();
#pragma unroll
        for (int x = 0; x < 4; x++) {
            const int idx = tid + 128 * x;
            const int4 a = na[x][0], b = na[x][1];
            int* ad = Ash + (idx >> 3) * aStride + ((idx & 7) << 3);
            *reinterpret_cast<int4*>(ad) = make_int4(a.x, b.x, a.y, b.y);
            *reinterpret_cast<int4*>(ad + 4) = make_int4(a.z, b.z, a.w, b.w);
        }
        float* sd = aSsh + (tid >> 1) * sStride + ((tid & 1) << 2);
        *reinterpret_cast<float2*>(sd) = make_float2(nas.x, nas.y);
        *reinterpret_cast<float2*>(sd + 2) = make_float2(nas.z, nas.w);
        uint4 sc16[G32NSUB];
        float d[G32NSUB];
#pragma unroll
        for (int j = 0; j < G32NSUB; j++) {
            unsigned int* wd = Wsh + (warp * 16 + j * 8 + lr) * G32W6 + (q << 2);
            *reinterpret_cast<uint4*>(wd) = nc[j][0];
            *reinterpret_cast<uint4*>(wd + 16) = nc[j][1];
            *reinterpret_cast<uint4*>(wd + 32) = nc[j][2];
            sc16[j] = nsc[j];
            d[j] = __half2float(__ushort_as_half(nd[j]));
        }
        __syncthreads();
        if (sb + 1 < nSB) fetch(sb + 1);

#pragma unroll
        for (int hs = 0; hs < 4; hs++) {
            const int hh = hs >> 1, s16 = hs & 1;
            unsigned int v[4][G32NSUB]; // the lane's four codes of each group of the half
#pragma unroll
            for (int j = 0; j < G32NSUB; j++) {
                const unsigned int* wr = Wsh + (warp * 16 + j * 8 + lr) * G32W6 + (s16 << 2) + q;
                const unsigned int qa = wr[hh << 4], qb = wr[(hh << 4) + 8], qh = wr[32 + (hh << 3)];
                v[0][j] = __vsub4((qa & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4), 0x20202020u);
                v[1][j] = __vsub4((qb & 0x0F0F0F0Fu) | (((qh >> 2) & 0x03030303u) << 4), 0x20202020u);
                v[2][j] = __vsub4(((qa >> 4) & 0x0F0F0F0Fu) | (((qh >> 4) & 0x03030303u) << 4), 0x20202020u);
                v[3][j] = __vsub4(((qb >> 4) & 0x0F0F0F0Fu) | (((qh >> 6) & 0x03030303u) << 4), 0x20202020u);
            }
#pragma unroll
            for (int pp = 0; pp < 2; pp++) {
                float s[2][G32NSUB][2];
#pragma unroll
                for (int h = 0; h < 2; h++) {
#pragma unroll
                    for (int j = 0; j < G32NSUB; j++) {
                        const float myS = __fmul_rn(d[j], (float)q6kScaleByte((hh << 3) + (((pp << 1) + h) << 1) + s16, sc16[j]));
                        s[h][j][0] = __shfl_sync(0xffffffffu, myS, q << 3);
                        s[h][j][1] = __shfl_sync(0xffffffffu, myS, (q << 3) + 4);
                    }
                }
#pragma unroll
                for (int i = 0; i < G32MSUB; i++) {
                    const int rr = i * 8 + lr;
                    const int* ar = Ash + rr * aStride + (((hh << 2) + (s16 << 1) + pp) << 3) + q * 2;
                    const float* sr = aSsh + rr * sStride + (hh << 2) + (pp << 1);
                    const int2 a = *reinterpret_cast<const int2*>(ar);
                    const float2 as = *reinterpret_cast<const float2*>(sr);
#pragma unroll
                    for (int j = 0; j < G32NSUB; j++) {
                        int c0 = 0, c1 = 0, e0 = 0, e1 = 0;
                        mma_g32_m8n8k16_s32(c0, c1, (unsigned int)a.x, v[pp * 2][j], c0, c1);
                        mma_g32_m8n8k16_s32(e0, e1, (unsigned int)a.y, v[pp * 2 + 1][j], e0, e1);
                        float f0 = facc[i][j][0], f1 = facc[i][j][1];
                        f0 = __fmaf_rn((float)c0, __fmul_rn(s[0][j][0], as.x), f0);
                        f0 = __fmaf_rn((float)e0, __fmul_rn(s[1][j][0], as.y), f0);
                        f1 = __fmaf_rn(smallIntToFloat32(c1), __fmul_rn(s[0][j][1], as.x), f1);
                        f1 = __fmaf_rn(smallIntToFloat32(e1), __fmul_rn(s[1][j][1], as.y), f1);
                        facc[i][j][0] = f0;
                        facc[i][j][1] = f1;
                    }
                }
            }
        }
    }
    g32Epilogue(facc, bias, m0, M, nWarp, N, lr, q, dst, accum);
}

} // extern "C"
