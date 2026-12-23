#include <cuda_fp16.h>

// gemm_w4a8_mma: tensor-core int4xint8 GEMM with GROUP SCALES, for prefill passes of M >= 16 rows. gemv_w4a8_rn's contract,
//   dst[m,n] = (sum_k dequant(W[n,k]) * A[m,k]) * aScale[m] + bias[n],
// computed on mma.sync instead of a warp-per-output-row dp4a GEMV that loops over M.
//
// NOT BIT-IDENTICAL to gemv_w4a8_rn, in one way: the cross-group float sum is re-associated. A 32-wide group's two m8n8k16 MMAs
// accumulate exactly in int32, and only the per-group fold `facc += float(c) * gs[n][g]` rounds, where the dp4a kernel rounds once a
// word. gemm_w4a8_tc80 (sm_80 and later) folds in the same order and equals this kernel bit for bit
// (TestGemmTC80_vsExact); a change to the fold order here breaks that.
//
// SCHEDULE. The kernel waits on global loads, not on arithmetic. So every load is a 16-byte vector (the scales 8), a step of
// GKSTEP elements is issued before the previous step's MMAs run (`fetch`), and both operands are staged in shared memory, the
// activation panel once for the block's four warps. The block reads each weight word once.
//
// THE sm_75 SHAPE: mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32, two per group. m16n8k16 and m16n8k32 need sm_80.
//
// FRAGMENTS, with q = lane % 4 and lr = lane / 4:
//   A 8x16 s8 row-major : row lr, k = 4q .. 4q+3, one activation word.
//   B 16x8 s8 col-major : column lr (a weight row n), k = 4q .. 4q+3. permuteFast (kernels.go) puts elements 8j..8j+3 in word j's low
//                         nibbles and 8j+4..8j+7 in its high ones, so the lane takes word q >> 1, high nibbles when q is odd.
//   C/D 8x8 s32         : row lr, columns 2q and 2q + 1, hence two weight rows' group scales a lane.
//
// WORK SPLIT: a 64 (M) x 64 (N) tile, 4 warps, each all 64 rows of M over its own 16 weight rows.
//
// SHARED MEMORY: activations [GBM][GKSTEP/4 + GAPAD] and weights [GBN][GKSTEP/8 + GWPAD] words. Each pad puts the eight rows a warp
// reads together in distinct banks. 14,336 bytes, so four blocks fit a Turing SM's 64 KB.
//
// PRECONDITION: K is a multiple of 32. A step past K folds zeros, which leave the sum's bits as they are.
//
// Regenerate with:  ./build_ptx.sh gemm_w4a8_mma

#define GBM 64      // M rows per block
#define GBN 64      // N columns per block
#define GWARPS 4
#define GKSTEP 128  // K elements staged per shared-memory pass
#define GAPAD 4     // padding words on a staged activation row
#define GWPAD 4     // padding words on a staged weight row
#define GMSUB 8     // m-subtiles per warp (64 rows / 8)
#define GNSUB 2     // n-subtiles per warp (16 cols / 8)

__device__ __forceinline__ void mma_m8n8k16_s32(int &d0, int &d1, unsigned int a, unsigned int b,
                                                int c0, int c1) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1}, {%2}, {%3}, {%4,%5};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a), "r"(b), "r"(c0), "r"(c1));
}

// smallIntToFloat is (float)c for |c| < 2^22, exactly, on the integer and FP pipes. Converting one of a lane's two sums this way and
// one with the cast keeps either pipe from holding up the fold.
__device__ __forceinline__ float smallIntToFloat(int c) {
    return __fsub_rn(__int_as_float(c + 0x4B400000), 12582912.0f);
}

// groupScales4 reads one weight row's four f16 scales from group g on, zero past the row's Kgroups. `aligned`: Kgroups is a multiple of
// 4, so the four sit in one aligned 8-byte vector.
__device__ __forceinline__ uint2 groupScales4(const __half* __restrict__ row, int g, int Kgroups, bool aligned) {
    if (aligned) return *reinterpret_cast<const uint2*>(row + g);
    const unsigned short* p = reinterpret_cast<const unsigned short*>(row) + g;
    unsigned int v[4];
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] = g + i < Kgroups ? (unsigned int)p[i] : 0u;
    return make_uint2(v[0] | (v[1] << 16), v[2] | (v[3] << 16));
}

extern "C" __global__ void gemm_w4a8_mma(
    const unsigned int* __restrict__ W, const int* __restrict__ A, const __half* __restrict__ gs,
    const float* __restrict__ aScale, const float* __restrict__ bias,
    int N, int Kwords, int Kgroups, int M, float* __restrict__ dst, int accum)
{
    const int aWords = 2 * Kwords;         // activation int words per row (4 int8 each)
    const int m0 = blockIdx.y * GBM;
    const int n0 = blockIdx.x * GBN;
    if (m0 >= M || n0 >= N) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q = lane & 3;                // 0..3: selects the k-quarter of a 16-wide chunk
    const int lr = lane >> 2;              // 0..7: the fragment's row (A/C) or column (B)
    const int nWarp = n0 + warp * 16;      // this warp's n-range: [nWarp, nWarp+16)
    const int steps = (Kwords + GKSTEP / 8 - 1) / (GKSTEP / 8);
    const bool aligned = (Kgroups & 3) == 0;

    extern __shared__ __align__(16) int sh[];
    int* Ash = sh;                         // [GBM][aStride]
    const int aStride = GKSTEP / 4 + GAPAD, wStride = GKSTEP / 8 + GWPAD;
    unsigned int* Wsh = reinterpret_cast<unsigned int*>(sh + GBM * aStride); // [GBN][wStride]

    float facc[GMSUB][GNSUB][2];
#pragma unroll
    for (int i = 0; i < GMSUB; i++)
#pragma unroll
        for (int j = 0; j < GNSUB; j++) { facc[i][j][0] = 0.f; facc[i][j][1] = 0.f; }

    // One step's global loads: 4 activation vectors, 2 weight vectors and 4 scale vectors a thread. Zero past M, N and K (a weight
    // nibble of 8 is zero).
    int4 na[4];
    uint4 nw[GNSUB];
    uint2 ns[GNSUB][2];
    auto fetch = [&](int s) {
        const int aw = (s << 5) + ((lane & 7) << 2), ww = (s << 4) + (q << 2);
#pragma unroll
        for (int x = 0; x < 4; x++) {
            const int m = m0 + warp * 16 + x * 4 + (lane >> 3);
            na[x] = make_int4(0, 0, 0, 0);
            if (m < M && aw < aWords) na[x] = *reinterpret_cast<const int4*>(A + (long)m * aWords + aw);
        }
#pragma unroll
        for (int j = 0; j < GNSUB; j++) {
            const int n = nWarp + j * 8 + lr;
            nw[j] = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
            if (n < N && ww < Kwords) nw[j] = *reinterpret_cast<const uint4*>(W + (long)n * Kwords + ww);
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int nn = nWarp + j * 8 + q * 2 + e;
                ns[j][e] = make_uint2(0u, 0u);
                if (nn < N) ns[j][e] = groupScales4(gs + (long)nn * Kgroups, s << 2, Kgroups, aligned);
            }
        }
    };

    fetch(0);
    for (int s = 0; s < steps; s++) {
        __syncthreads();
#pragma unroll
        for (int x = 0; x < 4; x++) {
            int* ad = Ash + (warp * 16 + x * 4 + (lane >> 3)) * aStride + ((lane & 7) << 2);
            *reinterpret_cast<int4*>(ad) = na[x];
        }
        uint2 cs[GNSUB][2];
#pragma unroll
        for (int j = 0; j < GNSUB; j++) {
            unsigned int* wd = Wsh + (warp * 16 + j * 8 + lr) * wStride + (q << 2);
            *reinterpret_cast<uint4*>(wd) = nw[j];
            cs[j][0] = ns[j][0];
            cs[j][1] = ns[j][1];
        }
        __syncthreads();
        if (s + 1 < steps) fetch(s + 1);

        // Each 32-wide group folds through its own int32 accumulator, then into f32 by its scale.
#pragma unroll
        for (int g = 0; g < GKSTEP / 32; g++) {
            unsigned int bf[GNSUB][2];
            float sc[GNSUB][2];
#pragma unroll
            for (int j = 0; j < GNSUB; j++) {
#pragma unroll
                for (int t = 0; t < 2; t++) {
                    const unsigned int w = Wsh[(warp * 16 + j * 8 + lr) * wStride + g * 4 + t * 2 + (q >> 1)];
                    bf[j][t] = __vsub4(((q & 1) ? (w >> 4) : w) & 0x0F0F0F0Fu, 0x08080808u);
                }
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const unsigned int two = g < 2 ? cs[j][e].x : cs[j][e].y;
                    sc[j][e] = __half2float(__ushort_as_half((unsigned short)((g & 1) ? two >> 16 : two & 0xffffu)));
                }
            }
#pragma unroll
            for (int i = 0; i < GMSUB; i++) {
                const int* ar = Ash + (i * 8 + lr) * aStride + g * 8 + q;
                const unsigned int a0 = (unsigned int)ar[0], a1 = (unsigned int)ar[4];
#pragma unroll
                for (int j = 0; j < GNSUB; j++) {
                    int c0 = 0, c1 = 0;
                    mma_m8n8k16_s32(c0, c1, a0, bf[j][0], c0, c1);
                    mma_m8n8k16_s32(c0, c1, a1, bf[j][1], c0, c1);
                    facc[i][j][0] = __fmaf_rn((float)c0, sc[j][0], facc[i][j][0]);
                    facc[i][j][1] = __fmaf_rn(smallIntToFloat(c1), sc[j][1], facc[i][j][1]);
                }
            }
        }
    }

    // Epilogue: per-row activation scale, bias, optional accumulate. Same as gemv_w4a8_rn's.
#pragma unroll
    for (int i = 0; i < GMSUB; i++) {
        const int m = m0 + i * 8 + lr;
        if (m >= M) continue;
        const float as = aScale[m];
#pragma unroll
        for (int j = 0; j < GNSUB; j++) {
            const int nA = nWarp + j * 8 + q * 2;
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int n = nA + e;
                if (n >= N) continue;
                const float val = __fmaf_rn(facc[i][j][e], as, (bias ? bias[n] : 0.f));
                dst[(long)m * N + n] = accum ? dst[(long)m * N + n] + val : val;
            }
        }
    }
}
