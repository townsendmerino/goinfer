#include <cuda_fp16.h>

// gemm_w4a8_tc80: the prefill weight GEMM for sm_80 and newer, sized for the passes a prefill actually runs (16-128 rows of
// tokens), with gemm_w4a8_mma's contract and argument list:
//
//   dst[m,n] = (sum_g float(sum_{k in g} q8(A[m,k]) * q4(W[n,k])) * gs[n,g]) * aScale[m] + bias[n]   (+ dst when accum)
//
// THE NUMERICS ARE gemm_w4a8_mma's. Each 32-wide group's dot is an exact int32 (one m16n8k32 per group, no rounding); the
// group folds into an fp32 accumulator by its f16 scale with an explicit fma, in group order; the epilogue is the same fma.
// The int32 -> fp32 conversion is exact either way (|group dot| <= 32 * 8 * 127 < 2^22), done with the magic-number add
// rather than cvt, which runs at a quarter rate on these parts and would otherwise cost more than the mma it follows.
//
// WHAT CHANGES AGAINST gemm_w4a8_mma:
//   - m16n8k32 (sm_80) instead of two m8n8k16 (the sm_75 form);
//   - the weight tile is staged in shared memory with coalesced 16-byte loads, unpacked to int8 ONCE there, and read with
//     ldmatrix, instead of each lane fetching its own word from global memory at every use;
//   - group scales are staged beside it, instead of a strided global load per thread per group;
//   - activations are read with ldmatrix too;
//   - the block is 16*TC_WARPS weight rows by TC_BM token rows, TC_BM a compile-time choice so a 48-row pass is not run
//     as a 64-row one.
//
// OPERANDS. A of the mma is the WEIGHTS (16 weight rows x 32 k, row-major), B is the ACTIVATIONS (32 k x 8 tokens, col-major,
// i.e. 8 token rows of 32 int8 each), C is [16 weight rows][8 tokens]. Warp w owns weight rows [16w, 16w+16) of the block's
// slice and every token row of it, so a weight fragment is loaded once per group and used TC_BM/8 times.
//
// SHARED LAYOUT. Both tiles are int8 rows of TC_KT bytes plus 16 bytes of pad: a row stride of TC_KT+16 = 144 bytes is 36
// words, so the 8 rows an ldmatrix phase reads start in banks 4r (r = 0..7) and the 16-byte rows never collide.
//
// Regenerate: ./build_ptx.sh gemm_w4a8_tc80 (the script builds this one as compute_80 PTX, not the directory's compute_75)

#ifndef TC_WARPS
#define TC_WARPS 4  // 64 weight rows a block: enough blocks to fill the SMs on a short pass
#endif
#define TC_BN (16 * TC_WARPS)  // weight rows per block
#define TC_KT 128              // k elements staged per pass: 4 groups
#define TC_G (TC_KT / 32)      // groups per pass
#define TC_RS (TC_KT + 16)     // shared row stride in bytes

__device__ __forceinline__ unsigned smem_u32(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

// ldsm_x4 takes a 32-bit shared-window address: the kernel converts its tile bases once, so the inner loop does not depend
// on the compiler hoisting a generic-to-shared conversion out of it.
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_s8_16832(int (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                             unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}

// i2f_exact: float(c) for |c| < 2^22, with an integer add and a float subtract (both full rate) instead of cvt.
__device__ __forceinline__ float i2f_exact(int c) {
    return __fsub_rn(__int_as_float(c + 0x4B400000), 12582912.0f);
}

__device__ __forceinline__ unsigned unpack_lo(unsigned w) { return __vsub4(w & 0x0F0F0F0Fu, 0x08080808u); }
__device__ __forceinline__ unsigned unpack_hi(unsigned w) { return __vsub4((w >> 4) & 0x0F0F0F0Fu, 0x08080808u); }

template <int BM>
__device__ __forceinline__ void gemm_tc80_impl(const unsigned int* __restrict__ W, const int* __restrict__ A,
                                               const __half* __restrict__ gs, const float* __restrict__ aScale,
                                               const float* __restrict__ bias, int N, int Kwords, int Kgroups, int M,
                                               float* __restrict__ dst, int accum) {
    static_assert(BM % 16 == 0, "token tiles go in ldmatrix.x4 pairs of 8");
    constexpr int NT = BM / 8;  // 8-token n-tiles of the mma
    __shared__ __align__(16) unsigned char Ws[TC_BN * TC_RS];
    __shared__ __align__(16) unsigned char As[BM * TC_RS];
    __shared__ float Ss[TC_BN][TC_G + 1];

    const int n0 = blockIdx.x * TC_BN;
    const int m0 = blockIdx.y * BM;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int lr = lane >> 2, tig = lane & 3;
    const int aWords = 2 * Kwords;  // activation words per token row (4 int8 each)
    const int K = Kwords * 8;

    const unsigned wsBase = smem_u32(Ws), asBase = smem_u32(As);
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    // Register prefetch: the next pass's global loads are issued before this pass's MMAs and written to shared after
    // them, so their latency hides behind the compute. One shared buffer; two barriers a pass.
    constexpr int T = TC_WARPS * 32;
    constexpr int WCH = TC_BN * TC_G / T;                     // weight chunks (and scales) per thread: 2
    constexpr int ACH = (BM * (TC_KT / 16) + T - 1) / T;      // activation chunks per thread
    static_assert(TC_BN * TC_G % T == 0, "weight chunks split evenly");
    uint4 wr[WCH], ar[ACH];
    float sr[WCH];
    auto load = [&](int k0) {
        const int g0 = k0 >> 5;
#pragma unroll
        for (int i = 0; i < WCH; i++) {
            const int c = threadIdx.x + i * T, r = c / TC_G, g = c - r * TC_G;
            wr[i] = make_uint4(0, 0, 0, 0);
            sr[i] = 0.f;
            if (n0 + r < N && g0 + g < Kgroups) {
                wr[i] = *reinterpret_cast<const uint4*>(W + (long)(n0 + r) * Kwords + (long)(g0 + g) * 4);
                sr[i] = __half2float(gs[(long)(n0 + r) * Kgroups + g0 + g]);
            }
        }
#pragma unroll
        for (int i = 0; i < ACH; i++) {
            const int c = threadIdx.x + i * T, r = c / (TC_KT / 16), q = c - r * (TC_KT / 16);
            const int kq = k0 + q * 16;  // this chunk's first k
            ar[i] = make_uint4(0, 0, 0, 0);
            if (r < BM && m0 + r < M && kq < K)
                ar[i] = *reinterpret_cast<const uint4*>(A + (long)(m0 + r) * aWords + (k0 >> 2) + q * 4);
        }
    };
    auto store = [&]() {
#pragma unroll
        for (int i = 0; i < WCH; i++) {
            const int c = threadIdx.x + i * T, r = c / TC_G, g = c - r * TC_G;
            uint4* d = reinterpret_cast<uint4*>(Ws + r * TC_RS + g * 32);
            // packed word j: low nibbles are k 8j..8j+3, high nibbles 8j+4..8j+7 (nibblePosFast), so the int8 words go lo, hi.
            d[0] = make_uint4(unpack_lo(wr[i].x), unpack_hi(wr[i].x), unpack_lo(wr[i].y), unpack_hi(wr[i].y));
            d[1] = make_uint4(unpack_lo(wr[i].z), unpack_hi(wr[i].z), unpack_lo(wr[i].w), unpack_hi(wr[i].w));
            Ss[r][g] = sr[i];
        }
#pragma unroll
        for (int i = 0; i < ACH; i++) {
            const int c = threadIdx.x + i * T, r = c / (TC_KT / 16), q = c - r * (TC_KT / 16);
            const int off = r * TC_RS + q * 16;  // byte offset of this chunk in the activation tile
            if (r < BM) *reinterpret_cast<uint4*>(As + off) = ar[i];
        }
    };

    load(0);
    for (int k0 = 0; k0 < K; k0 += TC_KT) {
        __syncthreads();
        store();
        __syncthreads();
        if (k0 + TC_KT < K) load(k0 + TC_KT);

#pragma unroll
        for (int g = 0; g < TC_G; g++) {
            // A fragment, 16 weight rows x 32 k: matrices (rows 0-7, k 0-15), (rows 8-15, k 0-15), (rows 0-7, k 16-31),
            // (rows 8-15, k 16-31) are a0..a3; lane L addresses row L%8 of matrix L/8.
            unsigned a0, a1, a2, a3;
            {
                const int row = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int kb = g * 32 + (lane >> 4) * 16;
                const int off = row * TC_RS + kb;
                ldsm_x4(a0, a1, a2, a3, wsBase + off);
            }
            const float s0 = Ss[warp * 16 + lr][g], s1 = Ss[warp * 16 + lr + 8][g];
#pragma unroll
            for (int j = 0; j < NT; j += 2) {
                // B fragments for token tiles j and j+1: (tile j, k 0-15), (tile j, k 16-31), (tile j+1, k 0-15),
                // (tile j+1, k 16-31).
                unsigned b0, b1, b2, b3;
                {
                    const int row = (j + (lane >> 4)) * 8 + (lane & 7);
                    const int kb = g * 32 + ((lane >> 3) & 1) * 16;
                    const int off = row * TC_RS + kb;
                    ldsm_x4(b0, b1, b2, b3, asBase + off);
                }
                int c0[4], c1[4];
                mma_s8_16832(c0, a0, a1, a2, a3, b0, b1);
                mma_s8_16832(c1, a0, a1, a2, a3, b2, b3);
                // c[0], c[1]: weight row lr, tokens 2*tig, +1; c[2], c[3]: weight row lr+8.
                acc[j][0] = __fmaf_rn(i2f_exact(c0[0]), s0, acc[j][0]);
                acc[j][1] = __fmaf_rn(i2f_exact(c0[1]), s0, acc[j][1]);
                acc[j][2] = __fmaf_rn(i2f_exact(c0[2]), s1, acc[j][2]);
                acc[j][3] = __fmaf_rn(i2f_exact(c0[3]), s1, acc[j][3]);
                acc[j + 1][0] = __fmaf_rn(i2f_exact(c1[0]), s0, acc[j + 1][0]);
                acc[j + 1][1] = __fmaf_rn(i2f_exact(c1[1]), s0, acc[j + 1][1]);
                acc[j + 1][2] = __fmaf_rn(i2f_exact(c1[2]), s1, acc[j + 1][2]);
                acc[j + 1][3] = __fmaf_rn(i2f_exact(c1[3]), s1, acc[j + 1][3]);
            }
        }
    }

    // Epilogue: as gemm_w4a8_mma's.
#pragma unroll
    for (int j = 0; j < NT; j++) {
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int n = n0 + warp * 16 + lr + (e >> 1) * 8;
            const int m = m0 + j * 8 + tig * 2 + (e & 1);
            if (n >= N || m >= M) continue;
            const float val = __fmaf_rn(acc[j][e], aScale[m], bias ? bias[n] : 0.f);
            dst[(long)m * N + n] = accum ? dst[(long)m * N + n] + val : val;
        }
    }
}

// The token tiles launchgeom.GemmTC80Tile picks from. 96 and 128 are left out: ~150 registers a thread, one block an SM.
extern "C" __global__ void __launch_bounds__(TC_WARPS * 32) gemm_w4a8_tc80_bm16(
    const unsigned int* __restrict__ W, const int* __restrict__ A, const __half* __restrict__ gs, const float* __restrict__ aScale,
    const float* __restrict__ bias, int N, int Kwords, int Kgroups, int M, float* __restrict__ dst, int accum) {
    gemm_tc80_impl<16>(W, A, gs, aScale, bias, N, Kwords, Kgroups, M, dst, accum);
}

extern "C" __global__ void __launch_bounds__(TC_WARPS * 32) gemm_w4a8_tc80_bm32(
    const unsigned int* __restrict__ W, const int* __restrict__ A, const __half* __restrict__ gs, const float* __restrict__ aScale,
    const float* __restrict__ bias, int N, int Kwords, int Kgroups, int M, float* __restrict__ dst, int accum) {
    gemm_tc80_impl<32>(W, A, gs, aScale, bias, N, Kwords, Kgroups, M, dst, accum);
}

extern "C" __global__ void __launch_bounds__(TC_WARPS * 32) gemm_w4a8_tc80_bm48(
    const unsigned int* __restrict__ W, const int* __restrict__ A, const __half* __restrict__ gs, const float* __restrict__ aScale,
    const float* __restrict__ bias, int N, int Kwords, int Kgroups, int M, float* __restrict__ dst, int accum) {
    gemm_tc80_impl<48>(W, A, gs, aScale, bias, N, Kwords, Kgroups, M, dst, accum);
}

extern "C" __global__ void __launch_bounds__(TC_WARPS * 32) gemm_w4a8_tc80_bm64(
    const unsigned int* __restrict__ W, const int* __restrict__ A, const __half* __restrict__ gs, const float* __restrict__ aScale,
    const float* __restrict__ bias, int N, int Kwords, int Kgroups, int M, float* __restrict__ dst, int accum) {
    gemm_tc80_impl<64>(W, A, gs, aScale, bias, N, Kwords, Kgroups, M, dst, accum);
}
