// gemm_f16_tc80.cu — the towers' W16A32 projection on f16 tensor cores: dst[M][N] (+)= A[M][K] · W[N][K]ᵀ + bias, W f16, A f32. It is
// gemm_bf16_tc80.cu with IEEE half operands, for a checkpoint whose weights f16 holds exactly (Whisper large-v3-turbo's are published in it). Each
// activation is rounded to f16 (nearest-even) for the MMA and every product accumulates in f32 (mma.sync m16n8k16 f16 -> f32), so a row's result differs
// from the f32 GEMM's by the activation rounding and the summation order, and does not depend on the other rows or on M. An activation past f16's 65504
// becomes an infinity: the caller gives it rows that follow a LayerNorm, a GELU or a softmax.
//
// A 256-thread block computes a 128x128 tile of dst, each of its eight warps a 64x32 part of it (four m16 by four n8 MMA tiles); the K loop stages 32 columns
// of both operands a step, as gemm_bf16_tc80.cu does for its 64x64 tile. An operand row is read once per tile along the other side, and at the towers' shapes
// that reading is what takes the time: twice the side halves it.
//
// Built twice: gemm_f16_tc80.ptx at compute_80, and gemm_f16_tc80_sm75.ptx at compute_75 for a card without m16n8k16, the same kernels but for mma_f16. A
// tower loads the first the device runs and keeps its f32 weights and GEMM when it runs neither.
//
// Regenerate with:  ./build_ptx.sh gemm_f16_tc80

#include <cuda_fp16.h>

#define TB_M 128
#define TB_N 128
#define TB_K 32
#define TB_LD 40 // TB_K plus 8 halves of padding: rows stay 4-byte aligned and the fragment loads spread over the banks

__device__ __forceinline__ void mma_f16(float* c, const unsigned int* a, const unsigned int* b) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    // m16n8k16 needs sm_80. Its operands hold columns 0-7 in a[0], a[1], b[0] and 8-15 in the rest, so it is two of sm_75's m16n8k8.
    #pragma unroll
    for (int h = 0; h < 2; h++)
        asm volatile(
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[2*h]), "r"(a[2*h + 1]), "r"(b[h]));
#endif
}

#define AH_T 64  // queries of a block, keys of a tile, and the head dim
#define AH_LD 66 // a row's halves with 2 of padding: 33 words, so a column's neighbours lie in different banks

__device__ __forceinline__ unsigned int half_pair(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<unsigned int*>(&h);
}

__device__ __forceinline__ unsigned int half_at(const __half* x, int i) { return *reinterpret_cast<const unsigned int*>(x + i); }

// attn_stage loads rows r0 .. r0+63 of one head ([T, stride], zeros past T) into a tile: [row][d], or [d][row] when transposed.
template <bool TR>
__device__ __forceinline__ void attn_stage(const float* __restrict__ src, __half* __restrict__ dst, int r0, int T, long stride, int tid) {
    #pragma unroll
    for (int i = tid; i < AH_T * AH_T / 4; i += 128) {
        int r = i >> 4, d = (i & 15) * 4;
        float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r0 + r < T) x = *reinterpret_cast<const float4*>(src + (long)(r0 + r)*stride + d);
        if (TR) {
            dst[d*AH_LD + r] = __float2half_rn(x.x);
            dst[(d + 1)*AH_LD + r] = __float2half_rn(x.y);
            dst[(d + 2)*AH_LD + r] = __float2half_rn(x.z);
            dst[(d + 3)*AH_LD + r] = __float2half_rn(x.w);
        } else {
            *reinterpret_cast<unsigned int*>(dst + r*AH_LD + d) = half_pair(x.x, x.y);
            *reinterpret_cast<unsigned int*>(dst + r*AH_LD + d + 2) = half_pair(x.z, x.w);
        }
    }
}

extern "C" {

// gemm_f16f32_tc80: dst[m,n] (+)= sum_k W[n,k] * A[m,k] + bias[n] (bias may be null). Grid: x = ceil(N/128), y = ceil(M/128).
__global__ void __launch_bounds__(256) gemm_f16f32_tc80(const __half* __restrict__ W, const float* __restrict__ A,
                                                         const float* __restrict__ bias, int N, int K, int M, float* __restrict__ dst,
                                                         int accum) {
    __shared__ __align__(16) __half As[TB_M * TB_LD];
    __shared__ __align__(16) __half Ws[TB_N * TB_LD];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int m0 = blockIdx.y * TB_M, n0 = blockIdx.x * TB_N;
    int wm = (warp >> 2) * 64, wn = (warp & 3) * 32;
    const bool quads = (K & 3) == 0; // rows start on a multiple of four: whole vectors can be read
    float c[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) c[i][j][e] = 0.f;
    for (int k0 = 0; k0 < K; k0 += TB_K) {
        // Stage the slice, 128 rows of 32 columns of each operand, zeros past M, N and K.
        if (quads) {
            #pragma unroll
            for (int i = tid; i < TB_M * TB_K / 4; i += 256) {
                int r = i >> 3, cc = (i & 7) * 4, kk = k0 + cc;
                float4 av = make_float4(0.f, 0.f, 0.f, 0.f);
                uint2 wv = make_uint2(0, 0);
                if (m0 + r < M && kk < K) av = *reinterpret_cast<const float4*>(A + (long long)(m0 + r)*K + kk);
                if (n0 + r < N && kk < K) wv = *reinterpret_cast<const uint2*>(W + (long long)(n0 + r)*K + kk);
                uint2 ah = make_uint2(half_pair(av.x, av.y), half_pair(av.z, av.w));
                *reinterpret_cast<uint2*>(As + r*TB_LD + cc) = ah;
                *reinterpret_cast<uint2*>(Ws + r*TB_LD + cc) = wv;
            }
        } else {
            for (int i = tid; i < TB_M * TB_K; i += 256) {
                int r = i >> 5, cc = i & 31, kk = k0 + cc;
                float av = (m0 + r < M && kk < K) ? A[(long long)(m0 + r)*K + kk] : 0.f;
                As[r*TB_LD + cc] = __float2half_rn(av);
                Ws[r*TB_LD + cc] = (n0 + r < N && kk < K) ? W[(long long)(n0 + r)*K + kk] : __float2half_rn(0.f);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < TB_K; ks += 16) {
            unsigned int a[4][4], b[4][2];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int at = (wm + i*16 + g)*TB_LD + ks + 2*t;
                a[i][0] = half_at(As, at);
                a[i][1] = half_at(As, at + 8*TB_LD);
                a[i][2] = half_at(As, at + 8);
                a[i][3] = half_at(As, at + 8*TB_LD + 8);
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int at = (wn + j*8 + g)*TB_LD + ks + 2*t;
                b[j][0] = half_at(Ws, at);
                b[j][1] = half_at(Ws, at + 8);
            }
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 4; j++) mma_f16(c[i][j], a[i], b[j]);
        }
        __syncthreads();
    }
    // c[i][j]: rows wm+16i+g (e 0,1) and +8 (e 2,3), columns wn+8j+2t and +1.
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int m = m0 + wm + i*16 + g + (e >> 1)*8;
                int n = n0 + wn + j*8 + 2*t + (e & 1);
                if (m < M && n < N) {
                    float val = __fadd_rn(c[i][j][e], bias ? bias[n] : 0.f);
                    long long o = (long long)m*N + n;
                    dst[o] = accum ? __fadd_rn(dst[o], val) : val;
                }
            }
        }
    }
}

// linear_f16_rows: whisper_decoder.cu's whisper_linear over f16 weights, for a decode step's one row: out[m, N] = a[m, K] · w[N, K]ᵀ + bias. The weights
// widen to f32 exactly and the sums run in the same order, so its output is whisper_linear's to the bit; it reads half the memory, which is what a step waits for.
__global__ void __launch_bounds__(256) linear_f16_rows(const float* __restrict__ a, const __half* __restrict__ w, const float* __restrict__ bias,
                                                        float* __restrict__ out, int N, int K) {
    const int lane = threadIdx.x & 31, j = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (j >= N) return;
    const float* ar = a + (long)blockIdx.y * K;
    const __half* wr = w + (long)j * K;
    float s = 0.f;
    #pragma unroll 4
    for (int c = lane; c < K; c += 32) s = __fmaf_rn(ar[c], __half2float(wr[c]), s);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
    if (lane == 0) out[(long)blockIdx.y * N + j] = bias ? __fadd_rn(s, bias[j]) : s;
}

// attn_f16_hd64_tc80: the towers' bidirectional attention, softmax(scale * q k^T) v, at head dim 64 on the tensor cores. It is tower_base.cu's
// tower_attn_hd64 (same buffers, same online softmax in base 2, same planted defects) with q, k, v and the probabilities rounded to f16 and both products
// summed in f32. One block is one head by 64 queries; each of its four warps has 16 of them against a tile of 64 keys. A thread's scores lie in registers as
// the first product leaves them, which is how the second wants its left operand, so the probabilities never pass through shared memory.
// Grid: x = ceil(T/64), y = nH. sl2 is the scale times log2(e); dbg as tower_attn_hd64's: 1 skips the rescale when the running max moves, 2 lets the key
// mask run one past the segment, 3 reads each V tile one key late.
__global__ void __launch_bounds__(128) attn_f16_hd64_tc80(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                                          float* __restrict__ out, int T, int nH, float sl2, int dbg) {
    __shared__ __align__(16) __half Qs[AH_T * AH_LD];
    __shared__ __align__(16) __half Ks[AH_T * AH_LD];
    __shared__ __align__(16) __half Vs[AH_T * AH_LD];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int h = blockIdx.y, q0 = blockIdx.x * AH_T, wm = warp * 16;
    const long stride = (long)nH * AH_T;
    const int kvalid = dbg == 2 ? T + 1 : T;
    attn_stage<false>(q + h*AH_T, Qs, q0, T, stride, tid);
    __syncthreads();
    unsigned int qa[4][4];
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        int at = (wm + g)*AH_LD + s*16 + 2*t;
        qa[s][0] = half_at(Qs, at);
        qa[s][1] = half_at(Qs, at + 8*AH_LD);
        qa[s][2] = half_at(Qs, at + 8);
        qa[s][3] = half_at(Qs, at + 8*AH_LD + 8);
    }
    // Per thread, two query rows (r 0: wm+g, 1: wm+g+8) by columns 8j+2t and +1, as an m16n8 result lies: c[j][2r + e].
    float m[2], l[2], acc[8][4];
    #pragma unroll
    for (int r = 0; r < 2; r++) { m[r] = __int_as_float(0xff800000); l[r] = 0.f; }
    #pragma unroll
    for (int j = 0; j < 8; j++)
        #pragma unroll
        for (int e = 0; e < 4; e++) acc[j][e] = 0.f;
    for (int k0 = 0; k0 < T; k0 += AH_T) {
        attn_stage<false>(k + h*AH_T, Ks, k0, T, stride, tid);
        attn_stage<true>(v + h*AH_T, Vs, k0 + (dbg == 3 ? 1 : 0), T, stride, tid);
        __syncthreads();
        float c[8][4];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            #pragma unroll
            for (int e = 0; e < 4; e++) c[j][e] = 0.f;
            #pragma unroll
            for (int s = 0; s < 4; s++) {
                unsigned int b[2];
                int at = (j*8 + g)*AH_LD + s*16 + 2*t;
                b[0] = half_at(Ks, at);
                b[1] = half_at(Ks, at + 8);
                mma_f16(c[j], qa[s], b);
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            float mt = __int_as_float(0xff800000);
            #pragma unroll
            for (int j = 0; j < 8; j++)
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    float a = (k0 + j*8 + 2*t + e < kvalid) ? __fmul_rn(c[j][2*r + e], sl2) : __int_as_float(0xff800000);
                    c[j][2*r + e] = a;
                    mt = fmaxf(mt, a);
                }
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
            mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
            const float mn = fmaxf(m[r], mt);
            const float alpha = dbg == 1 ? 1.f : exp2f(__fsub_rn(m[r], mn));
            float ps = 0.f;
            #pragma unroll
            for (int j = 0; j < 8; j++)
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    c[j][2*r + e] = exp2f(__fsub_rn(c[j][2*r + e], mn));
                    ps = __fadd_rn(ps, c[j][2*r + e]);
                    acc[j][2*r + e] = __fmul_rn(acc[j][2*r + e], alpha);
                }
            ps = __fadd_rn(ps, __shfl_xor_sync(0xffffffffu, ps, 1));
            ps = __fadd_rn(ps, __shfl_xor_sync(0xffffffffu, ps, 2));
            l[r] = __fmaf_rn(l[r], alpha, ps);
            m[r] = mn;
        }
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            unsigned int pa[4];
            pa[0] = half_pair(c[2*s][0], c[2*s][1]);
            pa[1] = half_pair(c[2*s][2], c[2*s][3]);
            pa[2] = half_pair(c[2*s + 1][0], c[2*s + 1][1]);
            pa[3] = half_pair(c[2*s + 1][2], c[2*s + 1][3]);
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                unsigned int b[2];
                int at = (j*8 + g)*AH_LD + s*16 + 2*t;
                b[0] = half_at(Vs, at);
                b[1] = half_at(Vs, at + 8);
                mma_f16(acc[j], pa, b);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        int row = q0 + wm + g + r*8;
        if (row >= T) continue;
        #pragma unroll
        for (int j = 0; j < 8; j++)
            #pragma unroll
            for (int e = 0; e < 2; e++) out[(long)row*stride + h*AH_T + j*8 + 2*t + e] = __fdiv_rn(acc[j][2*r + e], l[r]);
    }
}

} // extern "C"
