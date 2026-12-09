// moe_rows.cu — grouped, exact expert GEMVs for the expert-major MoE prefill (cuda/moe_expert_major.go).
//
// The expert-major path runs every (row, rank) pair routed to an expert as its own three launches: the gate||up GEMV,
// glu_quant, the down GEMV. The kernels here take all of one expert's pairs in one launch each, so a prefill chunk issues
// a few hundred launches per layer instead of ~3 per pair, and an expert's weight words are loaded once for a tile of
// pairs rather than once per pair.
//
// Exactness is the contract: every output element is the value gemv_w4a8_moe (moe.cu, the audited moe.ptx) stores for the
// same weight row and activation row, bit for bit. A pair keeps its own accumulator across the whole of K, in the same lane
// order, with the same per-word rounding and the same shuffle tree; only the number of rows sharing one weight load
// changes. moe.ptx's float sequence per 64-word step is mul(s1, p1) -> fma(s0, p0, .) -> add(facc, .), and a single fma
// per word in the ragged tail; both are written here as explicit intrinsics, so no compiler choice remains
// (FMA-linted, kernel_fma_lint_test.go). The gates are in cuda/moe_rows_test.go.

#include <cuda_fp16.h>

#define MR_ROWS 8 // pairs (activation rows) one warp carries per weight row

extern "C" {

// gemv_w4a8_moe_rows: for n pairs p = 0..nPairs-1 and weight rows row = 0..N-1 of the expert in cache slot slotIdx[0]:
//   dst[(dIdx ? dIdx[p] : p) * N + row] = (sum over K of dequant(W[slot*N + row, k]) * A[aIdx ? aIdx[p] : p, k]) * aScale[arow]
// A is int8 packed four per int, 2*Kwords ints per row. One warp per weight row per MR_ROWS-pair tile; grid.y walks the tiles.
__global__ void gemv_w4a8_moe_rows(const unsigned int* __restrict__ W, const int* __restrict__ a,
                                   const __half* __restrict__ gs, const float* __restrict__ aScale,
                                   const unsigned int* __restrict__ slotIdx, int N, int Kwords, int Kgroups,
                                   const unsigned int* __restrict__ aIdx, const unsigned int* __restrict__ dIdx,
                                   int nPairs, float* __restrict__ dst) {
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    if (row >= N) return;
    int lane = threadIdx.x & 31;
    int p0 = blockIdx.y * MR_ROWS;
    int np = nPairs - p0;
    if (np > MR_ROWS) np = MR_ROWS;
    long wrow = (long)slotIdx[0] * N + row;
    const unsigned int* wr = W + wrow * Kwords;
    const __half* sr = gs + wrow * Kgroups;
    const int* ar[MR_ROWS];
    float facc[MR_ROWS];
    long arow[MR_ROWS];
#pragma unroll
    for (int j = 0; j < MR_ROWS; j++) {
        arow[j] = 0;
        ar[j] = a;
        facc[j] = 0.f;
        if (j < np) {
            arow[j] = aIdx ? (long)aIdx[p0 + j] : (long)(p0 + j);
            long aoff = (long)arow[j] * 2 * Kwords;
            ar[j] = a + aoff;
        }
    }
    int base = 0;
    for (; base + 64 <= Kwords; base += 64) {
        int wi = base + lane, wj = wi + 32;
        unsigned int w0 = wr[wi], w1 = wr[wj];
        float s0 = __half2float(sr[wi >> 2]), s1 = __half2float(sr[wj >> 2]);
        int l0 = (int)__vsub4(w0 & 0x0F0F0F0Fu, 0x08080808u), h0 = (int)__vsub4((w0 >> 4) & 0x0F0F0F0Fu, 0x08080808u);
        int l1 = (int)__vsub4(w1 & 0x0F0F0F0Fu, 0x08080808u), h1 = (int)__vsub4((w1 >> 4) & 0x0F0F0F0Fu, 0x08080808u);
#pragma unroll
        for (int j = 0; j < MR_ROWS; j++) {
            if (j < np) {
                int q0 = 0, q1 = 0;
                q0 = __dp4a(l0, ar[j][2 * wi], q0);
                q0 = __dp4a(h0, ar[j][2 * wi + 1], q0);
                q1 = __dp4a(l1, ar[j][2 * wj], q1);
                q1 = __dp4a(h1, ar[j][2 * wj + 1], q1);
                facc[j] = __fadd_rn(facc[j], __fmaf_rn(s0, (float)q0, __fmul_rn(s1, (float)q1)));
            }
        }
    }
    for (; base < Kwords; base += 32) {
        int wi = base + lane;
        if (wi < Kwords) { // ragged tail: Kwords need NOT be a multiple of 32
            unsigned int word = wr[wi];
            float s = __half2float(sr[wi >> 2]);
            int l = (int)__vsub4(word & 0x0F0F0F0Fu, 0x08080808u), h = (int)__vsub4((word >> 4) & 0x0F0F0F0Fu, 0x08080808u);
#pragma unroll
            for (int j = 0; j < MR_ROWS; j++) {
                if (j < np) {
                    int q = 0;
                    q = __dp4a(l, ar[j][2 * wi], q);
                    q = __dp4a(h, ar[j][2 * wi + 1], q);
                    facc[j] = __fmaf_rn((float)q, s, facc[j]);
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < MR_ROWS; j++) {
        if (j < np) {
            float f = facc[j];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) f = __fadd_rn(f, __shfl_down_sync(0xffffffffu, f, off));
            if (lane == 0) {
                long drow = dIdx ? (long)dIdx[p0 + j] : (long)(p0 + j);
                dst[drow * N + row] = __fmul_rn(f, aScale[arow[j]]);
            }
        }
    }
}

#define MT_WR 4 // weight rows one warp carries in gemv_w4a8_moe_tile

// gemv_w4a8_moe_tile: gemv_w4a8_moe_rows with MT_WR weight rows a warp, so one read of a pair's activation words feeds
// MT_WR accumulators. Each (weight row, pair) keeps gemv_w4a8_moe_rows' accumulator per lane, its operand order and its
// shuffle tree, so every output element is that kernel's bit for bit. grid.x walks ceil(N / (warps a block * MT_WR)).
__global__ void gemv_w4a8_moe_tile(const unsigned int* __restrict__ W, const int* __restrict__ a,
                                   const __half* __restrict__ gs, const float* __restrict__ aScale,
                                   const unsigned int* __restrict__ slotIdx, int N, int Kwords, int Kgroups,
                                   const unsigned int* __restrict__ aIdx, const unsigned int* __restrict__ dIdx,
                                   int nPairs, float* __restrict__ dst) {
    int row0 = (blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32)) * MT_WR;
    if (row0 >= N) return;
    int lane = threadIdx.x & 31;
    int p0 = blockIdx.y * MR_ROWS;
    int np = nPairs - p0;
    if (np > MR_ROWS) np = MR_ROWS;
    const unsigned int* wr[MT_WR];
    const __half* sr[MT_WR];
#pragma unroll
    for (int r = 0; r < MT_WR; r++) {
        int row = row0 + r < N ? row0 + r : row0; // a row past N reads row0 and is not written
        long wrow = (long)slotIdx[0] * N + row;
        wr[r] = W + wrow * Kwords;
        sr[r] = gs + wrow * Kgroups;
    }
    const int* ar[MR_ROWS];
    long arow[MR_ROWS];
    float facc[MT_WR][MR_ROWS];
#pragma unroll
    for (int j = 0; j < MR_ROWS; j++) {
        arow[j] = 0;
        ar[j] = a;
        if (j < np) {
            arow[j] = aIdx ? (long)aIdx[p0 + j] : (long)(p0 + j);
            ar[j] = a + (long)arow[j] * 2 * Kwords;
        }
#pragma unroll
        for (int r = 0; r < MT_WR; r++) facc[r][j] = 0.f;
    }
    int base = 0;
    for (; base + 64 <= Kwords; base += 64) {
        int wi = base + lane, wj = wi + 32;
        int l0[MT_WR], h0[MT_WR], l1[MT_WR], h1[MT_WR];
        float s0[MT_WR], s1[MT_WR];
#pragma unroll
        for (int r = 0; r < MT_WR; r++) {
            unsigned int w0 = wr[r][wi], w1 = wr[r][wj];
            s0[r] = __half2float(sr[r][wi >> 2]); s1[r] = __half2float(sr[r][wj >> 2]);
            l0[r] = (int)__vsub4(w0 & 0x0F0F0F0Fu, 0x08080808u); h0[r] = (int)__vsub4((w0 >> 4) & 0x0F0F0F0Fu, 0x08080808u);
            l1[r] = (int)__vsub4(w1 & 0x0F0F0F0Fu, 0x08080808u); h1[r] = (int)__vsub4((w1 >> 4) & 0x0F0F0F0Fu, 0x08080808u);
        }
#pragma unroll
        for (int j = 0; j < MR_ROWS; j++) {
            if (j < np) {
                int a0 = ar[j][2 * wi], a1 = ar[j][2 * wi + 1], a2 = ar[j][2 * wj], a3 = ar[j][2 * wj + 1];
#pragma unroll
                for (int r = 0; r < MT_WR; r++) {
                    int q0 = 0, q1 = 0;
                    q0 = __dp4a(l0[r], a0, q0);
                    q0 = __dp4a(h0[r], a1, q0);
                    q1 = __dp4a(l1[r], a2, q1);
                    q1 = __dp4a(h1[r], a3, q1);
                    facc[r][j] = __fadd_rn(facc[r][j], __fmaf_rn(s0[r], (float)q0, __fmul_rn(s1[r], (float)q1)));
                }
            }
        }
    }
    for (; base < Kwords; base += 32) {
        int wi = base + lane;
        if (wi < Kwords) { // ragged tail: Kwords need NOT be a multiple of 32
#pragma unroll
            for (int r = 0; r < MT_WR; r++) {
                unsigned int word = wr[r][wi];
                float s = __half2float(sr[r][wi >> 2]);
                int l = (int)__vsub4(word & 0x0F0F0F0Fu, 0x08080808u), h = (int)__vsub4((word >> 4) & 0x0F0F0F0Fu, 0x08080808u);
#pragma unroll
                for (int j = 0; j < MR_ROWS; j++) {
                    if (j < np) {
                        int q = 0;
                        q = __dp4a(l, ar[j][2 * wi], q);
                        q = __dp4a(h, ar[j][2 * wi + 1], q);
                        facc[r][j] = __fmaf_rn((float)q, s, facc[r][j]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < MT_WR; r++) {
#pragma unroll
        for (int j = 0; j < MR_ROWS; j++) {
            if (j < np) {
                float f = facc[r][j];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) f = __fadd_rn(f, __shfl_down_sync(0xffffffffu, f, off));
                if (lane == 0 && row0 + r < N) {
                    long drow = dIdx ? (long)dIdx[p0 + j] : (long)(p0 + j);
                    dst[drow * N + row0 + r] = __fmul_rn(f, aScale[arow[j]]);
                }
            }
        }
    }
}

#define ACT_GELU_TANH 0
#define ACT_SILU      1

// glu_quant_rows: glu_quant (glue.cu) for M rows of a [M][gStride] gate||up buffer (gate at gOff, up at uOff, both I wide),
// one block per row: act(g)*u, then the symmetric int8 quantization. q is [M][I/4] ints, scale [M], dscr [M][I] floats. The
// body is glu_quant's, line for line; only the row offsets are new.
__global__ void glu_quant_rows(const float* __restrict__ gu, int gStride, int gOff, int uOff, int I, int act,
                               int* __restrict__ q, float* __restrict__ scale, float* __restrict__ dscr) {
    int m = blockIdx.x;
    const float* g = gu + (long)m * gStride;
    const float* u = g;
    float* dscratch = dscr + (long)m * I;
    int* qr = q + (long)m * (I / 4);
    extern __shared__ float red[];
    int t = threadIdx.x, nt = blockDim.x;
    float ma = 0.f;
    for (int k = t; k < I; k += nt) {
        float x = g[gOff + k], a;
        if (act == ACT_SILU) {
            a = x / (1.f + __expf(-x));
        } else {
            a = 0.5f * x * (1.f + tanhf(0.7978845608028654f * (__fmaf_rn(0.044715f, __fmul_rn(__fmul_rn(x, x), x), x))));
        }
        float d = a * u[uOff + k]; dscratch[k] = d; ma = fmaxf(ma, fabsf(d));
    }
    for (int o = 16; o > 0; o >>= 1) ma = fmaxf(ma, __shfl_down_sync(0xffffffff, ma, o));
    int lane = t & 31, warp = t >> 5, nWarps = (nt + 31) >> 5;
    if (lane == 0) red[warp] = ma;
    __syncthreads();
    if (warp == 0) {
        float mv = (lane < nWarps) ? red[lane] : 0.f;
        for (int o = 16; o > 0; o >>= 1) mv = fmaxf(mv, __shfl_down_sync(0xffffffff, mv, o));
        if (lane == 0) red[0] = mv;
    }
    __syncthreads();
    float sc = red[0] / 127.f; float inv = sc > 0.f ? 1.f / sc : 0.f;
    if (t == 0) scale[m] = sc;
    for (int j = t; j < I / 4; j += nt) {
        int packed = 0;
        for (int b = 0; b < 4; b++) { int v = __float2int_rn(dscratch[4 * j + b] * inv); v = max(-127, min(127, v)); packed |= (v & 0xff) << (8 * b); }
        qr[j] = packed;
    }
}

// MRR_NEG_INF, MRR_MAX_E and MRR_MAX_G are moe.cu's MOE_NEG_INF, MOE_MAX_E and MOE_MAX_G: moe_route_rows keeps moe_route's
// scratch sizes, and the build declines a router over them.
#define MRR_NEG_INF (-__int_as_float(0x7f800000))
#define MRR_MAX_E 512
#define MRR_MAX_G 64

// gemv_f32_a8_rows: the router projection gemv_f32_a8 (moe.cu) for M activation rows in one launch.
//   dst[m*N + n] = (sum over K of W[n, k] * A[m, k]) * aScale[m]
// A is int8 packed four per int, K/4 ints per row. One block per (output row n = blockIdx.x, activation row m = blockIdx.y),
// at gemv_f32_a8's block width: the per-thread stride, the chained multiply-add over a word's four bytes, the shared-memory
// tree and the final multiply by the scale are that kernel's sequence in moe.ptx, written as explicit intrinsics.
__global__ void gemv_f32_a8_rows(const float* __restrict__ W, const int* __restrict__ a,
                                 const float* __restrict__ aScale, int N, int K, float* __restrict__ dst) {
    int n = blockIdx.x, m = blockIdx.y;
    if (n >= N) return;
    const float* wr = W + (long)n * K;
    const int* ar = a + (long)m * (K / 4);
    int t = threadIdx.x, nt = blockDim.x;
    float acc = 0.f;
    for (int k4 = t; k4 < K / 4; k4 += nt) {
        int packed = ar[k4];
        #pragma unroll
        for (int b = 0; b < 4; b++) {
            int q = (int)(char)((packed >> (8 * b)) & 0xff);
            acc = __fmaf_rn(wr[4 * k4 + b], (float)q, acc);
        }
    }
    extern __shared__ float red[];
    red[t] = acc; __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) { if (t < o) red[t] = __fadd_rn(red[t], red[t + o]); __syncthreads(); }
    if (t == 0) dst[(long)m * N + n] = __fmul_rn(red[0], aScale[m]);
}

// moe_route_rows: moe_route (moe.cu) for M rows in one launch, one thread per row over a flat grid. Row m reads
// logits[m*nE ..], and writes outIdx[m*k ..] and outWgt[m*k ..]; the statements per row are moe_route's, in its order.
__global__ void moe_route_rows(const float* __restrict__ logitsAll, const float* __restrict__ bias,
                               unsigned int* __restrict__ outIdxAll, float* __restrict__ outWgtAll,
                               int nE, int k, int sigmoid, int norm, float scale,
                               int nGroup, int topkGroup, int M) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    const float* logits = logitsAll + (long)m * nE;
    unsigned int* outIdx = outIdxAll + (long)m * k;
    float* outWgt = outWgtAll + (long)m * k;
    float score[MRR_MAX_E];
    float sel[MRR_MAX_E];
    if (sigmoid) {
        for (int i = 0; i < nE; i++) score[i] = 1.0f / (1.0f + __expf(-logits[i]));
    } else {
        float mx = logits[0];
        for (int i = 1; i < nE; i++) mx = fmaxf(mx, logits[i]);
        float sum = 0.f;
        for (int i = 0; i < nE; i++) { float e = __expf(logits[i] - mx); score[i] = e; sum += e; }
        float inv = 1.0f / sum;
        for (int i = 0; i < nE; i++) score[i] *= inv;
    }
    for (int i = 0; i < nE; i++) sel[i] = score[i] + bias[i];

    if (nGroup > 1) {
        int gsz = nE / nGroup;
        float gscore[MRR_MAX_G];
        for (int g = 0; g < nGroup; g++) {
            float t1 = MRR_NEG_INF, t2 = MRR_NEG_INF;
            for (int i = g * gsz; i < (g + 1) * gsz; i++) {
                float v = sel[i];
                if (v > t1) { t2 = t1; t1 = v; }
                else if (v > t2) { t2 = v; }
            }
            gscore[g] = t1 + t2;
        }
        bool keep[MRR_MAX_G];
        for (int g = 0; g < nGroup; g++) keep[g] = false;
        for (int j = 0; j < topkGroup; j++) {
            int bg = 0; float bv = MRR_NEG_INF; bool found = false;
            for (int g = 0; g < nGroup; g++) if (!keep[g] && gscore[g] > bv) { bv = gscore[g]; bg = g; found = true; }
            if (found) keep[bg] = true;
        }
        for (int g = 0; g < nGroup; g++)
            if (!keep[g])
                for (int i = g * gsz; i < (g + 1) * gsz; i++) sel[i] = MRR_NEG_INF;
    }

    float wsum = 0.f;
    for (int j = 0; j < k; j++) {
        int best = 0; float bv = MRR_NEG_INF;
        for (int i = 0; i < nE; i++) if (sel[i] > bv) { bv = sel[i]; best = i; }
        outIdx[j] = (unsigned int)best;
        outWgt[j] = score[best];
        wsum += score[best];
        sel[best] = MRR_NEG_INF;
    }
    if (norm && wsum > 0.f) for (int j = 0; j < k; j++) outWgt[j] /= wsum;
    if (scale != 0.f && scale != 1.f) for (int j = 0; j < k; j++) outWgt[j] *= scale;
}

} // extern "C"
