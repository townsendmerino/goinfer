// prefill_splitkv.cu — the exact batched-prefill attention past the single block's shared-memory bound.
//
// attn_batched (prefill_batched.cu) keeps one row's scores in shared memory, (nWin+128)*4 bytes, so it cannot serve a row
// that attends more keys than singleBlockAttnShmemLimit allows. These three kernels are decode_splitkv.cu's, with the
// query row on the grid's Z axis and the scores in a device buffer: row z of a launch is prompt row m = row0 + z, which
// attends nKeys = startPos + m + 1 keys from the window start attn_batched derives from that nKeys. Per (row, head) the
// instruction sequence is the decode kernel's, which is attn_batched's: the float4 K read with separate FMAs in d order,
// the 128-wide strided partition and ladder for the softmax denominator, and the whole ascending-key fold per output dim.
// Only the addressing of a row's q, score slice, inverse and ctx row is new, so the output is attn_batched's bit for bit
// (TestPrefillSplitKV_rowsEqualAttnBatched).
//
// Its own module, so no shipped PTX changes. Regenerate with:  ./build_ptx.sh prefill_splitkv
#include "kvtype.cuh"
#include "kvpage.cuh"

// The row's key range, as attn_batched computes it, or as attn_img_batched computes it when blocks (nBlocks int pairs [start,end)) are
// given: a row whose own position lies inside a block sees that whole block, every other row stays causal, and the window start comes from the
// plain causal count, never the widened one (attn_img_prefill.cu's header says why). With nBlocks == 0 this is attn_batched's formula exactly.
#define ROW_RANGE(m)                                                                          \
    int nKeysCausal = startPos + (m) + 1;                                                     \
    int nKeys = nKeysCausal;                                                                  \
    for (int b_ = 0; b_ < nBlocks; b_++)                                                      \
        if (nKeysCausal - 1 >= blocks[2 * b_] && nKeysCausal - 1 < blocks[2 * b_ + 1]) {      \
            nKeys = blocks[2 * b_ + 1];                                                       \
            break;                                                                            \
        }                                                                                     \
    int winStart = (window > 0 && nKeysCausal > window) ? nKeysCausal - window : 0;           \
    int nWin = nKeys - winStart;

// splitkv_scores_rows: grid nH x ceil(maxNWin/128) x R, block 128, shared hd floats. One thread per key of one row.
// scStore is [R][nH][stride]; a row uses the first nWin entries of its slices.
extern "C" __global__ void splitkv_scores_rows(
    const float* __restrict__ q, const KV_T* __restrict__ kc, const int* __restrict__ kvt,
    int nH, int nKV, int hd, int startPos, int window, int row0, float scale,
    float* __restrict__ scStore, int stride, const int* __restrict__ blocks, int nBlocks KV_SCALE_PARAMS) {
    int h = blockIdx.x; if (h >= nH) return;   // block-uniform: safe before the barrier below
    int z = blockIdx.z, m = row0 + z;
    ROW_RANGE(m)
    // q is block-invariant: staged once in shared, as splitkv_scores does. Same values, same d order.
    extern __shared__ __align__(16) float qs[];
    const float* qh = q + (long)m * nH * hd + (long)h * hd;
    for (int t = threadIdx.x; t < hd; t += blockDim.x) qs[t] = qh[t];
    __syncthreads();   // before the divergent return below: every thread of the block reaches it

    int i = blockIdx.y * blockDim.x + threadIdx.x;   // window index
    int s = winStart + i;
    if (i >= nWin) return;
    int kvDim = nKV * hd, group = nH / nKV, kvh = h / group;
    const KV_T* ks = kc + KV_ROW(kvt, s) * kvDim + (long)kvh * hd;
    float dot = 0.f;
    int d4 = hd >> 2;
    const float4* q4 = (const float4*)qs;
    for (int j = 0; j < d4; j++) {
        float4 qq = q4[j], kk = KV_LD4VS(ks, j, kscl[KV_ROW(kvt, s) * nKV + kvh]);
        dot = __fmaf_rn(qq.x, kk.x, dot);
        dot = __fmaf_rn(qq.y, kk.y, dot);
        dot = __fmaf_rn(qq.z, kk.z, dot);
        dot = __fmaf_rn(qq.w, kk.w, dot);
    }
    for (int d = d4 << 2; d < hd; d++) dot = __fmaf_rn(qs[d], KV_LDS(ks + d, kscl[KV_ROW(kvt, s) * nKV + kvh]), dot);
    scStore[((long)z * nH + h) * stride + i] = dot * scale;
}

// splitkv_softmax_rows: grid nH x R, block 128 (it MUST be 128: the strided partition and the ladder below are
// attn_batched's only at that width), shared 128 floats. In place: a row's scores become exp(score - max), and
// invStore[z*nH + h] its 1/denominator. sinks is gpt-oss's per-head sink logit (it joins the max and the denominator), or NULL.
extern "C" __global__ void splitkv_softmax_rows(
    float* __restrict__ scStore, int nH, int startPos, int window, int row0, int stride,
    float* __restrict__ invStore, const float* __restrict__ sinks, const int* __restrict__ blocks, int nBlocks) {
    int h = blockIdx.x; if (h >= nH) return;
    int z = blockIdx.y, m = row0 + z;
    ROW_RANGE(m)
    extern __shared__ float red[];
    int t = threadIdx.x, nt = blockDim.x;
    float* sc = scStore + ((long)z * nH + h) * stride;
    float lm = -1e30f;
    for (int i = t; i < nWin; i += nt) lm = fmaxf(lm, sc[i]);
    // A max is exact in any order, so its tree is free; the identity is -1e30f because scores are freely negative.
    for (int o = 16; o > 0; o >>= 1) lm = fmaxf(lm, __shfl_down_sync(0xffffffff, lm, o));
    {
        int lane = t & 31, warp = t >> 5, nWarps = (nt + 31) >> 5;
        if (lane == 0) red[warp] = lm;
        __syncthreads();
        if (warp == 0) {
            float mv = (lane < nWarps) ? red[lane] : -1e30f;
            for (int o = 16; o > 0; o >>= 1) mv = fmaxf(mv, __shfl_down_sync(0xffffffff, mv, o));
            if (lane == 0) red[0] = mv;
        }
        __syncthreads();
    }
    float mx = red[0]; __syncthreads();
    float sink = 0.f; bool hasSink = (sinks != nullptr);
    if (hasSink) { sink = sinks[h]; mx = fmaxf(mx, sink); }
    float ls = 0.f;
    for (int i = t; i < nWin; i += nt) { float e = __expf(sc[i] - mx); sc[i] = e; ls += e; }
    red[t] = ls; __syncthreads();
    // The denominator is a float sum: this ladder is attn_batched's and must not be restructured.
    for (int o = nt >> 1; o > 0; o >>= 1) { if (t < o) red[t] += red[t + o]; __syncthreads(); }
    if (t == 0) { float denom = red[0]; if (hasSink) denom += __expf(sink - mx); invStore[(long)z * nH + h] = 1.f / denom; }
}

// splitkv_vsum_rows: grid nH x ceil(hd/32) x R, block 32. Each thread owns one output dim of one row and folds
// sum_s sc[s]*v[s][d] in ascending s, the whole per-dim reduction, then scales by the row's inverse.
extern "C" __global__ void splitkv_vsum_rows(
    const float* __restrict__ scStore, const KV_T* __restrict__ vc, const int* __restrict__ kvt,
    const float* __restrict__ invStore, int nH, int nKV, int hd, int startPos, int window, int row0,
    int stride, float* __restrict__ ctx, const int* __restrict__ blocks, int nBlocks KV_SCALE_PARAMS) {
    int h = blockIdx.x; if (h >= nH) return;
    int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= hd) return;
    int z = blockIdx.z, m = row0 + z;
    ROW_RANGE(m)
    int kvDim = nKV * hd, group = nH / nKV, kvh = h / group;
    const float* sc = scStore + ((long)z * nH + h) * stride;
    float acc = 0.f;
#ifdef KV_F16
    // f16 cache: sixteen loads in flight before the sixteen FMAs, which stay in ascending-s order, as attn_batched does it.
    for (int s = winStart; s < nKeys;) {
        const int e = KV_RUN_END(s, nKeys);
        const KV_T* vp = vc + KV_ROW(kvt, s) * kvDim + (long)kvh * hd + d;
        for (; s + 16 <= e; s += 16, vp += 16 * (long)kvDim) {
            float v[16];
#pragma unroll
            for (int j = 0; j < 16; j++) v[j] = KV_LD(vp + (long)j * kvDim);
#pragma unroll
            for (int j = 0; j < 16; j++) acc = __fmaf_rn(sc[s + j - winStart], v[j], acc);
        }
        for (; s < e; s++, vp += kvDim) acc = __fmaf_rn(sc[s - winStart], KV_LD(vp), acc);
    }
#else
    for (int s = winStart; s < nKeys;) {
        const int e = KV_RUN_END(s, nKeys);
        const KV_T* vp = vc + KV_ROW(kvt, s) * kvDim + (long)kvh * hd + d;
        for (; s < e; s++, vp += kvDim) acc = __fmaf_rn(sc[s - winStart], KV_LDS(vp, vscl[KV_ROW(kvt, s) * nKV + kvh]), acc);
    }
#endif
    ctx[(long)m * nH * hd + (long)h * hd + d] = acc * invStore[(long)z * nH + h];
}

// The folded kernels below are splitkv_scores_rows and splitkv_vsum_rows for a causal layer with no sliding window and no
// image blocks, with the query heads that share a KV head served from one read of that head's keys or values. A
// (row, head, key) score and a (row, head, dim) output keep their own accumulator and the same operand order, so each
// value is the unfolded kernels' bit for bit (TestPrefillSplitKV_rowsEqualAttnBatched); only how many accumulators one
// load feeds changes. With no window a row's key index is its position. The group width G, the rows a block serves (RT)
// and the output dims a thread owns (DT) are compile-time so every accumulator is a register; the entry kernels pick the
// instance from their arguments and return without writing when there is none (the caller asks only for those below).

// One thread per key of one KV head for RT rows: RT*G scores from one read of the key. Shared: RT*G*hd floats of q.
template <int G, int RT>
__device__ __forceinline__ void sk_scores_tile(
    const float* __restrict__ q, const KV_T* __restrict__ kc, const int* __restrict__ kvt,
    int nH, int nKV, int hd, int startPos, int row0, int nRows, float scale,
    float* __restrict__ scStore, int stride KV_SCALE_PARAMS) {
    int kvh = blockIdx.x; if (kvh >= nKV) return;
    int zb = blockIdx.z * RT;
    int zEnd = zb + RT < nRows ? zb + RT : nRows;
    int nKeysMax = startPos + row0 + zEnd; // the block's last row attends this many keys
    int s0 = blockIdx.y * blockDim.x;
    if (s0 >= nKeysMax) return;            // block-uniform
    extern __shared__ __align__(16) float qt[]; // [RT][G][hd]
    int rowQ = G * hd;
    for (int j = threadIdx.x; j < RT * rowQ; j += blockDim.x) {
        int r = j / rowQ, z = zb + r;
        qt[j] = z < zEnd ? q[(long)(row0 + z) * nH * hd + (long)kvh * rowQ + (j - r * rowQ)] : 0.f;
    }
    __syncthreads();
    int s = s0 + threadIdx.x;
    if (s >= nKeysMax) return;
    int kvDim = nKV * hd;
    const KV_T* ks = kc + KV_ROW(kvt, s) * kvDim + (long)kvh * hd;
    float dot[RT * G];
#pragma unroll
    for (int a = 0; a < RT * G; a++) dot[a] = 0.f;
    int d4 = hd >> 2;
    for (int j = 0; j < d4; j++) {
        float4 kk = KV_LD4VS(ks, j, kscl[KV_ROW(kvt, s) * nKV + kvh]);
#pragma unroll
        for (int a = 0; a < RT * G; a++) {
            float4 qq = ((const float4*)(qt + a * hd))[j];
            float x = dot[a];
            x = __fmaf_rn(qq.x, kk.x, x);
            x = __fmaf_rn(qq.y, kk.y, x);
            x = __fmaf_rn(qq.z, kk.z, x);
            x = __fmaf_rn(qq.w, kk.w, x);
            dot[a] = x;
        }
    }
#pragma unroll
    for (int a = 0; a < RT * G; a++) {
        int z = zb + a / G;
        if (z < zEnd && s < startPos + row0 + z + 1)
            scStore[((long)z * nH + kvh * G + a % G) * stride + s] = __fmul_rn(dot[a], scale);
    }
}

// splitkv_scores_fold: grid nKV x ceil(maxKeys/blockDim) x ceil(nRows/rt), shared rt*(nH/nKV)*hd floats. hd is a multiple of 4.
extern "C" __global__ void splitkv_scores_fold(
    const float* __restrict__ q, const KV_T* __restrict__ kc, const int* __restrict__ kvt,
    int nH, int nKV, int hd, int startPos, int row0, int nRows, int rt, float scale,
    float* __restrict__ scStore, int stride KV_SCALE_PARAMS) {
#define SK_SC(G, RT) sk_scores_tile<G, RT>(q, kc, kvt, nH, nKV, hd, startPos, row0, nRows, scale, scStore, stride KV_SCALE_ARGS)
    switch ((nH / nKV) * 16 + rt) {
    case 2 * 16 + 4: SK_SC(2, 4); break;
    case 2 * 16 + 8: SK_SC(2, 8); break;
    case 4 * 16 + 2: SK_SC(4, 2); break;
    case 4 * 16 + 4: SK_SC(4, 4); break;
    case 8 * 16 + 1: SK_SC(8, 1); break;
    case 8 * 16 + 2: SK_SC(8, 2); break;
    case 8 * 16 + 4: SK_SC(8, 4); break;
    }
#undef SK_SC
}

// One thread per DT output dims of one KV head for RT rows: RT*G*DT accumulators, each folding sum_s sc[s]*v[s][d] in
// ascending s, from one read of v[s][d..d+DT) and one of each row and head's score. stride is a multiple of 4.
template <int G, int DT, int RT>
__device__ __forceinline__ void sk_vsum_tile(
    const float* __restrict__ scStore, const KV_T* __restrict__ vc, const int* __restrict__ kvt,
    const float* __restrict__ invStore, int nH, int nKV, int hd, int startPos, int row0, int nRows,
    int stride, float* __restrict__ ctx KV_SCALE_PARAMS) {
    int kvh = blockIdx.x; if (kvh >= nKV) return;
    int d0 = (blockIdx.y * blockDim.x + threadIdx.x) * DT;
    if (d0 >= hd) return;
    int zb = blockIdx.z * RT;
    int zEnd = zb + RT < nRows ? zb + RT : nRows;
    int kvDim = nKV * hd, h0 = kvh * G;
    int nKeysMin = startPos + row0 + zb + 1; // every row of the tile attends these
    const float* sc[RT * G];                 // a row past the group's end reads the tile's first row and is not written
#pragma unroll
    for (int a = 0; a < RT * G; a++) {
        int z = zb + a / G; if (z >= zEnd) z = zb;
        sc[a] = scStore + ((long)z * nH + h0 + a % G) * stride;
    }
    float acc[RT * G * DT];
#pragma unroll
    for (int a = 0; a < RT * G * DT; a++) acc[a] = 0.f;
    for (int s = 0; s < nKeysMin;) {
        const int e = KV_RUN_END(s, nKeysMin);
        const KV_T* vp = vc + KV_ROW(kvt, s) * kvDim + (long)kvh * hd + d0;
        for (; s + 4 <= e; s += 4, vp += 4 * (long)kvDim) {
            float v[4][4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const KV_T* vk = vp + (long)k * kvDim;
                if (DT == 4) {
                    float4 t = KV_LD4VS(vk, 0, vscl[KV_ROW(kvt, s + k) * nKV + kvh]);
                    v[k][0] = t.x; v[k][1] = t.y; v[k][2] = t.z; v[k][3] = t.w;
                } else if (DT == 2) {
                    float2 t = KV_LD2VS(vk, 0, vscl[KV_ROW(kvt, s + k) * nKV + kvh]);
                    v[k][0] = t.x; v[k][1] = t.y;
                } else {
                    v[k][0] = KV_LDS(vk, vscl[KV_ROW(kvt, s + k) * nKV + kvh]);
                }
            }
#pragma unroll
            for (int a = 0; a < RT * G; a++) {
                float4 w = *(const float4*)(sc[a] + s);
#pragma unroll
                for (int dd = 0; dd < DT; dd++) {
                    float x = acc[a * DT + dd];
                    x = __fmaf_rn(w.x, v[0][dd], x);
                    x = __fmaf_rn(w.y, v[1][dd], x);
                    x = __fmaf_rn(w.z, v[2][dd], x);
                    x = __fmaf_rn(w.w, v[3][dd], x);
                    acc[a * DT + dd] = x;
                }
            }
        }
        for (; s < e; s++, vp += kvDim) {
#pragma unroll
            for (int dd = 0; dd < DT; dd++) {
                float v = KV_LDS(vp + dd, vscl[KV_ROW(kvt, s) * nKV + kvh]);
#pragma unroll
                for (int a = 0; a < RT * G; a++) acc[a * DT + dd] = __fmaf_rn(sc[a][s], v, acc[a * DT + dd]);
            }
        }
    }
    // Row r of the tile attends r more keys than its first row.
    for (int s = nKeysMin; s < nKeysMin + RT - 1; s++) {
        const KV_T* vp = vc + KV_ROW(kvt, s) * kvDim + (long)kvh * hd + d0;
#pragma unroll
        for (int a = 0; a < RT * G; a++) {
            int r = a / G;
            if (zb + r < zEnd && s < nKeysMin + r) {
#pragma unroll
                for (int dd = 0; dd < DT; dd++)
                    acc[a * DT + dd] = __fmaf_rn(sc[a][s], KV_LDS(vp + dd, vscl[KV_ROW(kvt, s) * nKV + kvh]), acc[a * DT + dd]);
            }
        }
    }
#pragma unroll
    for (int a = 0; a < RT * G; a++) {
        int z = zb + a / G;
        if (z < zEnd) {
            float inv = invStore[(long)z * nH + h0 + a % G];
#pragma unroll
            for (int dd = 0; dd < DT; dd++)
                ctx[(long)(row0 + z) * nH * hd + (long)(h0 + a % G) * hd + d0 + dd] = __fmul_rn(acc[a * DT + dd], inv);
        }
    }
}

// splitkv_vsum_fold: grid nKV x ceil(hd/(dt*blockDim)) x ceil(nRows/rt). hd is a multiple of dt.
extern "C" __global__ void splitkv_vsum_fold(
    const float* __restrict__ scStore, const KV_T* __restrict__ vc, const int* __restrict__ kvt,
    const float* __restrict__ invStore, int nH, int nKV, int hd, int startPos, int row0, int nRows, int dt, int rt,
    int stride, float* __restrict__ ctx KV_SCALE_PARAMS) {
#define SK_VS(G, DT, RT) sk_vsum_tile<G, DT, RT>(scStore, vc, kvt, invStore, nH, nKV, hd, startPos, row0, nRows, stride, ctx KV_SCALE_ARGS)
    switch ((nH / nKV) * 256 + dt * 16 + rt) {
    case 2 * 256 + 4 * 16 + 2: SK_VS(2, 4, 2); break;
    case 2 * 256 + 4 * 16 + 4: SK_VS(2, 4, 4); break;
    case 4 * 256 + 4 * 16 + 1: SK_VS(4, 4, 1); break;
    case 4 * 256 + 4 * 16 + 2: SK_VS(4, 4, 2); break;
    case 8 * 256 + 2 * 16 + 1: SK_VS(8, 2, 1); break;
    case 8 * 256 + 4 * 16 + 1: SK_VS(8, 4, 1); break;
    case 8 * 256 + 4 * 16 + 2: SK_VS(8, 4, 2); break;
    case 8 * 256 + 1 * 16 + 1: SK_VS(8, 1, 1); break;
    }
#undef SK_VS
}
