// attn_fused_bm.cu -- R5 phase 1 (docs/measurements/attn-fused-tile-PREREGISTERED.md): attn_fused.cu with the
// query-tile height BM and the key-tile width BN as TEMPLATE parameters, so a 32-row tile (and a 32-key tile) can be
// measured against the shipped 64x64. The arithmetic is attn_fused.cu's line for line; only the tile shape is
// parametrised. attn_fused.cu / attn_fused.ptx are untouched (audited PTX is not regenerated).
// 32x64 is bit-identical to 64x64 (window=0); 32x32 is not (BN changes the key-tile reduction order).
//
// ---- the original attn_fused.cu header follows ----
#include <cuda_fp16.h>
#include "kvtype.cuh"
#include "kvpage.cuh"
#include "attnscore.cuh"

// attn_fused: FlashAttention-style fused prefill attention for sm_75 (docs/task-prefill-gap.md
// §4 L2). One block per (head, 64-query tile); K/V streamed in BN-key tiles through shared memory,
// converted f32->f16 on load; QK^T and PV both on tensor cores via mma.sync.aligned.m16n8k8; the
// softmax runs ONLINE in f32 (running max + denominator, O rescaled by exp(m_old - m_new) as the
// max moves), so no BM x nKeys score row is ever materialised.
//
// WHAT IT REPLACES AND WHY. attn_batched (prefill_batched.cu:163) is gridded (head, query row):
// each block streams the ENTIRE K prefix for ONE query, writes the full score row to shared memory,
// and then runs a serial nKeys-long FMA chain for the AV product. K and V are therefore re-read M
// times per layer and the AV tail grows with K -- the O(M*K) traffic with an O(K) serial tail that
// the 2026-09-01 re-anchor measured as marginal cost RISING 0.377 -> 0.932 ms/token where Ollama's
// is flat. This kernel reads each K/V tile ONCE per 64 queries and keeps the running softmax state
// in registers.
//
// NOT BIT-IDENTICAL, deliberately and by exactly one mechanism: the online rescale re-associates
// the softmax denominator and the AV fold. That is the --cpu-fast-attention category (P19), and it
// is why this kernel ships behind GOINFER_CUDA_FAST_PREFILL and why attn_batched REMAINS the exact
// path -- selectable, used by spec-decode verify and every parity gate, and used unconditionally
// below the M floor. Nothing here changes decode.
//
// WHY RAW mma.sync AND NOT wmma. The online softmax must rescale the O accumulator by
// exp(m_old - m_new) PER QUERY ROW between key tiles. wmma's accumulator fragment does not portably
// expose which row an element belongs to, so a wmma version would have to either round-trip O
// through shared memory every tile -- handing back the traffic this kernel exists to remove -- or
// depend on an undocumented Turing fragment layout. mma.sync's C mapping IS documented, and it pays
// a second dividend: the S accumulator's register layout (row = lane/4 and lane/4+8, col =
// (lane%4)*2 and +1) is IDENTICAL to the A-fragment layout the following PV mma wants, so P feeds
// the second matmul straight out of the softmax registers with no shared round trip.
//
// THE sm_75 SHAPE. m16n8k8 f16xf16->f32 is Turing's; m16n8k16 needs sm_80 (llama.cpp's mma.cuh
// makes the same split). Fragment layouts, from the PTX ISA, used throughout:
//   A 16x8 row-major : a0,a1 = row lane/4,   col (lane%4)*2, +1 ; a2,a3 = row lane/4+8, same cols
//   B  8x8 col-major : b0,b1 = col lane/4,   row (lane%4)*2, +1
//   C 16x8 f32       : c0,c1 = row lane/4,   col (lane%4)*2, +1 ; c2,c3 = row lane/4+8, same cols
//
// SHARED MEMORY, sized against the value MEASURED on this card rather than a datasheet: cuda/
// resident.go:131 records MAX_SHARED_MEMORY_PER_BLOCK = 49152 (48 KB) and the OPTIN limit = 65536
// (64 KB) for the RTX 2070 SUPER. This kernel needs Ksh[BN][hd] + Vtsh[hd][BN] in f16, padded --
// ~35 KB at hd=128, BN=64 -- so it fits the DEFAULT limit and needs no cuFuncSetAttribute. That is
// also a capability win independent of speed: the existing launch sizes shared memory as
// (maxNWin+128)*4 and so declines any layer attending more than 12,160 keys (checkPrefillShmem),
// while this kernel's footprint is CONSTANT in K.
//
// V IS STORED TRANSPOSED (Vtsh[hd][BN]) so the PV B-fragment is a contiguous half-pair per thread
// instead of a stride-hd gather; K is stored [BN][hd] so the QK^T B-fragment is likewise contiguous.
//
// KPAD IS 8 FOR A REASON, AND SMALLER IS NOT BETTER. With kStride = hd+8 = 136 halves = 68 words,
// lane L's QK^T B-fragment lands on bank (L/4)*68 + (L%4) == L (mod 32), so all 32 lanes hit 32
// distinct banks -- conflict-free. The V^T read works out identically (vStride = 72 halves = 36
// words, also == L). Dropping KPAD to 2 would save ~2 KB of shared memory AND remove the staging
// write's conflicts, but it puts kStride at 65 words and gives the far hotter mma-loop READS a
// 2-way conflict. The 4-way conflict that remains is on the one-time V^T staging WRITE, which is
// the right side of that trade: it happens once per tile, the reads happen once per mma.
//
// SEAMS -- every one attn_batched handles, handled here, each with its own test:
//   causal          : query row m attends keys [.., startPos+m], i.e. nKeys_m = startPos+m+1
//   sliding window  : per row, winStart_m = max(0, nKeys_m - window) when window > 0
//   GQA             : kvh = h / (nH/nKV)
//   gpt-oss sinks   : a per-head logit with NO key and NO value. Handled exactly by seeding the
//                     online state with m_run = sinks[h], l_run = 1, O = 0 -- an imaginary key whose
//                     logit is the sink and whose value vector is zero. It then joins the max and
//                     the denominator through the ordinary rescale and contributes nothing to the
//                     numerator, which is the definition attn_batched implements in two steps.
//   attnScale       : applied to the QK^T accumulator before the max, as attn_batched does
//
// hd MUST be 64 or 128. The host declines to attn_batched for anything else rather than
// special-casing it.
//
// AND hd IS A TEMPLATE PARAMETER, NOT AN ARGUMENT, for a reason the tree already has a test for.
// The O accumulator is a per-thread array indexed by an hd-derived loop bound; with hd passed as an
// int that bound is a RUNTIME value, the indexing is dynamic, and ptxas is forced to place the
// whole array in LOCAL memory -- turning the one structure this design keeps in registers into
// backing-store traffic, and adding a per-thread reservation of exactly the kind
// TestKernelLocalMemoryCensus was written to find. Templating makes the bound constexpr and the
// array register-resident; the two instantiations are exposed as separate entry points and the
// host picks one by hd.
//
// Regenerate with:  ./build_ptx.sh attn_fused

#define KPAD 8          // half-elements of padding per row, to break shared-memory bank conflicts

__device__ __forceinline__ void mma_m16n8k8_f32(float &d0, float &d1, float &d2, float &d3,
                                                unsigned int a0, unsigned int a1, unsigned int b0,
                                                float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

#ifdef KV_I8
// One 8-byte K/V load of 8 int8 elements: the f16 build's element count, so the batching in stage_tile_vec is the f16 build's. Each element
// is dequantized with its row's scale and rounded to f16 (KV_LDHS's value).
union kv_vec16 {
    uint2 u;
    signed char c[8];
};
#define KV_VEC_T uint2
constexpr int KV_VW = 8;

__device__ __forceinline__ __half kv_vec_half_s(const kv_vec16& v, int j, float sc) { return __float2half_rn((float)v.c[j] * sc); }
#define KV_VEC_HALF(v, j, sc) kv_vec_half_s(v, j, sc)
#else
// One 16-byte K/V load: 4 f32 or 8 f16 elements.
union kv_vec16 {
    uint4 u;
    float f[4];
    __half h[8];
};
#define KV_VEC_T uint4
constexpr int KV_VW = 16 / (int)sizeof(KV_T);

__device__ __forceinline__ __half kv_vec_half(const kv_vec16& v, int j) {
#ifdef KV_F16
    return v.h[j];
#else
    return __float2half_rn(v.f[j]);
#endif
}
#define KV_VEC_HALF(v, j, sc) kv_vec_half(v, j)
#endif

// stage_tile_vec stages one FULL key tile (BN keys) of K as Ksh[BN][kStride] and V as Vtsh[HD][vStride], the same halves
// the scalar staging writes, with vector loads (16 bytes; 8 bytes of int8 in the i8 build) issued a batch at a time before any of them is converted or stored. K
// lanes run along a key row (coalesced). V lanes run along key pairs: each lane loads two rows and stores half2(key,
// key+1) per column, so a warp's V^T stores land on distinct banks. rowOf(kk) is key kk's row in the cache.
template <int HD, int BM, int BN, int kStride, int vStride, typename RowOf>
__device__ __forceinline__ void stage_tile_vec(const KV_T* __restrict__ kc, const KV_T* __restrict__ vc, long colOff,
                                               __half* Ksh, __half* Vtsh, RowOf rowOf, int kvDim KV_SCALE_PARAMS) {
    constexpr int NT = (BM / 16) * 32;
    constexpr int DV = HD / KV_VW;          // vector loads a key row
    constexpr int NK = BN * DV;             // K loads a tile
    constexpr int NV = (BN / 2) * DV;       // V units (two loads each) a tile
    // Loads in flight a batch. At hd 256, Q and O already hold 192 registers a thread, so the batch is halved to keep the
    // kernel out of local memory (TestKernelLocalMemoryCensus).
    constexpr int KCAP = HD >= 256 ? 4 : 8, VCAP = HD >= 256 ? 2 : 4;
    constexpr int BK = (NK / NT) < KCAP ? (NK / NT) : KCAP;
    constexpr int BV = (NV / NT) < VCAP ? (NV / NT) : VCAP;
    static_assert(NK % (NT * BK) == 0 && NV % (NT * BV) == 0, "a full tile divides into whole batches");
    const int tid = threadIdx.x;
#pragma unroll 1
    for (int base = 0; base < NK; base += NT * BK) {
        kv_vec16 r[BK];
#pragma unroll
        for (int i = 0; i < BK; i++) {
            const int v = base + i * NT + tid, kk = v / DV, dv = v - kk * DV;
            const KV_T* src = kc + rowOf(kk) * kvDim + colOff + dv * KV_VW;
            r[i].u = *reinterpret_cast<const KV_VEC_T*>(src);
        }
#pragma unroll
        for (int i = 0; i < BK; i++) {
            const int v = base + i * NT + tid, kk = v / DV, dv = v - kk * DV;
            __half* dst = &Ksh[kk * kStride + dv * KV_VW];
#ifdef KV_F16
            *reinterpret_cast<uint4*>(dst) = r[i].u;
#elif defined(KV_I8)
            const float sk = kscl[rowOf(kk) * (kvDim / HD) + colOff / HD];
            __half2 a = __floats2half2_rn((float)r[i].c[0] * sk, (float)r[i].c[1] * sk);
            __half2 b = __floats2half2_rn((float)r[i].c[2] * sk, (float)r[i].c[3] * sk);
            __half2 c = __floats2half2_rn((float)r[i].c[4] * sk, (float)r[i].c[5] * sk);
            __half2 e = __floats2half2_rn((float)r[i].c[6] * sk, (float)r[i].c[7] * sk);
            uint4 w;
            w.x = *reinterpret_cast<unsigned int*>(&a);
            w.y = *reinterpret_cast<unsigned int*>(&b);
            w.z = *reinterpret_cast<unsigned int*>(&c);
            w.w = *reinterpret_cast<unsigned int*>(&e);
            *reinterpret_cast<uint4*>(dst) = w;
#else
            __half2 a = __floats2half2_rn(r[i].f[0], r[i].f[1]);
            __half2 b = __floats2half2_rn(r[i].f[2], r[i].f[3]);
            uint2 w;
            w.x = *reinterpret_cast<unsigned int*>(&a);
            w.y = *reinterpret_cast<unsigned int*>(&b);
            *reinterpret_cast<uint2*>(dst) = w;
#endif
        }
    }
#pragma unroll 1
    for (int base = 0; base < NV; base += NT * BV) {
        kv_vec16 r0[BV], r1[BV];
#pragma unroll
        for (int i = 0; i < BV; i++) {
            const int u = base + i * NT + tid, kp = u % (BN / 2), dv = u / (BN / 2);
            const KV_T* src0 = vc + rowOf(2 * kp) * kvDim + colOff + dv * KV_VW;
            const KV_T* src1 = vc + rowOf(2 * kp + 1) * kvDim + colOff + dv * KV_VW;
            r0[i].u = *reinterpret_cast<const KV_VEC_T*>(src0);
            r1[i].u = *reinterpret_cast<const KV_VEC_T*>(src1);
        }
#pragma unroll
        for (int i = 0; i < BV; i++) {
            const int u = base + i * NT + tid, kp = u % (BN / 2), dv = u / (BN / 2);
#ifdef KV_I8
            const float sv0 = vscl[rowOf(2 * kp) * (kvDim / HD) + colOff / HD], sv1 = vscl[rowOf(2 * kp + 1) * (kvDim / HD) + colOff / HD];
#endif
#pragma unroll
            for (int j = 0; j < KV_VW; j++) {
                __half2 p = __halves2half2(KV_VEC_HALF(r0[i], j, sv0), KV_VEC_HALF(r1[i], j, sv1));
                *reinterpret_cast<__half2*>(&Vtsh[(dv * KV_VW + j) * vStride + 2 * kp]) = p;
            }
        }
    }
}

template <int HD, int BM, int BN>
__device__ __forceinline__ void attn_fused_impl(const float* __restrict__ q,
                                                const KV_T* __restrict__ kc,
                                                const KV_T* __restrict__ vc,
                                                const int* __restrict__ kvt, int nH, int nKV,
                                                int startPos, float scale, int window, int M,
                                                float* __restrict__ ctx,
                                                const float* __restrict__ sinks KV_SCALE_PARAMS) {
    static_assert(BN <= 64, "the staging below assumes a key tile lies in at most two 64-row blocks");
    constexpr int OT = HD / 8;   // 8-wide n-slices of the output, constexpr so acc[] stays in regs
    constexpr int NG = BN / 8;   // 8-wide key groups per tile

    const int h = blockIdx.x;
    if (h >= nH) return;
    const int qTile = blockIdx.y * BM;
    if (qTile >= M) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int qRow0 = lane >> 2;          // this lane's first query row within the warp's 16
    const int qRow1 = qRow0 + 8;          // and its second
    const int colBase = (lane & 3) * 2;   // this lane's column pair within each 8-wide group

    const int kvDim = nKV * HD, group = nH / nKV, kvh = h / group;
    const int qDim = nH * HD;

    extern __shared__ __half sh[];
    __half* Ksh  = sh;                                 // [BN][HD + KPAD]
    __half* Vtsh = sh + (size_t)BN * (HD + KPAD);      // [HD][BN + KPAD]
    constexpr int kStride = HD + KPAD;
    constexpr int vStride = BN + KPAD;

    const int mBase = qTile + warp * 16;
    const int m0abs = mBase + qRow0, m1abs = mBase + qRow1;
    const bool has0 = m0abs < M, has1 = m1abs < M;

    // ---- Q into registers as A fragments: qFrag[c] is the 16x8 chunk at hd = 8c. ----
    unsigned int qFrag[OT][2];
#pragma unroll
    for (int c = 0; c < OT; c++) {
        const int k0 = c * 8;
        float v00 = 0.f, v01 = 0.f, v10 = 0.f, v11 = 0.f;
        if (has0) {
            const float* qh = q + (long)m0abs * qDim + h * HD;
            v00 = qh[k0 + colBase]; v01 = qh[k0 + colBase + 1];
        }
        if (has1) {
            const float* qh = q + (long)m1abs * qDim + h * HD;
            v10 = qh[k0 + colBase]; v11 = qh[k0 + colBase + 1];
        }
        __half2 p0 = __floats2half2_rn(v00, v01);
        __half2 p1 = __floats2half2_rn(v10, v11);
        qFrag[c][0] = *reinterpret_cast<unsigned int*>(&p0);
        qFrag[c][1] = *reinterpret_cast<unsigned int*>(&p1);
    }

    // ---- online softmax state ----
    // Seeding with the sink is what makes it "max and denominator only": an imaginary key whose
    // logit is sinkV and whose value vector is zero. It then rides the ordinary rescale.
    const bool hasSink = (sinks != nullptr);
    const float sinkV = hasSink ? sinks[h] : 0.f;
    float mRun0 = hasSink ? sinkV : -1e30f, mRun1 = mRun0;
    float lRun0 = hasSink ? 1.f : 0.f,      lRun1 = lRun0;
    float acc[OT][4];
#pragma unroll
    for (int t = 0; t < OT; t++) { acc[t][0] = 0.f; acc[t][1] = 0.f; acc[t][2] = 0.f; acc[t][3] = 0.f; }

    // Per-row causal extent and window start. Rows within a tile differ, so the staging loop uses
    // the block's union and the MASK does the per-row work -- the same seams attn_batched applies
    // per block, applied here per element.
    const int nKeys0 = startPos + (has0 ? m0abs : 0) + 1;
    const int nKeys1 = startPos + (has1 ? m1abs : 0) + 1;
    const int winStart0 = (window > 0 && nKeys0 > window) ? nKeys0 - window : 0;
    const int winStart1 = (window > 0 && nKeys1 > window) ? nKeys1 - window : 0;
    const int tileLastRow = (qTile + BM - 1 < M) ? qTile + BM - 1 : M - 1;
    const int blockMaxKeys = startPos + tileLastRow + 1;
    int blockMinWinStart = 0;
    if (window > 0) {
        const int firstRowKeys = startPos + qTile + 1;
        blockMinWinStart = (firstRowKeys > window) ? firstRowKeys - window : 0;
    }

    // A full tile stages with vector loads when both caches are 16-byte aligned (a key row's offset is a multiple of HD
    // elements, so the base pointers decide it); a partial tile, or a misaligned cache, takes the scalar loops.
    const bool vecOK = ((reinterpret_cast<unsigned long long>(kc) | reinterpret_cast<unsigned long long>(vc)) & 15) == 0;
    for (int s0 = blockMinWinStart; s0 < blockMaxKeys; s0 += BN) {
        const int nk = (blockMaxKeys - s0 < BN) ? blockMaxKeys - s0 : BN;
        __syncthreads();
        // ---- stage K [nk][HD] and V^T [HD][nk], f32 -> f16 ----
        // A tile of BN <= 64 keys lies in at most two blocks: keys [s0, s0 + split) in s0's, the rest in the next one's. Their first rows
        // are looked up once per tile; the second only when the tile reaches it (the table may end at s0's block).
        const int split = 64 - (s0 & 63);
        const long row0 = KV_ROW(kvt, s0), row1 = (split < nk) ? (long)kvt[(s0 >> 6) + 1] * 64 - split : 0;
        if (nk == BN && vecOK) {
            stage_tile_vec<HD, BM, BN, kStride, vStride>(
                kc, vc, (long)kvh * HD, Ksh, Vtsh, [&](int kk) { return (kk < split ? row0 : row1) + kk; }, kvDim KV_SCALE_ARGS);
        } else {
            for (int idx = threadIdx.x; idx < nk * HD; idx += blockDim.x) {
                const int kk = idx / HD, dd = idx - kk * HD;
                const KV_T* src = kc + ((kk < split ? row0 : row1) + kk) * kvDim + kvh * HD;
                Ksh[kk * kStride + dd] = KV_LDHS(src + dd, kscl[((kk < split ? row0 : row1) + kk) * nKV + kvh]);
            }
            for (int idx = threadIdx.x; idx < nk * HD; idx += blockDim.x) {
                const int kk = idx / HD, dd = idx - kk * HD;
                const KV_T* src = vc + ((kk < split ? row0 : row1) + kk) * kvDim + kvh * HD;
                Vtsh[dd * vStride + kk] = KV_LDHS(src + dd, vscl[((kk < split ? row0 : row1) + kk) * nKV + kvh]);
            }
        }
        __syncthreads();

        // ---- S = Q . K^T for this tile, in registers ----
        float s[NG][4];
#pragma unroll
        for (int g = 0; g < NG; g++) { s[g][0] = 0.f; s[g][1] = 0.f; s[g][2] = 0.f; s[g][3] = 0.f; }
#pragma unroll
        for (int g = 0; g < NG; g++) {
            const int kIdx = g * 8 + (lane >> 2);
#pragma unroll
            for (int c = 0; c < OT; c++) {
                // B (8x8 col-major): b0,b1 = key lane/4 of this group, hd (lane%4)*2 and +1.
                unsigned int b0 = 0;
                if (kIdx < nk) b0 = *reinterpret_cast<const unsigned int*>(&Ksh[kIdx * kStride + c * 8 + colBase]);
                mma_m16n8k8_f32(s[g][0], s[g][1], s[g][2], s[g][3], qFrag[c][0], qFrag[c][1], b0,
                                s[g][0], s[g][1], s[g][2], s[g][3]);
            }
        }

        // ---- mask + online softmax ----
        // C: c0,c1 = row qRow0 at key cols colBase, +1 ; c2,c3 = row qRow1 at the same cols.
        //
        // THE SENTINEL IS SAFE FOR EVERY MASKED ELEMENT EXCEPT ONE CASE, AND THAT CASE IS PER-ROW.
        // Masking to -1e30 and letting exp() flush it works whenever the row's running max is a
        // real score: exp(-1e30 - m) underflows to 0. It breaks only when the row has seen NO valid
        // key at all, because then mNew is ALSO -1e30 and exp(-1e30 + 1e30) = exp(0) = 1, so every
        // masked element would add 1.0 to the denominator. With causal masking an early query row
        // in the tile has no valid key in the LAST key tile, so this is reached on essentially every
        // prompt -- it is not a corner case. One bool per row settles it; a per-element validity
        // array would cost ~32 registers to say the same thing.
        float tileMax0 = -1e30f, tileMax1 = -1e30f;
#pragma unroll
        for (int g = 0; g < NG; g++) {
            const int kA = s0 + g * 8 + colBase, kB = kA + 1;
            const int lim = s0 + nk;
            const float a0 = (kA >= winStart0 && kA < nKeys0 && kA < lim) ? attn_score_rn(s[g][0], scale) : -1e30f;
            const float a1 = (kB >= winStart0 && kB < nKeys0 && kB < lim) ? attn_score_rn(s[g][1], scale) : -1e30f;
            const float b0 = (kA >= winStart1 && kA < nKeys1 && kA < lim) ? attn_score_rn(s[g][2], scale) : -1e30f;
            const float b1 = (kB >= winStart1 && kB < nKeys1 && kB < lim) ? attn_score_rn(s[g][3], scale) : -1e30f;
            s[g][0] = a0; s[g][1] = a1; s[g][2] = b0; s[g][3] = b1;
            tileMax0 = fmaxf(tileMax0, fmaxf(a0, a1));
            tileMax1 = fmaxf(tileMax1, fmaxf(b0, b1));
        }
        // A row's 8 columns live across the 4 lanes of a quad; reduce over lanes 1 and 2.
#pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            tileMax0 = fmaxf(tileMax0, __shfl_xor_sync(0xffffffffu, tileMax0, off));
            tileMax1 = fmaxf(tileMax1, __shfl_xor_sync(0xffffffffu, tileMax1, off));
        }
        const float mNew0 = fmaxf(mRun0, tileMax0), mNew1 = fmaxf(mRun1, tileMax1);
        const float alpha0 = __expf(mRun0 - mNew0), alpha1 = __expf(mRun1 - mNew1);

        // "live" = this row has a real max, so exp() of a masked -1e30 underflows to 0 as intended.
        const bool live0 = mNew0 > -1e29f, live1 = mNew1 > -1e29f;
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int g = 0; g < NG; g++) {
            const float p0 = live0 ? __expf(s[g][0] - mNew0) : 0.f;
            const float p1 = live0 ? __expf(s[g][1] - mNew0) : 0.f;
            const float p2 = live1 ? __expf(s[g][2] - mNew1) : 0.f;
            const float p3 = live1 ? __expf(s[g][3] - mNew1) : 0.f;
            s[g][0] = p0; s[g][1] = p1; s[g][2] = p2; s[g][3] = p3;
            sum0 = __fadd_rn(sum0, __fadd_rn(p0, p1));
            sum1 = __fadd_rn(sum1, __fadd_rn(p2, p3));
        }
#pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, off));
            sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, off));
        }
        lRun0 = __fmaf_rn(alpha0, lRun0, sum0);
        lRun1 = __fmaf_rn(alpha1, lRun1, sum1);
        mRun0 = mNew0; mRun1 = mNew1;

        // ---- O = alpha * O + P . V ----
        // The S registers already hold P in EXACTLY the A-fragment layout (row lane/4 and +8, col
        // (lane%4)*2 and +1), so P feeds the second matmul with no shared-memory round trip.
#pragma unroll
        for (int t = 0; t < OT; t++) {
            acc[t][0] = __fmul_rn(acc[t][0], alpha0);
            acc[t][1] = __fmul_rn(acc[t][1], alpha0);
            acc[t][2] = __fmul_rn(acc[t][2], alpha1);
            acc[t][3] = __fmul_rn(acc[t][3], alpha1);
        }
#pragma unroll
        for (int g = 0; g < NG; g++) {
            __half2 pa = __floats2half2_rn(s[g][0], s[g][1]);
            __half2 pb = __floats2half2_rn(s[g][2], s[g][3]);
            const unsigned int a0 = *reinterpret_cast<unsigned int*>(&pa);
            const unsigned int a1 = *reinterpret_cast<unsigned int*>(&pb);
            const int kIdx = g * 8 + colBase;
#pragma unroll
            for (int t = 0; t < OT; t++) {
                // B (8x8 col-major): b0,b1 = hd-col lane/4 of this slice, key (lane%4)*2 and +1.
                // V^T makes that pair contiguous.
                const int dIdx = t * 8 + (lane >> 2);
                unsigned int b0 = 0;
                if (kIdx + 1 < nk) {
                    b0 = *reinterpret_cast<const unsigned int*>(&Vtsh[dIdx * vStride + kIdx]);
                } else if (kIdx < nk) {
                    __half2 hv = __halves2half2(Vtsh[dIdx * vStride + kIdx], __float2half_rn(0.f));
                    b0 = *reinterpret_cast<unsigned int*>(&hv);
                }
                mma_m16n8k8_f32(acc[t][0], acc[t][1], acc[t][2], acc[t][3], a0, a1, b0,
                                acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
            }
        }
    }

    // ---- normalise and store ----
    // D of the PV mma: the pair (c0,c1) is one row at ADJACENT hd columns; the row is lane/4 (+8).
    const float inv0 = (lRun0 > 0.f) ? 1.f / lRun0 : 0.f;
    const float inv1 = (lRun1 > 0.f) ? 1.f / lRun1 : 0.f;
#pragma unroll
    for (int t = 0; t < OT; t++) {
        const int dcol = t * 8 + colBase;
        if (has0) {
            float* o = ctx + (long)m0abs * qDim + h * HD;
            o[dcol]     = __fmul_rn(acc[t][0], inv0);
            o[dcol + 1] = __fmul_rn(acc[t][1], inv0);
        }
        if (has1) {
            float* o = ctx + (long)m1abs * qDim + h * HD;
            o[dcol]     = __fmul_rn(acc[t][2], inv1);
            o[dcol + 1] = __fmul_rn(acc[t][3], inv1);
        }
    }
}

extern "C" __global__ void attn_fused_bm32_hd64(const float* __restrict__ q, const KV_T* __restrict__ kc,
                                           const KV_T* __restrict__ vc, const int* __restrict__ kvt, int nH, int nKV, int hd,
                                           int startPos, float scale, int window, int M,
                                           float* __restrict__ ctx, const float* __restrict__ sinks KV_SCALE_PARAMS) {
    attn_fused_impl<64, 32, 64>(q, kc, vc, kvt, nH, nKV, startPos, scale, window, M, ctx, sinks KV_SCALE_ARGS);
}

extern "C" __global__ void attn_fused_bm32_hd128(const float* __restrict__ q, const KV_T* __restrict__ kc,
                                           const KV_T* __restrict__ vc, const int* __restrict__ kvt, int nH, int nKV, int hd,
                                           int startPos, float scale, int window, int M,
                                           float* __restrict__ ctx, const float* __restrict__ sinks KV_SCALE_PARAMS) {
    attn_fused_impl<128, 32, 64>(q, kc, vc, kvt, nH, nKV, startPos, scale, window, M, ctx, sinks KV_SCALE_ARGS);
}

extern "C" __global__ void attn_fused_bm32n32_hd64(const float* __restrict__ q, const KV_T* __restrict__ kc,
                                           const KV_T* __restrict__ vc, const int* __restrict__ kvt, int nH, int nKV, int hd,
                                           int startPos, float scale, int window, int M,
                                           float* __restrict__ ctx, const float* __restrict__ sinks KV_SCALE_PARAMS) {
    attn_fused_impl<64, 32, 32>(q, kc, vc, kvt, nH, nKV, startPos, scale, window, M, ctx, sinks KV_SCALE_ARGS);
}

extern "C" __global__ void attn_fused_bm32n32_hd128(const float* __restrict__ q, const KV_T* __restrict__ kc,
                                           const KV_T* __restrict__ vc, const int* __restrict__ kvt, int nH, int nKV, int hd,
                                           int startPos, float scale, int window, int M,
                                           float* __restrict__ ctx, const float* __restrict__ sinks KV_SCALE_PARAMS) {
    attn_fused_impl<128, 32, 32>(q, kc, vc, kvt, nH, nKV, startPos, scale, window, M, ctx, sinks KV_SCALE_ARGS);
}


extern "C" __global__ void attn_fused_bm128_hd64(const float* __restrict__ q, const KV_T* __restrict__ kc,
                                           const KV_T* __restrict__ vc, const int* __restrict__ kvt, int nH, int nKV, int hd,
                                           int startPos, float scale, int window, int M,
                                           float* __restrict__ ctx, const float* __restrict__ sinks KV_SCALE_PARAMS) {
    attn_fused_impl<64, 128, 64>(q, kc, vc, kvt, nH, nKV, startPos, scale, window, M, ctx, sinks KV_SCALE_ARGS);
}

extern "C" __global__ void attn_fused_bm128_hd128(const float* __restrict__ q, const KV_T* __restrict__ kc,
                                           const KV_T* __restrict__ vc, const int* __restrict__ kvt, int nH, int nKV, int hd,
                                           int startPos, float scale, int window, int M,
                                           float* __restrict__ ctx, const float* __restrict__ sinks KV_SCALE_PARAMS) {
    attn_fused_impl<128, 128, 64>(q, kc, vc, kvt, nH, nKV, startPos, scale, window, M, ctx, sinks KV_SCALE_ARGS);
}

// attn_fused_hd256: head dim 256 on a 64-row query tile and a 32-key tile. A 64-key tile at hd 256 needs Ksh + Vtsh of
// 70,656 bytes, over sm_75's 64 KiB a block; 32 keys need 37,376, under the 48 KiB default, so the launch needs no opt-in
// attribute. The query tile stays at 64 rows because Q and O live in registers per warp (64 + 128 a thread at hd 256), so
// the row count sets the register file's use, not shared memory. kStride (264 halves, 132 words) and vStride (40 halves,
// 20 words) keep both mma-loop reads free of bank conflicts.
extern "C" __global__ void attn_fused_hd256(const float* __restrict__ q, const KV_T* __restrict__ kc,
                                            const KV_T* __restrict__ vc, const int* __restrict__ kvt, int nH, int nKV, int hd,
                                            int startPos, float scale, int window, int M,
                                            float* __restrict__ ctx, const float* __restrict__ sinks KV_SCALE_PARAMS) {
    attn_fused_impl<256, 64, 32>(q, kc, vc, kvt, nH, nKV, startPos, scale, window, M, ctx, sinks KV_SCALE_ARGS);
}

// split_f32_to_half2 represents two finite float32 values as hi + lo / loScale, each packed as a half2.
// loScale is a power of two that lifts the exact f32 residual (x - float(f16(x))) into normal f16 range without
// overflowing f16 for the caller's input bound.
__device__ __forceinline__ void split_f32_to_half2(float x0, float x1, float loScale,
                                                   unsigned int &hiOut, unsigned int &loOut) {
    __half2 h = __floats2half2_rn(x0, x1);
    float2 hf = __half22float2(h);
    __half2 l = __floats2half2_rn(__fmul_rn(__fsub_rn(x0, hf.x), loScale),
                                  __fmul_rn(__fsub_rn(x1, hf.y), loScale));
    hiOut = *reinterpret_cast<unsigned int*>(&h);
    loOut = *reinterpret_cast<unsigned int*>(&l);
}

// q_pow2_scale returns an exact power-of-two factor (and its exact reciprocal) so qMax * invQScale < 16384.
// For qMax <= 32768 both outputs are 1; above that, scaling keeps both qHi and (q - qHi) * 2048 inside finite f16.
__device__ __forceinline__ void q_pow2_scale(float qMax, float &qScale, float &invQScale) {
    qScale = 1.f;
    invQScale = 1.f;
    if (qMax > 32768.f && qMax < 1e38f) {
        const unsigned int exp = (__float_as_uint(qMax) >> 23) & 0xffu;
        qScale = __uint_as_float((exp - 13u) << 23);
        invQScale = __uint_as_float((267u - exp) << 23);
    }
}

// stage_tile_vec_nt is stage_tile_vec with an explicit block thread count NT, for warp layouts that split both query
// rows and head dimensions across warps.
template <int HD, int BN, int NT, int kStride, int vStride, typename RowOf>
__device__ __forceinline__ void stage_tile_vec_nt(const KV_T* __restrict__ kc, const KV_T* __restrict__ vc, long colOff,
                                                  __half* Ksh, __half* Vtsh, RowOf rowOf, int kvDim KV_SCALE_PARAMS) {
    constexpr int DV = HD / KV_VW;
    constexpr int NK = BN * DV;
    constexpr int NV = (BN / 2) * DV;
    constexpr int KCAP = 4, VCAP = 2;
    constexpr int BK = (NK / NT) < KCAP ? (NK / NT) : KCAP;
    constexpr int BV = (NV / NT) < VCAP ? (NV / NT) : VCAP;
    static_assert(NK % (NT * BK) == 0 && NV % (NT * BV) == 0, "a full tile divides into whole batches");
    const int tid = threadIdx.x;
#pragma unroll 1
    for (int base = 0; base < NK; base += NT * BK) {
        kv_vec16 r[BK];
#pragma unroll
        for (int i = 0; i < BK; i++) {
            const int v = base + i * NT + tid, kk = v / DV, dv = v - kk * DV;
            const KV_T* src = kc + rowOf(kk) * kvDim + colOff + dv * KV_VW;
            r[i].u = *reinterpret_cast<const KV_VEC_T*>(src);
        }
#pragma unroll
        for (int i = 0; i < BK; i++) {
            const int v = base + i * NT + tid, kk = v / DV, dv = v - kk * DV;
            __half* dst = &Ksh[kk * kStride + dv * KV_VW];
#ifdef KV_F16
            *reinterpret_cast<uint4*>(dst) = r[i].u;
#elif defined(KV_I8)
            const float sk = kscl[rowOf(kk) * (kvDim / HD) + colOff / HD];
            __half2 a = __floats2half2_rn((float)r[i].c[0] * sk, (float)r[i].c[1] * sk);
            __half2 b = __floats2half2_rn((float)r[i].c[2] * sk, (float)r[i].c[3] * sk);
            __half2 c = __floats2half2_rn((float)r[i].c[4] * sk, (float)r[i].c[5] * sk);
            __half2 e = __floats2half2_rn((float)r[i].c[6] * sk, (float)r[i].c[7] * sk);
            uint4 w;
            w.x = *reinterpret_cast<unsigned int*>(&a);
            w.y = *reinterpret_cast<unsigned int*>(&b);
            w.z = *reinterpret_cast<unsigned int*>(&c);
            w.w = *reinterpret_cast<unsigned int*>(&e);
            *reinterpret_cast<uint4*>(dst) = w;
#else
            __half2 a = __floats2half2_rn(r[i].f[0], r[i].f[1]);
            __half2 b = __floats2half2_rn(r[i].f[2], r[i].f[3]);
            uint2 w;
            w.x = *reinterpret_cast<unsigned int*>(&a);
            w.y = *reinterpret_cast<unsigned int*>(&b);
            *reinterpret_cast<uint2*>(dst) = w;
#endif
        }
    }
#pragma unroll 1
    for (int base = 0; base < NV; base += NT * BV) {
        kv_vec16 r0[BV], r1[BV];
#pragma unroll
        for (int i = 0; i < BV; i++) {
            const int u = base + i * NT + tid, kp = u % (BN / 2), dv = u / (BN / 2);
            const KV_T* src0 = vc + rowOf(2 * kp) * kvDim + colOff + dv * KV_VW;
            const KV_T* src1 = vc + rowOf(2 * kp + 1) * kvDim + colOff + dv * KV_VW;
            r0[i].u = *reinterpret_cast<const KV_VEC_T*>(src0);
            r1[i].u = *reinterpret_cast<const KV_VEC_T*>(src1);
        }
#pragma unroll
        for (int i = 0; i < BV; i++) {
            const int u = base + i * NT + tid, kp = u % (BN / 2), dv = u / (BN / 2);
#ifdef KV_I8
            const float sv0 = vscl[rowOf(2 * kp) * (kvDim / HD) + colOff / HD], sv1 = vscl[rowOf(2 * kp + 1) * (kvDim / HD) + colOff / HD];
#endif
#pragma unroll
            for (int j = 0; j < KV_VW; j++) {
                __half2 p = __halves2half2(KV_VEC_HALF(r0[i], j, sv0), KV_VEC_HALF(r1[i], j, sv1));
                *reinterpret_cast<__half2*>(&Vtsh[(dv * KV_VW + j) * vStride + 2 * kp]) = p;
            }
        }
    }
}

// attn_fused_hd256_x: split-f16 precision variant of attn_fused_hd256 on the same 64-row query tile, 32-key tile,
// and 37,376 B dynamic shared memory (Ksh[32][264] + Vtsh[256][40] halves, under sm_75's 48 KiB default).
// Launch contract: GridX = nH, GridY = ceil(M / 64), BlockX = 256 (8 warps: 4 query strips x 2 128-dim halves),
// SharedMemBytes = 37,376.
//
// Splitting the 256 head dims across two warps halves per-thread O accumulators (64 regs) and Q fragments (32 hi + 32 lo),
// keeping both Q and P split-f16 in registers with no local-memory spills and 8 active warps per SM.
// Q is split as qScale * (qHi + qLo / 2048) with exact power-of-two qScale when max|q| > 32768; P is split as
// pHi + pLo / 2^25 so normal weights retain ~22-23 bits and subnormal tail weights stay representable down to ~1e-12.
// After QK^T finishes, Ksh's 16,896 B buffer is reused for the 16,384 B partial-score exchange between the two dim halves.
extern "C" __global__ void __launch_bounds__(256, 1) attn_fused_hd256_x(
    const float* __restrict__ q, const KV_T* __restrict__ kc,
    const KV_T* __restrict__ vc, const int* __restrict__ kvt, int nH, int nKV, int hd,
    int startPos, float scale, int window, int M,
    float* __restrict__ ctx, const float* __restrict__ sinks KV_SCALE_PARAMS) {
    constexpr int HD = 256;
    constexpr int BM = 64;
    constexpr int BN = 32;
    constexpr int NT = 256;
    constexpr int HD_HALF = HD / 2;
    constexpr int OT_HALF = HD_HALF / 8; // 16 output/Q 8-wide slices per warp
    constexpr int NG = BN / 8;           // 4 key 8-wide groups per tile
    constexpr int kStride = HD + KPAD;   // 264 halves (132 words): conflict-free Ksh mma reads
    constexpr int vStride = BN + KPAD;   // 40 halves (20 words): conflict-free Vtsh mma reads
    constexpr float Q_LO_SCALE = 2048.f;
    constexpr float Q_LO_INV = 1.f / 2048.f;
    constexpr float P_LO_SCALE = 33554432.f; // 2^25
    constexpr float P_LO_INV = 1.f / 33554432.f;
    static_assert((size_t)(BM / 16) * 2 * NG * 4 * 32 * sizeof(float) <= (size_t)BN * kStride * sizeof(__half),
                  "partial-S exchange buffer must fit inside Ksh");

    const int h = blockIdx.x;
    if (h >= nH) return;
    const int qTile = blockIdx.y * BM;
    if (qTile >= M) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warpM = warp >> 1;         // 0..3: 16-row query strip
    const int warpD = warp & 1;          // 0..1: 128-dim half of HD
    const int dBase = warpD * HD_HALF;
    const int qRow0 = lane >> 2;
    const int qRow1 = qRow0 + 8;
    const int colBase = (lane & 3) * 2;

    const int kvDim = nKV * HD, group = nH / nKV, kvh = h / group;
    const int qDim = nH * HD;

    extern __shared__ __half sh[];
    __half* Ksh = sh;
    __half* Vtsh = sh + (size_t)BN * kStride;

    const int mBase = qTile + warpM * 16;
    const int m0abs = mBase + qRow0, m1abs = mBase + qRow1;
    const bool has0 = m0abs < M, has1 = m1abs < M;

    // ---- Q into registers as split-f16 A fragments for this warp's 128-dim half ----
    float qMax0 = 0.f, qMax1 = 0.f;
    if (has0) {
        const float* qh = q + (long)m0abs * qDim + h * HD + dBase;
#pragma unroll
        for (int c = 0; c < OT_HALF; c++) {
            const int k0 = c * 8 + colBase;
            qMax0 = fmaxf(qMax0, fmaxf(fabsf(qh[k0]), fabsf(qh[k0 + 1])));
        }
    }
    if (has1) {
        const float* qh = q + (long)m1abs * qDim + h * HD + dBase;
#pragma unroll
        for (int c = 0; c < OT_HALF; c++) {
            const int k0 = c * 8 + colBase;
            qMax1 = fmaxf(qMax1, fmaxf(fabsf(qh[k0]), fabsf(qh[k0 + 1])));
        }
    }
#pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
        qMax0 = fmaxf(qMax0, __shfl_xor_sync(0xffffffffu, qMax0, off));
        qMax1 = fmaxf(qMax1, __shfl_xor_sync(0xffffffffu, qMax1, off));
    }
    float qS0, invQS0, qS1, invQS1;
    q_pow2_scale(qMax0, qS0, invQS0);
    q_pow2_scale(qMax1, qS1, invQS1);

    unsigned int qHi[OT_HALF][2], qLo[OT_HALF][2];
#pragma unroll
    for (int c = 0; c < OT_HALF; c++) {
        const int k0 = dBase + c * 8;
        float v00 = 0.f, v01 = 0.f, v10 = 0.f, v11 = 0.f;
        if (has0) {
            const float* qh = q + (long)m0abs * qDim + h * HD;
            v00 = __fmul_rn(qh[k0 + colBase], invQS0);
            v01 = __fmul_rn(qh[k0 + colBase + 1], invQS0);
        }
        if (has1) {
            const float* qh = q + (long)m1abs * qDim + h * HD;
            v10 = __fmul_rn(qh[k0 + colBase], invQS1);
            v11 = __fmul_rn(qh[k0 + colBase + 1], invQS1);
        }
        split_f32_to_half2(v00, v01, Q_LO_SCALE, qHi[c][0], qLo[c][0]);
        split_f32_to_half2(v10, v11, Q_LO_SCALE, qHi[c][1], qLo[c][1]);
    }

    // ---- online softmax state ----
    const bool hasSink = (sinks != nullptr);
    const float sinkV = hasSink ? sinks[h] : 0.f;
    float mRun0 = hasSink ? sinkV : -1e30f, mRun1 = mRun0;
    float lRun0 = hasSink ? 1.f : 0.f, lRun1 = lRun0;
    float acc[OT_HALF][4];
#pragma unroll
    for (int t = 0; t < OT_HALF; t++) {
        acc[t][0] = 0.f; acc[t][1] = 0.f; acc[t][2] = 0.f; acc[t][3] = 0.f;
    }

    const int nKeys0 = startPos + (has0 ? m0abs : 0) + 1;
    const int nKeys1 = startPos + (has1 ? m1abs : 0) + 1;
    const int winStart0 = (window > 0 && nKeys0 > window) ? nKeys0 - window : 0;
    const int winStart1 = (window > 0 && nKeys1 > window) ? nKeys1 - window : 0;
    const int tileLastRow = (qTile + BM - 1 < M) ? qTile + BM - 1 : M - 1;
    const int blockMaxKeys = startPos + tileLastRow + 1;
    int blockMinWinStart = 0;
    if (window > 0) {
        const int firstRowKeys = startPos + qTile + 1;
        blockMinWinStart = (firstRowKeys > window) ? firstRowKeys - window : 0;
    }

    const bool vecOK = ((reinterpret_cast<unsigned long long>(kc) | reinterpret_cast<unsigned long long>(vc)) & 15) == 0;
    for (int s0 = blockMinWinStart; s0 < blockMaxKeys; s0 += BN) {
        const int nk = (blockMaxKeys - s0 < BN) ? blockMaxKeys - s0 : BN;
        __syncthreads();
        // ---- stage K [nk][HD] and V^T [HD][nk] ----
        const int split = 64 - (s0 & 63);
        const long row0 = KV_ROW(kvt, s0), row1 = (split < nk) ? (long)kvt[(s0 >> 6) + 1] * 64 - split : 0;
        if (nk == BN && vecOK) {
            stage_tile_vec_nt<HD, BN, NT, kStride, vStride>(
                kc, vc, (long)kvh * HD, Ksh, Vtsh, [&](int kk) { return (kk < split ? row0 : row1) + kk; }, kvDim KV_SCALE_ARGS);
        } else {
            for (int idx = threadIdx.x; idx < nk * HD; idx += NT) {
                const int kk = idx / HD, dd = idx - kk * HD;
                const long r = (kk < split ? row0 : row1) + kk;
                const KV_T* src = kc + r * kvDim + kvh * HD;
                Ksh[kk * kStride + dd] = KV_LDHS(src + dd, kscl[r * nKV + kvh]);
            }
            for (int idx = threadIdx.x; idx < nk * HD; idx += NT) {
                const int kk = idx / HD, dd = idx - kk * HD;
                const long r = (kk < split ? row0 : row1) + kk;
                const KV_T* src = vc + r * kvDim + kvh * HD;
                Vtsh[dd * vStride + kk] = KV_LDHS(src + dd, vscl[r * nKV + kvh]);
            }
        }
        __syncthreads();

        // ---- partial S = (qHi + qLo / 2048) . K^T for this warp's 128-dim half ----
        float s[NG][4];
#pragma unroll
        for (int g = 0; g < NG; g++) {
            const int kIdx = g * 8 + (lane >> 2);
            float sh0 = 0.f, sh1 = 0.f, sh2 = 0.f, sh3 = 0.f;
            float sl0 = 0.f, sl1 = 0.f, sl2 = 0.f, sl3 = 0.f;
#pragma unroll
            for (int c = 0; c < OT_HALF; c++) {
                unsigned int b0 = 0;
                if (kIdx < nk) b0 = *reinterpret_cast<const unsigned int*>(&Ksh[kIdx * kStride + dBase + c * 8 + colBase]);
                mma_m16n8k8_f32(sh0, sh1, sh2, sh3, qHi[c][0], qHi[c][1], b0, sh0, sh1, sh2, sh3);
                mma_m16n8k8_f32(sl0, sl1, sl2, sl3, qLo[c][0], qLo[c][1], b0, sl0, sl1, sl2, sl3);
            }
            s[g][0] = __fmul_rn(__fmaf_rn(sl0, Q_LO_INV, sh0), qS0);
            s[g][1] = __fmul_rn(__fmaf_rn(sl1, Q_LO_INV, sh1), qS0);
            s[g][2] = __fmul_rn(__fmaf_rn(sl2, Q_LO_INV, sh2), qS1);
            s[g][3] = __fmul_rn(__fmaf_rn(sl3, Q_LO_INV, sh3), qS1);
        }

        // ---- sum the two 128-dim halves of S through Ksh (now dead for this tile; Vtsh is untouched) ----
        __syncthreads();
        float* sExch = reinterpret_cast<float*>(Ksh);
        const int mySlot = (warpM * 2 + warpD) * (NG * 4 * 32);
        const int peerSlot = (warpM * 2 + (warpD ^ 1)) * (NG * 4 * 32);
#pragma unroll
        for (int g = 0; g < NG; g++) {
            const int off = g * (4 * 32) + lane;
            sExch[mySlot + off] = s[g][0];
            sExch[mySlot + off + 32] = s[g][1];
            sExch[mySlot + off + 64] = s[g][2];
            sExch[mySlot + off + 96] = s[g][3];
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < NG; g++) {
            const int off = g * (4 * 32) + lane;
            s[g][0] = __fadd_rn(s[g][0], sExch[peerSlot + off]);
            s[g][1] = __fadd_rn(s[g][1], sExch[peerSlot + off + 32]);
            s[g][2] = __fadd_rn(s[g][2], sExch[peerSlot + off + 64]);
            s[g][3] = __fadd_rn(s[g][3], sExch[peerSlot + off + 96]);
        }

        // ---- mask + online softmax + split-f16 P ----
        float tileMax0 = -1e30f, tileMax1 = -1e30f;
#pragma unroll
        for (int g = 0; g < NG; g++) {
            const int kA = s0 + g * 8 + colBase, kB = kA + 1;
            const int lim = s0 + nk;
            const float a0 = (kA >= winStart0 && kA < nKeys0 && kA < lim) ? attn_score_rn(s[g][0], scale) : -1e30f;
            const float a1 = (kB >= winStart0 && kB < nKeys0 && kB < lim) ? attn_score_rn(s[g][1], scale) : -1e30f;
            const float b0 = (kA >= winStart1 && kA < nKeys1 && kA < lim) ? attn_score_rn(s[g][2], scale) : -1e30f;
            const float b1 = (kB >= winStart1 && kB < nKeys1 && kB < lim) ? attn_score_rn(s[g][3], scale) : -1e30f;
            s[g][0] = a0; s[g][1] = a1; s[g][2] = b0; s[g][3] = b1;
            tileMax0 = fmaxf(tileMax0, fmaxf(a0, a1));
            tileMax1 = fmaxf(tileMax1, fmaxf(b0, b1));
        }
#pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            tileMax0 = fmaxf(tileMax0, __shfl_xor_sync(0xffffffffu, tileMax0, off));
            tileMax1 = fmaxf(tileMax1, __shfl_xor_sync(0xffffffffu, tileMax1, off));
        }
        const float mNew0 = fmaxf(mRun0, tileMax0), mNew1 = fmaxf(mRun1, tileMax1);
        const float alpha0 = __expf(__fsub_rn(mRun0, mNew0)), alpha1 = __expf(__fsub_rn(mRun1, mNew1));

        const bool live0 = mNew0 > -1e29f, live1 = mNew1 > -1e29f;
        float sum0 = 0.f, sum1 = 0.f;
        unsigned int pHi[NG][2], pLo[NG][2];
#pragma unroll
        for (int g = 0; g < NG; g++) {
            const float p0 = live0 ? __expf(__fsub_rn(s[g][0], mNew0)) : 0.f;
            const float p1 = live0 ? __expf(__fsub_rn(s[g][1], mNew0)) : 0.f;
            const float p2 = live1 ? __expf(__fsub_rn(s[g][2], mNew1)) : 0.f;
            const float p3 = live1 ? __expf(__fsub_rn(s[g][3], mNew1)) : 0.f;
            sum0 = __fadd_rn(sum0, __fadd_rn(p0, p1));
            sum1 = __fadd_rn(sum1, __fadd_rn(p2, p3));
            split_f32_to_half2(p0, p1, P_LO_SCALE, pHi[g][0], pLo[g][0]);
            split_f32_to_half2(p2, p3, P_LO_SCALE, pHi[g][1], pLo[g][1]);
        }
#pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, off));
            sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, off));
        }
        lRun0 = __fmaf_rn(alpha0, lRun0, sum0);
        lRun1 = __fmaf_rn(alpha1, lRun1, sum1);
        mRun0 = mNew0; mRun1 = mNew1;

        // ---- O = alpha * O + (pHi + pLo / 2^25) . V for this warp's 128-dim half ----
#pragma unroll
        for (int t = 0; t < OT_HALF; t++) {
            float a0 = __fmul_rn(acc[t][0], alpha0);
            float a1 = __fmul_rn(acc[t][1], alpha0);
            float a2 = __fmul_rn(acc[t][2], alpha1);
            float a3 = __fmul_rn(acc[t][3], alpha1);
            float lo0 = 0.f, lo1 = 0.f, lo2 = 0.f, lo3 = 0.f;
            const int dIdx = dBase + t * 8 + (lane >> 2);
#pragma unroll
            for (int g = 0; g < NG; g++) {
                const int kIdx = g * 8 + colBase;
                unsigned int b0 = 0;
                if (kIdx + 1 < nk) {
                    b0 = *reinterpret_cast<const unsigned int*>(&Vtsh[dIdx * vStride + kIdx]);
                } else if (kIdx < nk) {
                    __half2 hv = __halves2half2(Vtsh[dIdx * vStride + kIdx], __float2half_rn(0.f));
                    b0 = *reinterpret_cast<unsigned int*>(&hv);
                }
                mma_m16n8k8_f32(a0, a1, a2, a3, pHi[g][0], pHi[g][1], b0, a0, a1, a2, a3);
                mma_m16n8k8_f32(lo0, lo1, lo2, lo3, pLo[g][0], pLo[g][1], b0, lo0, lo1, lo2, lo3);
            }
            acc[t][0] = __fmaf_rn(lo0, P_LO_INV, a0);
            acc[t][1] = __fmaf_rn(lo1, P_LO_INV, a1);
            acc[t][2] = __fmaf_rn(lo2, P_LO_INV, a2);
            acc[t][3] = __fmaf_rn(lo3, P_LO_INV, a3);
        }
    }

    // ---- normalise and store this warp's 128-dim half ----
    const float inv0 = (lRun0 > 0.f) ? 1.f / lRun0 : 0.f;
    const float inv1 = (lRun1 > 0.f) ? 1.f / lRun1 : 0.f;
#pragma unroll
    for (int t = 0; t < OT_HALF; t++) {
        const int dcol = dBase + t * 8 + colBase;
        if (has0) {
            float* o = ctx + (long)m0abs * qDim + h * HD;
            o[dcol]     = __fmul_rn(acc[t][0], inv0);
            o[dcol + 1] = __fmul_rn(acc[t][1], inv0);
        }
        if (has1) {
            float* o = ctx + (long)m1abs * qDim + h * HD;
            o[dcol]     = __fmul_rn(acc[t][2], inv1);
            o[dcol + 1] = __fmul_rn(acc[t][3], inv1);
        }
    }
}
