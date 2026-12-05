// prefill_g32.cu — the batched prefill pass's kernels for per-32 activation quantization (the q4k lane).
//
// Each kernel is the M-row twin of a per-32 decode kernel in actgroup.cu, which this file includes for its device functions
// (quantG32, q4kScaleMin, q5kLo/q5kHi, warpSum) with that module's kernels compiled out. Every (output row, activation row)
// pair runs its decode kernel's arithmetic in the same lane order with the same explicit __fmaf_rn / __fmul_rn, and is
// warp-reduced once after all K, so each output equals the decode kernel's to the bit (docs/kernel-bit-identity.md).
//
// LAYOUT. Activation row m is K/4 packed ints at A + m·K/4 and 2·K/32 floats at aS + m·2·K/32: the per-group scales, then the
// per-group sums (quantG32; the resident runner's actScaleLen). Outputs are [M, N] row-major.
//
// THE ROWS GEMVS hold RN output rows' weights for one K step in registers and apply them to an MT tile of activation rows, so a
// weight is loaded once a tile instead of once a row. The quantizers are one block per row, decode's launch shape.

#define ACTGROUP_DEVICE_ONLY
#include "actgroup.cu"

#ifndef RN
#define RN 2
#endif
#ifndef MT
#define MT 8
#endif

// rowsEpilogueT / q4kRows are the rows GEMV's templates: R output rows a warp, a tile of T activation rows. Every (n, m) element
// runs the same lane map and arithmetic order at any R and T, so each instantiation equals decode's to the bit; R and T only
// decide how many weight rows share an activation load and how many activation rows share a weight load.
// rowsEpilogue reduces facc[r][t] and writes dst[m, n] for this warp's R rows and the tile's rows: decode's epilogue per element.
// wScale is the int8 row scales (finish = sum·wScale[n] + bias) or null (sum + bias).
template <int R, int T>
__device__ __forceinline__ void rowsEpilogueT(float (&facc)[R][T], int n0, int N, int m0, int mcnt, int lane,
                                             const float* __restrict__ wScale, const float* __restrict__ bias,
                                             float* __restrict__ dst, int accum) {
    #pragma unroll
    for (int r = 0; r < R; r++) {
        #pragma unroll
        for (int t = 0; t < T; t++) {
            if (t < mcnt) {
                float s = warpSum(facc[r][t]);
                int n = n0 + r;
                if (lane == 0 && n < N) {
                    float val = wScale ? __fmaf_rn(s, wScale[n], (bias ? bias[n] : 0.f)) : __fadd_rn(s, (bias ? bias[n] : 0.f));
                    long o = (long)(m0 + t) * N + n;
                    dst[o] = accum ? dst[o] + val : val;
                }
            }
        }
    }
}

// gemv_q4k_g32_rows: gemv_q4k_g32 over M activation rows (rowQ4K's lane map: lane l on sub-block pair j = l & 3 of block
// b0 + (l >> 2), 8 blocks a pass). R rows a warp, 8 warps a 256-thread block.
template <int R, int T>
__device__ __forceinline__ void q4kRows(const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS,
                                        const float* __restrict__ bias, int N, int nSB, int M, float* __restrict__ dst, int accum) {
    int lane = threadIdx.x & 31;
    int n0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * R;
    if (n0 >= N) return;
    int j = lane & 3, sub = lane >> 2;
    int Kw = nSB * 64, nG = nSB * 8;
    for (int m0 = 0; m0 < M; m0 += T) {
        int mcnt = min(T, M - m0);
        float facc[R][T];
        #pragma unroll
        for (int r = 0; r < R; r++)
            #pragma unroll
            for (int t = 0; t < T; t++) facc[r][t] = 0.f;
        for (int b0 = 0; b0 < nSB; b0 += 8) {
            int b = b0 + sub;
            if (b >= nSB) continue;
            int lo[R][8], hi[R][8];
            float sLo[R], sHi[R], mnLo[R], mnHi[R];
            #pragma unroll
            for (int r = 0; r < R; r++) {
                int n = min(n0 + r, N - 1); // an out-of-range row computes row N-1 and is not written
                const unsigned int* blk = W + ((long)n * nSB + b) * 36;
                uint4 hdr = *reinterpret_cast<const uint4*>(blk);
                float d = __half2float(__ushort_as_half((unsigned short)(hdr.x & 0xffffu)));
                float dmin = __half2float(__ushort_as_half((unsigned short)(hdr.x >> 16)));
                int scLo, mLo, scHi, mHi;
                q4kScaleMin(j << 1, hdr.y, hdr.z, hdr.w, &scLo, &mLo);
                q4kScaleMin((j << 1) | 1, hdr.y, hdr.z, hdr.w, &scHi, &mHi);
                sLo[r] = __fmul_rn(d, (float)scLo);
                sHi[r] = __fmul_rn(d, (float)scHi);
                mnLo[r] = -__fmul_rn(dmin, (float)mLo);
                mnHi[r] = -__fmul_rn(dmin, (float)mHi);
                const uint4* qv = reinterpret_cast<const uint4*>(blk + 4 + (j << 3));
                uint4 q0 = qv[0], q1 = qv[1];
                unsigned int c[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    lo[r][i] = (int)(c[i] & 0x0F0F0F0Fu);
                    hi[r][i] = (int)((c[i] >> 4) & 0x0F0F0F0Fu);
                }
            }
            int g = (b << 3) + (j << 1);
            #pragma unroll
            for (int t = 0; t < T; t++) {
                if (t < mcnt) {
                    int m = m0 + t;
                    const int4* av = reinterpret_cast<const int4*>(A + (long)m * Kw + (b << 6) + (j << 4));
                    int4 l0 = av[0], l1 = av[1], h0 = av[2], h1 = av[3];
                    const float* as = aS + (long)m * 2 * nG;
                    float a0 = as[g], a1 = as[g + 1], u0 = as[nG + g], u1 = as[nG + g + 1];
                    #pragma unroll
                    for (int r = 0; r < R; r++) {
                        int pLo = 0, pHi = 0;
                        pLo = __dp4a(lo[r][0], l0.x, pLo);
                        pLo = __dp4a(lo[r][1], l0.y, pLo);
                        pLo = __dp4a(lo[r][2], l0.z, pLo);
                        pLo = __dp4a(lo[r][3], l0.w, pLo);
                        pLo = __dp4a(lo[r][4], l1.x, pLo);
                        pLo = __dp4a(lo[r][5], l1.y, pLo);
                        pLo = __dp4a(lo[r][6], l1.z, pLo);
                        pLo = __dp4a(lo[r][7], l1.w, pLo);
                        pHi = __dp4a(hi[r][0], h0.x, pHi);
                        pHi = __dp4a(hi[r][1], h0.y, pHi);
                        pHi = __dp4a(hi[r][2], h0.z, pHi);
                        pHi = __dp4a(hi[r][3], h0.w, pHi);
                        pHi = __dp4a(hi[r][4], h1.x, pHi);
                        pHi = __dp4a(hi[r][5], h1.y, pHi);
                        pHi = __dp4a(hi[r][6], h1.z, pHi);
                        pHi = __dp4a(hi[r][7], h1.w, pHi);
                        float f = facc[r][t];
                        f = __fmaf_rn((float)pLo, __fmul_rn(sLo[r], a0), f);
                        f = __fmaf_rn((float)pHi, __fmul_rn(sHi[r], a1), f);
                        f = __fmaf_rn(mnLo[r], u0, f);
                        f = __fmaf_rn(mnHi[r], u1, f);
                        facc[r][t] = f;
                    }
                }
            }
        }
        rowsEpilogueT<R, T>(facc, n0, N, m0, mcnt, lane, (const float*)0, bias, dst, accum);
    }
}


// q4kRowsPF is q4kRows with the next pass's weight loads issued before this pass's arithmetic: each lane holds the raw
// header and nibbles of its block for the pass after the current one, so a warp always has a weight load in flight while it
// runs the dot products. The lane map, the per-lane fold order and the epilogue are q4kRows' exactly, so every (n, m) element
// still equals decode's to the bit; only when each load is issued moves.
template <int R, int T>
__device__ __forceinline__ void q4kRowsPF(const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS,
                                          const float* __restrict__ bias, int N, int nSB, int M, float* __restrict__ dst, int accum) {
    int lane = threadIdx.x & 31;
    int n0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * R;
    if (n0 >= N) return;
    int j = lane & 3, sub = lane >> 2;
    int Kw = nSB * 64, nG = nSB * 8;
    for (int m0 = 0; m0 < M; m0 += T) {
        int mcnt = min(T, M - m0);
        float facc[R][T];
        #pragma unroll
        for (int r = 0; r < R; r++)
            #pragma unroll
            for (int t = 0; t < T; t++) facc[r][t] = 0.f;
        uint4 nh[R], nq0[R], nq1[R];
        auto fetch = [&](int b) {
            if (b < nSB) {
                #pragma unroll
                for (int r = 0; r < R; r++) {
                    int n = min(n0 + r, N - 1);
                    const unsigned int* blk = W + ((long)n * nSB + b) * 36;
                    nh[r] = *reinterpret_cast<const uint4*>(blk);
                    const uint4* qv = reinterpret_cast<const uint4*>(blk + 4 + (j << 3));
                    nq0[r] = qv[0];
                    nq1[r] = qv[1];
                }
            }
        };
        fetch(sub);
        for (int b0 = 0; b0 < nSB; b0 += 8) {
            int b = b0 + sub;
            uint4 hh[R], h0[R], h1[R];
            #pragma unroll
            for (int r = 0; r < R; r++) {
                hh[r] = nh[r];
                h0[r] = nq0[r];
                h1[r] = nq1[r];
            }
            fetch(b + 8);
            if (b >= nSB) continue;
            int lo[R][8], hi[R][8];
            float sLo[R], sHi[R], mnLo[R], mnHi[R];
            #pragma unroll
            for (int r = 0; r < R; r++) {
                uint4 hdr = hh[r];
                float d = __half2float(__ushort_as_half((unsigned short)(hdr.x & 0xffffu)));
                float dmin = __half2float(__ushort_as_half((unsigned short)(hdr.x >> 16)));
                int scLo, mLo, scHi, mHi;
                q4kScaleMin(j << 1, hdr.y, hdr.z, hdr.w, &scLo, &mLo);
                q4kScaleMin((j << 1) | 1, hdr.y, hdr.z, hdr.w, &scHi, &mHi);
                sLo[r] = __fmul_rn(d, (float)scLo);
                sHi[r] = __fmul_rn(d, (float)scHi);
                mnLo[r] = -__fmul_rn(dmin, (float)mLo);
                mnHi[r] = -__fmul_rn(dmin, (float)mHi);
                unsigned int c[8] = {h0[r].x, h0[r].y, h0[r].z, h0[r].w, h1[r].x, h1[r].y, h1[r].z, h1[r].w};
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    lo[r][i] = (int)(c[i] & 0x0F0F0F0Fu);
                    hi[r][i] = (int)((c[i] >> 4) & 0x0F0F0F0Fu);
                }
            }
            int g = (b << 3) + (j << 1);
            #pragma unroll
            for (int t = 0; t < T; t++) {
                if (t < mcnt) {
                    int m = m0 + t;
                    const int4* av = reinterpret_cast<const int4*>(A + (long)m * Kw + (b << 6) + (j << 4));
                    int4 l0 = av[0], l1 = av[1], hA = av[2], hB = av[3];
                    const float* as = aS + (long)m * 2 * nG;
                    float a0 = as[g], a1 = as[g + 1], u0 = as[nG + g], u1 = as[nG + g + 1];
                    #pragma unroll
                    for (int r = 0; r < R; r++) {
                        int pLo = 0, pHi = 0;
                        pLo = __dp4a(lo[r][0], l0.x, pLo);
                        pLo = __dp4a(lo[r][1], l0.y, pLo);
                        pLo = __dp4a(lo[r][2], l0.z, pLo);
                        pLo = __dp4a(lo[r][3], l0.w, pLo);
                        pLo = __dp4a(lo[r][4], l1.x, pLo);
                        pLo = __dp4a(lo[r][5], l1.y, pLo);
                        pLo = __dp4a(lo[r][6], l1.z, pLo);
                        pLo = __dp4a(lo[r][7], l1.w, pLo);
                        pHi = __dp4a(hi[r][0], hA.x, pHi);
                        pHi = __dp4a(hi[r][1], hA.y, pHi);
                        pHi = __dp4a(hi[r][2], hA.z, pHi);
                        pHi = __dp4a(hi[r][3], hA.w, pHi);
                        pHi = __dp4a(hi[r][4], hB.x, pHi);
                        pHi = __dp4a(hi[r][5], hB.y, pHi);
                        pHi = __dp4a(hi[r][6], hB.z, pHi);
                        pHi = __dp4a(hi[r][7], hB.w, pHi);
                        float f = facc[r][t];
                        f = __fmaf_rn((float)pLo, __fmul_rn(sLo[r], a0), f);
                        f = __fmaf_rn((float)pHi, __fmul_rn(sHi[r], a1), f);
                        f = __fmaf_rn(mnLo[r], u0, f);
                        f = __fmaf_rn(mnHi[r], u1, f);
                        facc[r][t] = f;
                    }
                }
            }
        }
        rowsEpilogueT<R, T>(facc, n0, N, m0, mcnt, lane, (const float*)0, bias, dst, accum);
    }
}

// q4kRowsPP is q4kRowsPF made persistent: a grid of whole waves (two 256-thread blocks a SM) walks the (row group, activation
// tile) units in turn, each warp taking every warps-th, and the prefetch runs across units: a unit's last pass loads the next
// unit's first, so a warp's weight stream doesn't stop for its epilogue. At a few rows the dot products take most of the
// weights' read time, and a warp of q4kRowsPF lives only a few passes, too few to hide them. The lane map, the per-lane fold
// order and the epilogue are q4kRows' exactly, so every (n, m) element still equals decode's to the bit.
template <int R, int T>
__device__ __forceinline__ void q4kRowsPP(const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS,
                                          const float* __restrict__ bias, int N, int nSB, int M, float* __restrict__ dst, int accum) {
    int lane = threadIdx.x & 31;
    int warps = gridDim.x * (blockDim.x >> 5);
    int rg = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int nRG = (N + R - 1) / R;
    if (rg >= nRG) return;
    int j = lane & 3, sub = lane >> 2;
    int Kw = nSB * 64, nG = nSB * 8;
    int nPass = (nSB + 7) >> 3;
    uint4 nh[R], nq0[R], nq1[R];
    auto fetch = [&](int n0, int b) {
        if (b < nSB) {
            #pragma unroll
            for (int r = 0; r < R; r++) {
                int n = min(n0 + r, N - 1);
                const unsigned int* blk = W + ((long)n * nSB + b) * 36;
                nh[r] = *reinterpret_cast<const uint4*>(blk);
                const uint4* qv = reinterpret_cast<const uint4*>(blk + 4 + (j << 3));
                nq0[r] = qv[0];
                nq1[r] = qv[1];
            }
        }
    };
    int m0 = 0;
    fetch(rg * R, sub);
    for (;;) {
        int n0 = rg * R;
        int mcnt = min(T, M - m0);
        int nrg = rg, nm0 = m0 + T;
        if (nm0 >= M) {
            nrg = rg + warps;
            nm0 = 0;
        }
        float facc[R][T];
        #pragma unroll
        for (int r = 0; r < R; r++)
            #pragma unroll
            for (int t = 0; t < T; t++) facc[r][t] = 0.f;
        for (int pass = 0; pass < nPass; pass++) {
            int b = (pass << 3) + sub;
            uint4 hh[R], h0[R], h1[R];
            #pragma unroll
            for (int r = 0; r < R; r++) {
                hh[r] = nh[r];
                h0[r] = nq0[r];
                h1[r] = nq1[r];
            }
            if (pass + 1 < nPass) fetch(n0, b + 8);
            else if (nrg < nRG) fetch(nrg * R, sub);
            if (b >= nSB) continue;
            int lo[R][8], hi[R][8];
            float sLo[R], sHi[R], mnLo[R], mnHi[R];
            #pragma unroll
            for (int r = 0; r < R; r++) {
                uint4 hdr = hh[r];
                float d = __half2float(__ushort_as_half((unsigned short)(hdr.x & 0xffffu)));
                float dmin = __half2float(__ushort_as_half((unsigned short)(hdr.x >> 16)));
                int scLo, mLo, scHi, mHi;
                q4kScaleMin(j << 1, hdr.y, hdr.z, hdr.w, &scLo, &mLo);
                q4kScaleMin((j << 1) | 1, hdr.y, hdr.z, hdr.w, &scHi, &mHi);
                sLo[r] = __fmul_rn(d, (float)scLo);
                sHi[r] = __fmul_rn(d, (float)scHi);
                mnLo[r] = -__fmul_rn(dmin, (float)mLo);
                mnHi[r] = -__fmul_rn(dmin, (float)mHi);
                unsigned int c[8] = {h0[r].x, h0[r].y, h0[r].z, h0[r].w, h1[r].x, h1[r].y, h1[r].z, h1[r].w};
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    lo[r][i] = (int)(c[i] & 0x0F0F0F0Fu);
                    hi[r][i] = (int)((c[i] >> 4) & 0x0F0F0F0Fu);
                }
            }
            int g = (b << 3) + (j << 1);
            #pragma unroll
            for (int t = 0; t < T; t++) {
                if (t < mcnt) {
                    int m = m0 + t;
                    const int4* av = reinterpret_cast<const int4*>(A + (long)m * Kw + (b << 6) + (j << 4));
                    int4 l0 = av[0], l1 = av[1], hA = av[2], hB = av[3];
                    const float* as = aS + (long)m * 2 * nG;
                    float a0 = as[g], a1 = as[g + 1], u0 = as[nG + g], u1 = as[nG + g + 1];
                    #pragma unroll
                    for (int r = 0; r < R; r++) {
                        int pLo = 0, pHi = 0;
                        pLo = __dp4a(lo[r][0], l0.x, pLo);
                        pLo = __dp4a(lo[r][1], l0.y, pLo);
                        pLo = __dp4a(lo[r][2], l0.z, pLo);
                        pLo = __dp4a(lo[r][3], l0.w, pLo);
                        pLo = __dp4a(lo[r][4], l1.x, pLo);
                        pLo = __dp4a(lo[r][5], l1.y, pLo);
                        pLo = __dp4a(lo[r][6], l1.z, pLo);
                        pLo = __dp4a(lo[r][7], l1.w, pLo);
                        pHi = __dp4a(hi[r][0], hA.x, pHi);
                        pHi = __dp4a(hi[r][1], hA.y, pHi);
                        pHi = __dp4a(hi[r][2], hA.z, pHi);
                        pHi = __dp4a(hi[r][3], hA.w, pHi);
                        pHi = __dp4a(hi[r][4], hB.x, pHi);
                        pHi = __dp4a(hi[r][5], hB.y, pHi);
                        pHi = __dp4a(hi[r][6], hB.z, pHi);
                        pHi = __dp4a(hi[r][7], hB.w, pHi);
                        float f = facc[r][t];
                        f = __fmaf_rn((float)pLo, __fmul_rn(sLo[r], a0), f);
                        f = __fmaf_rn((float)pHi, __fmul_rn(sHi[r], a1), f);
                        f = __fmaf_rn(mnLo[r], u0, f);
                        f = __fmaf_rn(mnHi[r], u1, f);
                        facc[r][t] = f;
                    }
                }
            }
        }
        rowsEpilogueT<R, T>(facc, n0, N, m0, mcnt, lane, (const float*)0, bias, dst, accum);
        if (nrg >= nRG) break;
        rg = nrg;
        m0 = nm0;
    }
}

extern "C" {

// rmsnorm_quant_g32_batched: rmsnorm_quant_g32 per row, grid.x = M (blockDim 256, the decode ladder). Shared: N + blockDim floats.
__global__ void rmsnorm_quant_g32_batched(const float* __restrict__ x, const float* __restrict__ w,
                                          int N, float eps, int addOne, int* __restrict__ aq, float* __restrict__ aScale) {
    extern __shared__ float sh[];
    int m = blockIdx.x;
    const float* xr = x + (long)m * N;
    float* normed = sh;
    float* red = sh + N;
    int t = threadIdx.x, nt = blockDim.x;
    float ss = 0.f;
    for (int k = t; k < N; k += nt) ss = __fmaf_rn(xr[k], xr[k], ss);
    red[t] = ss; __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) { if (t < o) red[t] += red[t + o]; __syncthreads(); }
    float rnorm = 1.f / sqrtf(red[0] / N + eps); __syncthreads();
    for (int k = t; k < N; k += nt) { float g = addOne ? (1.f + w[k]) : w[k]; normed[k] = xr[k] * g * rnorm; }
    __syncthreads();
    quantG32(normed, N / 32, aq + (long)m * (N / 4), aScale + (long)m * 2 * (N / 32));
}

// quant_vec_g32_batched: quant_vec_g32 per row, grid.x = M. No shared memory is read.
__global__ void quant_vec_g32_batched(const float* __restrict__ x, int N, int* __restrict__ q, float* __restrict__ scale, int M) {
    int m = blockIdx.x;
    quantG32(x + (long)m * N, N / 32, q + (long)m * (N / 4), scale + (long)m * 2 * (N / 32));
}

// glu_quant_g32_batched: glu_quant_g32 per row, grid.x = M, with glu_quant_batched's argument list. g is [M, I], and u is [M, I]
// row-major from u + uOff (row stride I, as glu_quant_batched reads it), so a gate‖up buffer of row stride 2I is not a valid u.
// The product act(g)·u is written back over the gate row (glu_quant_batched's convention; g carries no __restrict__) and
// quantized after the barrier, which makes the block's global writes visible to the quantizing threads.
__global__ void glu_quant_g32_batched(float* g, const float* __restrict__ u, int uOff, int I, int act,
                                      int* __restrict__ q, float* __restrict__ scale, int M) {
    int m = blockIdx.x;
    float* gr = g + (long)m * I;
    const float* ur = u + (long)m * I + uOff;
    int t = threadIdx.x, nt = blockDim.x;
    for (int k = t; k < I; k += nt) {
        float x = gr[k], a;
        if (act == ACT_SILU) {
            a = x / (1.f + expf(-x));
        } else {
            a = 0.5f * x * (1.f + tanhf(0.7978845608028654f * (__fmaf_rn(0.044715f, __fmul_rn(__fmul_rn(x, x), x), x))));
        }
        gr[k] = a * ur[k];
    }
    __syncthreads();
    quantG32(gr, I / 32, q + (long)m * (I / 4), scale + (long)m * 2 * (I / 32));
}

// rowsEpilogue is rowsEpilogueT at the file's RN and MT, for the kernels below.
__device__ __forceinline__ void rowsEpilogue(float (&facc)[RN][MT], int n0, int N, int m0, int mcnt, int lane,
                                             const float* __restrict__ wScale, const float* __restrict__ bias,
                                             float* __restrict__ dst, int accum) {
    rowsEpilogueT<RN, MT>(facc, n0, N, m0, mcnt, lane, wScale, bias, dst, accum);
}

// gemv_q4k_g32_rows: q4kRows at RN rows a warp and MT-row tiles, the pass's default. The _rRmT instantiations are the
// shapes a pass picks by its width (q4kRowsShape); their grids hold 8·R output rows a block.
__global__ void gemv_q4k_g32_rows(const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS,
                                  const float* __restrict__ bias, int N, int nSB, int M, float* __restrict__ dst, int accum) {
    q4kRows<RN, MT>(W, A, aS, bias, N, nSB, M, dst, accum);
}
__global__ void gemv_q4k_g32_rows_r1m8(const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS,
                                       const float* __restrict__ bias, int N, int nSB, int M, float* __restrict__ dst, int accum) {
    q4kRows<1, 8>(W, A, aS, bias, N, nSB, M, dst, accum);
}
__global__ void gemv_q4k_g32_rows_r4m4(const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS,
                                       const float* __restrict__ bias, int N, int nSB, int M, float* __restrict__ dst, int accum) {
    q4kRows<4, 4>(W, A, aS, bias, N, nSB, M, dst, accum);
}
__global__ void gemv_q4k_g32_rows_r4m8(const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS,
                                       const float* __restrict__ bias, int N, int nSB, int M, float* __restrict__ dst, int accum) {
    q4kRows<4, 8>(W, A, aS, bias, N, nSB, M, dst, accum);
}

// gemv_q5k_g32_rows: gemv_q5k_g32 over M activation rows (rowsQ5K's lane map: 8 lanes a block, 4 blocks in flight; lane l on
// pair j = (l & 7) >> 1, half h = l & 1).
__global__ void gemv_q5k_g32_rows(const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS,
                                  const float* __restrict__ bias, int N, int nSB, int M, float* __restrict__ dst, int accum) {
    int lane = threadIdx.x & 31;
    int n0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RN;
    if (n0 >= N) return;
    int sub = lane >> 3, j = (lane & 7) >> 1, h = lane & 1;
    int Kw = nSB * 64, nG = nSB * 8;
    for (int m0 = 0; m0 < M; m0 += MT) {
        int mcnt = min(MT, M - m0);
        float facc[RN][MT];
        #pragma unroll
        for (int r = 0; r < RN; r++)
            #pragma unroll
            for (int t = 0; t < MT; t++) facc[r][t] = 0.f;
        for (int b0 = 0; b0 < nSB; b0 += 4) {
            int b = b0 + sub;
            if (b >= nSB) continue;
            int lo[RN][4], hi[RN][4];
            float sLo[RN], sHi[RN], mn[RN];
            #pragma unroll
            for (int r = 0; r < RN; r++) {
                int n = min(n0 + r, N - 1);
                const unsigned int* blk = W + ((long)n * nSB + b) * 44;
                uint4 hdr = *reinterpret_cast<const uint4*>(blk);
                uint4 qh = *reinterpret_cast<const uint4*>(blk + 4 + (h << 2));
                uint4 q = *reinterpret_cast<const uint4*>(blk + 12 + (j << 3) + (h << 2));
                float d = __half2float(__ushort_as_half((unsigned short)(hdr.x & 0xffffu)));
                float dmin = __half2float(__ushort_as_half((unsigned short)(hdr.x >> 16)));
                int scLo, mLo, scHi, mHi;
                q4kScaleMin(j << 1, hdr.y, hdr.z, hdr.w, &scLo, &mLo);
                q4kScaleMin((j << 1) | 1, hdr.y, hdr.z, hdr.w, &scHi, &mHi);
                int sl = j << 1, shf = sl + 1;
                lo[r][0] = q5kLo(q.x, qh.x, sl); lo[r][1] = q5kLo(q.y, qh.y, sl);
                lo[r][2] = q5kLo(q.z, qh.z, sl); lo[r][3] = q5kLo(q.w, qh.w, sl);
                hi[r][0] = q5kHi(q.x, qh.x, shf); hi[r][1] = q5kHi(q.y, qh.y, shf);
                hi[r][2] = q5kHi(q.z, qh.z, shf); hi[r][3] = q5kHi(q.w, qh.w, shf);
                sLo[r] = __fmul_rn(d, (float)scLo);
                sHi[r] = __fmul_rn(d, (float)scHi);
                mn[r] = -__fmul_rn(dmin, (float)(h ? mHi : mLo));
            }
            int g = (b << 3) + (j << 1);
            #pragma unroll
            for (int t = 0; t < MT; t++) {
                if (t < mcnt) {
                    int m = m0 + t;
                    const int* am = A + (long)m * Kw;
                    int4 alo = *reinterpret_cast<const int4*>(am + (b << 6) + (j << 4) + (h << 2));
                    int4 ahi = *reinterpret_cast<const int4*>(am + (b << 6) + (j << 4) + 8 + (h << 2));
                    const float* as = aS + (long)m * 2 * nG;
                    float aLo = as[g], aHi = as[g + 1], sMin = as[nG + g + h];
                    #pragma unroll
                    for (int r = 0; r < RN; r++) {
                        int pLo = 0, pHi = 0;
                        pLo = __dp4a(lo[r][0], alo.x, pLo);
                        pLo = __dp4a(lo[r][1], alo.y, pLo);
                        pLo = __dp4a(lo[r][2], alo.z, pLo);
                        pLo = __dp4a(lo[r][3], alo.w, pLo);
                        pHi = __dp4a(hi[r][0], ahi.x, pHi);
                        pHi = __dp4a(hi[r][1], ahi.y, pHi);
                        pHi = __dp4a(hi[r][2], ahi.z, pHi);
                        pHi = __dp4a(hi[r][3], ahi.w, pHi);
                        float f = facc[r][t];
                        f = __fmaf_rn((float)pLo, __fmul_rn(sLo[r], aLo), f);
                        f = __fmaf_rn((float)pHi, __fmul_rn(sHi[r], aHi), f);
                        f = __fmaf_rn(mn[r], sMin, f);
                        facc[r][t] = f;
                    }
                }
            }
        }
        rowsEpilogue(facc, n0, N, m0, mcnt, lane, (const float*)0, bias, dst, accum);
    }
}

// gemv_q6k_g32_rows: gemv_q6k_g32 over M activation rows (rowsQ6K's lane map and q6kPlanes' layout: lane l on block
// b0 + (l >> 3), half hh = (l >> 2) & 1, elements 8·(l & 3)..+7 of each of the half's four 32-element groups).
__global__ void gemv_q6k_g32_rows(const unsigned int* __restrict__ Wu, const int* __restrict__ A, const float* __restrict__ aS,
                                  const float* __restrict__ bias, int N, int nSB, int M, float* __restrict__ dst, int accum) {
    const unsigned char* W = reinterpret_cast<const unsigned char*>(Wu);
    int lane = threadIdx.x & 31;
    int n0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RN;
    if (n0 >= N) return;
    long T = (long)N * nSB;
    const unsigned char* ql = W;
    const unsigned char* qhp = W + 128 * T;
    const unsigned char* scp = W + 192 * T;
    const unsigned short* dp = reinterpret_cast<const unsigned short*>(W + 208 * T);
    int sub = lane >> 3, k = lane & 7, hh = k >> 2, q = k & 3, l0 = q << 3, is = q >> 1;
    int Kw = nSB * 64, nG = nSB * 8;
    for (int m0 = 0; m0 < M; m0 += MT) {
        int mcnt = min(MT, M - m0);
        float facc[RN][MT];
        #pragma unroll
        for (int r = 0; r < RN; r++)
            #pragma unroll
            for (int t = 0; t < MT; t++) facc[r][t] = 0.f;
        for (int b0 = 0; b0 < nSB; b0 += 4) {
            int b = b0 + sub;
            if (b >= nSB) continue;
            int v[RN][8], c[RN][4];
            float dd[RN];
            #pragma unroll
            for (int r = 0; r < RN; r++) {
                int n = min(n0 + r, N - 1);
                long nb = (long)n * nSB + b;
                const unsigned char* qlb = ql + nb * 128 + (hh << 6) + l0;
                const unsigned char* qhb = qhp + nb * 64 + (hh << 5) + l0;
                const unsigned char* scb = scp + nb * 16 + (hh << 3);
                uint2 qa = *reinterpret_cast<const uint2*>(qlb);
                uint2 qb = *reinterpret_cast<const uint2*>(qlb + 32);
                uint2 qhv = *reinterpret_cast<const uint2*>(qhb);
                uint2 scw = *reinterpret_cast<const uint2*>(scb);
                dd[r] = __half2float(__ushort_as_half(dp[nb]));
                c[r][0] = (int)(signed char)((scw.x >> (is << 3)) & 0xffu);
                c[r][1] = (int)(signed char)((scw.x >> ((is + 2) << 3)) & 0xffu);
                c[r][2] = (int)(signed char)((scw.y >> (is << 3)) & 0xffu);
                c[r][3] = (int)(signed char)((scw.y >> ((is + 2) << 3)) & 0xffu);
                v[r][0] = (int)__vsub4((qa.x & 0x0F0F0F0Fu) | ((qhv.x & 0x03030303u) << 4), 0x20202020u);
                v[r][1] = (int)__vsub4((qa.y & 0x0F0F0F0Fu) | ((qhv.y & 0x03030303u) << 4), 0x20202020u);
                v[r][2] = (int)__vsub4((qb.x & 0x0F0F0F0Fu) | (((qhv.x >> 2) & 0x03030303u) << 4), 0x20202020u);
                v[r][3] = (int)__vsub4((qb.y & 0x0F0F0F0Fu) | (((qhv.y >> 2) & 0x03030303u) << 4), 0x20202020u);
                v[r][4] = (int)__vsub4(((qa.x >> 4) & 0x0F0F0F0Fu) | (((qhv.x >> 4) & 0x03030303u) << 4), 0x20202020u);
                v[r][5] = (int)__vsub4(((qa.y >> 4) & 0x0F0F0F0Fu) | (((qhv.y >> 4) & 0x03030303u) << 4), 0x20202020u);
                v[r][6] = (int)__vsub4(((qb.x >> 4) & 0x0F0F0F0Fu) | (((qhv.x >> 6) & 0x03030303u) << 4), 0x20202020u);
                v[r][7] = (int)__vsub4(((qb.y >> 4) & 0x0F0F0F0Fu) | (((qhv.y >> 6) & 0x03030303u) << 4), 0x20202020u);
            }
            int g = (b << 3) + (hh << 2);
            #pragma unroll
            for (int t = 0; t < MT; t++) {
                if (t < mcnt) {
                    int m = m0 + t;
                    const int* ab = A + (long)m * Kw + (b << 6) + (hh << 5) + (q << 1);
                    int2 a0 = *reinterpret_cast<const int2*>(ab);
                    int2 a1 = *reinterpret_cast<const int2*>(ab + 8);
                    int2 a2 = *reinterpret_cast<const int2*>(ab + 16);
                    int2 a3 = *reinterpret_cast<const int2*>(ab + 24);
                    const float* as = aS + (long)m * 2 * nG;
                    float s0 = as[g], s1 = as[g + 1], s2 = as[g + 2], s3 = as[g + 3];
                    #pragma unroll
                    for (int r = 0; r < RN; r++) {
                        int p0 = __dp4a(v[r][1], a0.y, __dp4a(v[r][0], a0.x, 0));
                        int p1 = __dp4a(v[r][3], a1.y, __dp4a(v[r][2], a1.x, 0));
                        int p2 = __dp4a(v[r][5], a2.y, __dp4a(v[r][4], a2.x, 0));
                        int p3 = __dp4a(v[r][7], a3.y, __dp4a(v[r][6], a3.x, 0));
                        float f = facc[r][t];
                        f = __fmaf_rn((float)(c[r][0] * p0), __fmul_rn(dd[r], s0), f);
                        f = __fmaf_rn((float)(c[r][1] * p1), __fmul_rn(dd[r], s1), f);
                        f = __fmaf_rn((float)(c[r][2] * p2), __fmul_rn(dd[r], s2), f);
                        f = __fmaf_rn((float)(c[r][3] * p3), __fmul_rn(dd[r], s3), f);
                        facc[r][t] = f;
                    }
                }
            }
        }
        rowsEpilogue(facc, n0, N, m0, mcnt, lane, (const float*)0, bias, dst, accum);
    }
}

// gemv_w8a8_g32_rows: gemv_w8a8_g32 over M activation rows (rowW8g32: lane l on words l, l + 32, ...; the per-row weight scale in
// the epilogue).
__global__ void gemv_w8a8_g32_rows(const int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ wScale,
                                   const float* __restrict__ aS, const float* __restrict__ bias,
                                   int N, int Kdiv4, int M, float* __restrict__ dst, int accum) {
    int lane = threadIdx.x & 31;
    int n0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RN;
    if (n0 >= N) return;
    int sStride = 2 * (Kdiv4 >> 3);
    for (int m0 = 0; m0 < M; m0 += MT) {
        int mcnt = min(MT, M - m0);
        float facc[RN][MT];
        #pragma unroll
        for (int r = 0; r < RN; r++)
            #pragma unroll
            for (int t = 0; t < MT; t++) facc[r][t] = 0.f;
        for (int k = lane; k < Kdiv4; k += 32) {
            int w[RN];
            #pragma unroll
            for (int r = 0; r < RN; r++) w[r] = W[(long)min(n0 + r, N - 1) * Kdiv4 + k];
            #pragma unroll
            for (int t = 0; t < MT; t++) {
                if (t < mcnt) {
                    int m = m0 + t;
                    int a = A[(long)m * Kdiv4 + k];
                    float s = aS[(long)m * sStride + (k >> 3)];
                    #pragma unroll
                    for (int r = 0; r < RN; r++) facc[r][t] = __fmaf_rn((float)__dp4a(w[r], a, 0), s, facc[r][t]);
                }
            }
        }
        rowsEpilogue(facc, n0, N, m0, mcnt, lane, wScale, bias, dst, accum);
    }
}


// gemv_q4k_g32_rows_r4m16 is the 16-row tile for a pass of 9 rows and more: a weight block is read once per 16 activation rows.
__global__ void gemv_q4k_g32_rows_r4m16(const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS,
                                        const float* __restrict__ bias, int N, int nSB, int M, float* __restrict__ dst, int accum) {
    q4kRows<4, 16>(W, A, aS, bias, N, nSB, M, dst, accum);
}

// The prefetching shapes, for a speculative verify's 1 to 8 rows: two rows a warp, a tile sized to the pass, and the next
// pass's weights loaded before this pass's arithmetic (q4kRowsPF); pp_r2m4 is the persistent one (q4kRowsPP).
__global__ void gemv_q4k_g32_rows_pf_r2m4(const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS,
                                          const float* __restrict__ bias, int N, int nSB, int M, float* __restrict__ dst, int accum) {
    q4kRowsPF<2, 4>(W, A, aS, bias, N, nSB, M, dst, accum);
}
__global__ void gemv_q4k_g32_rows_pf_r2m8(const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS,
                                          const float* __restrict__ bias, int N, int nSB, int M, float* __restrict__ dst, int accum) {
    q4kRowsPF<2, 8>(W, A, aS, bias, N, nSB, M, dst, accum);
}
__global__ void gemv_q4k_g32_rows_pp_r2m4(const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS,
                                          const float* __restrict__ bias, int N, int nSB, int M, float* __restrict__ dst, int accum) {
    q4kRowsPP<2, 4>(W, A, aS, bias, N, nSB, M, dst, accum);
}
} // extern "C"
