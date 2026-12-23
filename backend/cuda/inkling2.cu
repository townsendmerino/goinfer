// inkling2.cu — the Inkling 2 (inkling2, inkling2_loop) decode visit on CUDA, ported kernel for kernel from
// metal/kernels/inkling2_msl.go; the reference is internal/runtime/inkling2 (the CPU numerics). One visit is: depth mixes over
// the attention-residual blocks, the cross-pass message controllers of a looped core, the Q/K/V/rel/sink/gate projections (the
// resident's own W8A8 GEMVs), the L2 clip with log position scale, the K and V short convolutions, a relative-bias attention
// with a per-token sink and a sigmoid output gate over the paged KV cache, the attention output convolution, the block boundary,
// and the SITU MoE. This module holds the steps that are not a GEMV.
//
//   - ink2_unit_rms_rows: x / rms(x) per row, no gain. In place is allowed.
//   - ink2_rep3, ink2_add2: a copy to three rows, and dst = a + b.
//   - ink2_depth_mix:     attention over the completed blocks (one block per query); rep3 also writes query 0's result to rows 1 and 2.
//   - ink2_control:       the cross-pass message controller on one input.
//   - ink2_clip_scale:    per-row (optional per-element scale) then L2 clip, then the full layers' log position scale.
//   - ink2_conv_step:     the causal depthwise short convolution with its residual, one step, window updated in place.
//   - ink2_kv_store:      this position's K and V row through the block table (f32, or f16 in the kv16 twin module).
//   - ink2_attend:        the relative-bias attention over the paged cache, one block per query head.
//   - ink2_situ_quant:    the experts' SITU activation of a gate and up row, quantized to int8 with one scale.
//   - ink2_situ_f32:      the same activation left in f32, for native-block down experts.
//
// Every float multiply and add is an explicit round-to-nearest intrinsic and none is fused unless it is __fmaf_rn: TestKernelFMALint
// holds this file to the rule. The CPU reference works in float64, so the tests compare these kernels to it by tolerance, not bits.
#include "kvtype.cuh"
#include "kvpage.cuh"

extern "C" {

// ink_block_sum reduces v across the block with red[blockDim.x] and returns the total to every thread.
__device__ __forceinline__ float ink_block_sum(float v, float* red) {
    int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) red[tid] = __fadd_rn(red[tid], red[tid + st]);
        __syncthreads();
    }
    float r = red[0];
    __syncthreads();
    return r;
}

// ink_warp_sum reduces v across the 32 lanes of a warp.
__device__ __forceinline__ float ink_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

// unit_rms_rows: grid = rows, block 256.
__global__ void ink2_unit_rms_rows(const float* src, float* dst, int D, float eps) {
    __shared__ float red[256];
    const float* s = src + (long)blockIdx.x * D;
    float* o = dst + (long)blockIdx.x * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss = __fmaf_rn(s[i], s[i], ss);
    float tot = ink_block_sum(ss, red);
    float inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tot, (float)D), eps)));
    for (int i = threadIdx.x; i < D; i += blockDim.x) o[i] = __fmul_rn(s[i], inv);
}

__global__ void ink2_rep3(const float* src, float* dst, int H) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    float v = src[i];
    dst[i] = v;
    dst[H + i] = v;
    dst[2 * H + i] = v;
}

__global__ void ink2_add2(float* dst, const float* a, const float* b, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __fadd_rn(a[i], b[i]);
}

__global__ void ink2_copy(const float* src, float* dst, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = src[i];
}

__global__ void ink2_zero(float* dst, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = 0.f;
}

// depth_mix: grid = queries, block 256. nStates <= 128. out[q] = softmax_j(scale * q·states[j]) · states, and with rep3 != 0 query 0's
// result is also written to rows 1 and 2 (the three attention inputs of a layer with one query).
__global__ void ink2_depth_mix(const float* queries, const float* states, float* out, int H, int nStates, float scale, int rep3) {
    __shared__ float red[256];
    __shared__ float w[128];
    const int q = blockIdx.x;
    const float* qv = queries + (long)q * H;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nWarps = blockDim.x >> 5;
    for (int j = warp; j < nStates; j += nWarps) {
        const float* sv = states + (long)j * H;
        float d = 0.f;
        for (int i = lane; i < H; i += 32) d = __fmaf_rn(qv[i], sv[i], d);
        d = ink_warp_sum(d);
        if (lane == 0) w[j] = __fmul_rn(d, scale);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = w[0];
        for (int j = 1; j < nStates; j++) mx = fmaxf(mx, w[j]);
        float sum = 0.f;
        for (int j = 0; j < nStates; j++) {
            float e = expf(__fsub_rn(w[j], mx));
            w[j] = e;
            sum = __fadd_rn(sum, e);
        }
        red[0] = __fdiv_rn(1.f, sum);
    }
    __syncthreads();
    const float invSum = red[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < nStates; j++) acc = __fmaf_rn(w[j], states[(long)j * H + i], acc);
        float val = __fmul_rn(acc, invSum);
        out[(long)q * H + i] = val;
        if (rep3 != 0 && q == 0) {
            out[H + i] = val;
            out[2 * H + i] = val;
        }
    }
}

// control: one block of 256, rank <= 256. x = (1 - tanh(forget·g)) x + tanh(gain·g) m with g = down·[unitRMS(x); unitRMS(m)].
// down is [rank, 2H], gain and forget [H, rank].
__global__ void ink2_control(float* x, const float* m, const float* down, const float* gain, const float* forget, int H, int rank) {
    __shared__ float redX[256];
    __shared__ float redM[256];
    __shared__ float g[256];
    const int tid = threadIdx.x;
    float sx = 0.f, sm = 0.f;
    for (int i = tid; i < H; i += blockDim.x) {
        sx = __fmaf_rn(x[i], x[i], sx);
        sm = __fmaf_rn(m[i], m[i], sm);
    }
    float tx = ink_block_sum(sx, redX);
    float tm = ink_block_sum(sm, redM);
    const float invX = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tx, (float)H), 1e-6f)));
    const float invM = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tm, (float)H), 1e-6f)));
    const int lane = tid & 31, warp = tid >> 5, nWarps = blockDim.x >> 5;
    for (int r = warp; r < rank; r += nWarps) {
        const float* dr = down + (long)r * (2 * H);
        float acc = 0.f;
        for (int i = lane; i < H; i += 32) {
            acc = __fmaf_rn(dr[i], __fmul_rn(x[i], invX), acc);
            acc = __fmaf_rn(dr[H + i], __fmul_rn(m[i], invM), acc);
        }
        acc = ink_warp_sum(acc);
        if (lane == 0) g[r] = acc;
    }
    __syncthreads();
    for (int i = tid; i < H; i += blockDim.x) {
        const float* gr = gain + (long)i * rank;
        const float* fr = forget + (long)i * rank;
        float gn = 0.f, fg = 0.f;
        for (int r = 0; r < rank; r++) {
            gn = __fmaf_rn(gr[r], g[r], gn);
            fg = __fmaf_rn(fr[r], g[r], fg);
        }
        float f = tanhf(fminf(fmaxf(fg, -15.f), 15.f));
        float a = tanhf(fminf(fmaxf(gn, -15.f), 15.f));
        x[i] = __fmaf_rn(a, m[i], __fmul_rn(__fsub_rn(1.f, f), x[i]));
    }
}


// control_down: grid = rank, block 256. Computes g[r] = down[r, 0..H-1]·unitRMS(x) + down[r, H..2H-1]·unitRMS(m)
// in one coalesced pass per row across all SMs, factoring out invX and invM.
__global__ void ink2_control_down(const float* __restrict__ x, const float* __restrict__ m,
                                  const float* __restrict__ down, float* __restrict__ g, int H) {
    __shared__ float red[4][8];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const float* dr = down + (long)blockIdx.x * (2 * H);
    float sx = 0.f, sm = 0.f, dx = 0.f, dm = 0.f;
    for (int i = tid; i < H; i += 256) {
        float xi = x[i];
        float mi = m[i];
        sx = __fmaf_rn(xi, xi, sx);
        sm = __fmaf_rn(mi, mi, sm);
        dx = __fmaf_rn(dr[i], xi, dx);
        dm = __fmaf_rn(dr[H + i], mi, dm);
    }
    sx = ink_warp_sum(sx);
    sm = ink_warp_sum(sm);
    dx = ink_warp_sum(dx);
    dm = ink_warp_sum(dm);
    if (lane == 0) {
        red[0][warp] = sx;
        red[1][warp] = sm;
        red[2][warp] = dx;
        red[3][warp] = dm;
    }
    __syncthreads();
    if (tid == 0) {
        float tx = 0.f, tm = 0.f, tdx = 0.f, tdm = 0.f;
        for (int w = 0; w < 8; w++) {
            tx = __fadd_rn(tx, red[0][w]);
            tm = __fadd_rn(tm, red[1][w]);
            tdx = __fadd_rn(tdx, red[2][w]);
            tdm = __fadd_rn(tdm, red[3][w]);
        }
        float invX = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tx, (float)H), 1e-6f)));
        float invM = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tm, (float)H), 1e-6f)));
        g[blockIdx.x] = __fmaf_rn(tdx, invX, __fmul_rn(tdm, invM));
    }
}

// control_apply: grid = ceil(H/8), block 256 (one warp per row i of gain[H, rank] and forget[H, rank]).
// Coalesced across rank for every warp. rank <= 256.
__global__ void ink2_control_apply(float* __restrict__ x, const float* __restrict__ m,
                                   const float* __restrict__ gain, const float* __restrict__ forget,
                                   const float* __restrict__ g, int H, int rank) {
    __shared__ float sg[256];
    const int tid = threadIdx.x;
    if (tid < rank) sg[tid] = g[tid];
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int i = blockIdx.x * 8 + warp;
    if (i >= H) return;
    const float* gr = gain + (long)i * rank;
    const float* fr = forget + (long)i * rank;
    float gn = 0.f, fg = 0.f;
    for (int r = lane; r < rank; r += 32) {
        float gv = sg[r];
        gn = __fmaf_rn(gr[r], gv, gn);
        fg = __fmaf_rn(fr[r], gv, fg);
    }
    gn = ink_warp_sum(gn);
    fg = ink_warp_sum(fg);
    if (lane == 0) {
        float f = tanhf(fminf(fmaxf(fg, -15.f), 15.f));
        float a = tanhf(fminf(fmaxf(gn, -15.f), 15.f));
        x[i] = __fmaf_rn(a, m[i], __fmul_rn(__fsub_rn(1.f, f), x[i]));
    }
}


// control_down3: grid = (rank, 3), block 256. Batched twin of ink2_control_down for the 3 attention inputs.
__global__ void ink2_control_down3(const float* __restrict__ in3, const float* __restrict__ msgs3,
                                   const float* __restrict__ down0, const float* __restrict__ down1, const float* __restrict__ down2,
                                   float* __restrict__ g3, int H, int rank) {
    __shared__ float red[4][8];
    const int j = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const float* x = in3 + (long)j * H;
    const float* m = msgs3 + (long)j * H;
    const float* down = (j == 0) ? down0 : ((j == 1) ? down1 : down2);
    const float* dr = down + (long)blockIdx.x * (2 * H);
    float sx = 0.f, sm = 0.f, dx = 0.f, dm = 0.f;
    for (int i = tid; i < H; i += 256) {
        float xi = x[i];
        float mi = m[i];
        sx = __fmaf_rn(xi, xi, sx);
        sm = __fmaf_rn(mi, mi, sm);
        dx = __fmaf_rn(dr[i], xi, dx);
        dm = __fmaf_rn(dr[H + i], mi, dm);
    }
    sx = ink_warp_sum(sx);
    sm = ink_warp_sum(sm);
    dx = ink_warp_sum(dx);
    dm = ink_warp_sum(dm);
    if (lane == 0) {
        red[0][warp] = sx;
        red[1][warp] = sm;
        red[2][warp] = dx;
        red[3][warp] = dm;
    }
    __syncthreads();
    if (tid == 0) {
        float tx = 0.f, tm = 0.f, tdx = 0.f, tdm = 0.f;
        for (int w = 0; w < 8; w++) {
            tx = __fadd_rn(tx, red[0][w]);
            tm = __fadd_rn(tm, red[1][w]);
            tdx = __fadd_rn(tdx, red[2][w]);
            tdm = __fadd_rn(tdm, red[3][w]);
        }
        float invX = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tx, (float)H), 1e-6f)));
        float invM = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tm, (float)H), 1e-6f)));
        g3[(long)j * rank + blockIdx.x] = __fmaf_rn(tdx, invX, __fmul_rn(tdm, invM));
    }
}

// control_apply3: grid = (ceil(H/8), 3), block 256. Batched twin of ink2_control_apply for the 3 attention inputs.
__global__ void ink2_control_apply3(float* __restrict__ in3, const float* __restrict__ msgs3,
                                    const float* __restrict__ gain0, const float* __restrict__ gain1, const float* __restrict__ gain2,
                                    const float* __restrict__ forget0, const float* __restrict__ forget1, const float* __restrict__ forget2,
                                    const float* __restrict__ g3, int H, int rank) {
    __shared__ float sg[256];
    const int j = blockIdx.y;
    const int tid = threadIdx.x;
    if (tid < rank) sg[tid] = g3[(long)j * rank + tid];
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int i = blockIdx.x * 8 + warp;
    if (i >= H) return;
    float* x = in3 + (long)j * H;
    const float* m = msgs3 + (long)j * H;
    const float* gain = (j == 0) ? gain0 : ((j == 1) ? gain1 : gain2);
    const float* forget = (j == 0) ? forget0 : ((j == 1) ? forget1 : forget2);
    const float* gr = gain + (long)i * rank;
    const float* fr = forget + (long)i * rank;
    float gn = 0.f, fg = 0.f;
    for (int r = lane; r < rank; r += 32) {
        float gv = sg[r];
        gn = __fmaf_rn(gr[r], gv, gn);
        fg = __fmaf_rn(fr[r], gv, fg);
    }
    gn = ink_warp_sum(gn);
    fg = ink_warp_sum(fg);
    if (lane == 0) {
        float f = tanhf(fminf(fmaxf(fg, -15.f), 15.f));
        float a = tanhf(fminf(fmaxf(gn, -15.f), 15.f));
        x[i] = __fmaf_rn(a, m[i], __fmul_rn(__fsub_rn(1.f, f), x[i]));
    }
}

// ink2_clip_q_rel: grid = 2*nH, block 32. Blocks 0..nH-1 run clip_scale on q, blocks nH..2*nH-1 on rel.
__global__ void ink2_clip_q_rel(float* __restrict__ q, const float* __restrict__ qClip, int hd, float qkThr,
                                float* __restrict__ rel, const float* __restrict__ relClip, int dRel, float relThr,
                                int nH, int applyTau, int pos, float logFloor, float logAlpha) {
    const int lane = threadIdx.x;
    const bool isRel = (int)blockIdx.x >= nH;
    const int h = isRel ? ((int)blockIdx.x - nH) : (int)blockIdx.x;
    const int d = isRel ? dRel : hd;
    float* row = (isRel ? rel : q) + (long)h * d;
    const float* sc = (isRel ? relClip : qClip) + (long)h * d;
    const float thr = isRel ? relThr : qkThr;
    float ss = 0.f;
    for (int i = lane; i < d; i += 32) {
        float v = __fmul_rn(row[i], sc[i]);
        row[i] = v;
        ss = __fmaf_rn(v, v, ss);
    }
    ss = ink_warp_sum(ss);
    float f = __fdiv_rn(thr, __fadd_rn(__fsqrt_rn(ss), 1e-6f));
    float mul = f < 1.f ? f : 1.f;
    if (applyTau != 0) {
        float r = __fdiv_rn((float)(pos + 1), logFloor);
        if (r >= 1.f) mul = __fmul_rn(mul, __fadd_rn(1.f, __fmul_rn(logAlpha, logf(r))));
    }
    if (mul != 1.f) {
        for (int i = lane; i < d; i += 32) row[i] = __fmul_rn(row[i], mul);
    }
}

// ink2_attn_post: grid = 1, block 256. Fuses conv_step(res) + optional add2(res, x) + unit_rms_rows(res -> stateOut).
__global__ void ink2_attn_post(float* __restrict__ res, const float* __restrict__ x,
                               const float* __restrict__ taps, float* __restrict__ win,
                               float* __restrict__ stateOut, int H, int convK, float invDiv, int addX) {
    __shared__ float red[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    float ss = 0.f;
    for (int c = tid; c < H; c += 256) {
        float in_c = res[c];
        float s = __fmul_rn(taps[c * convK + (convK - 1)], in_c);
        for (int lag = 1; lag < convK; lag++) {
            float p = win[(convK - 1 - lag) * H + c];
            s = __fmaf_rn(taps[c * convK + (convK - 1 - lag)], p, s);
        }
        if (convK > 1) {
            for (int r = 0; r + 1 < convK - 1; r++) win[r * H + c] = win[(r + 1) * H + c];
            win[(convK - 2) * H + c] = in_c;
        }
        float v = __fmul_rn(__fadd_rn(s, in_c), invDiv);
        if (addX != 0) v = __fadd_rn(v, x[c]);
        res[c] = v;
        ss = __fmaf_rn(v, v, ss);
    }
    ss = ink_warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        for (int w = 0; w < 8; w++) tot = __fadd_rn(tot, red[w]);
        red[0] = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tot, (float)H), 1e-6f)));
    }
    __syncthreads();
    const float inv = red[0];
    for (int c = tid; c < H; c += 256) {
        stateOut[c] = __fmul_rn(res[c], inv);
    }
}

// ink2_route: grid = 1, block 128. Parallel sigmoid + bias-selected top-k + normalized moeScale weights for nE <= 256.
// Tie-breaks by lowest expert index, matching moe_route.
__global__ void ink2_route(const float* __restrict__ logits, const float* __restrict__ bias,
                           unsigned int* __restrict__ outIdx, float* __restrict__ outWgt,
                           int nE, int topK, float moeScale) {
    __shared__ float sig[256];
    __shared__ float sel[256];
    __shared__ float wMax[4];
    __shared__ int wIdx[4];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    for (int e = tid; e < nE; e += 128) {
        float sv = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-logits[e])));
        sig[e] = sv;
        sel[e] = __fadd_rn(sv, bias[e]);
    }
    __syncthreads();
    float wsum = 0.f;
    for (int k = 0; k < topK; k++) {
        float bestV = -3.402823466e38f;
        int bestI = nE;
        for (int e = tid; e < nE; e += 128) {
            float v = sel[e];
            if (v > bestV || (v == bestV && e < bestI)) {
                bestV = v;
                bestI = e;
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bestV, o);
            int oi = __shfl_xor_sync(0xffffffffu, bestI, o);
            if (ov > bestV || (ov == bestV && oi < bestI)) {
                bestV = ov;
                bestI = oi;
            }
        }
        if (lane == 0) {
            wMax[warp] = bestV;
            wIdx[warp] = bestI;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = wMax[0];
            int bi = wIdx[0];
            for (int w = 1; w < 4; w++) {
                if (wMax[w] > bv || (wMax[w] == bv && wIdx[w] < bi)) {
                    bv = wMax[w];
                    bi = wIdx[w];
                }
            }
            outIdx[k] = (unsigned int)bi;
            float wv = sig[bi];
            outWgt[k] = wv;
            wsum = __fadd_rn(wsum, wv);
            sel[bi] = -3.402823466e38f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float inv = wsum > 0.f ? __fdiv_rn(moeScale, wsum) : moeScale;
        for (int k = 0; k < topK; k++) outWgt[k] = __fmul_rn(outWgt[k], inv);
    }
}

// ink2_wsum_conv_add: grid = ceil(H/256), block 256. Fuses ink2_wsum + conv_step(ff) + add2(x = res + ff).
__global__ void ink2_wsum_conv_add(const float* __restrict__ moeDown, const float* __restrict__ res,
                                   const float* __restrict__ taps, float* __restrict__ win,
                                   float* __restrict__ xOut, int H, int topK, int convK, float invDiv) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= H) return;
    float in_c = 0.f;
    for (int j = 0; j < topK; j++) in_c = __fadd_rn(in_c, moeDown[(long)j * H + c]);
    float s = __fmul_rn(taps[c * convK + (convK - 1)], in_c);
    for (int lag = 1; lag < convK; lag++) {
        float p = win[(convK - 1 - lag) * H + c];
        s = __fmaf_rn(taps[c * convK + (convK - 1 - lag)], p, s);
    }
    if (convK > 1) {
        for (int r = 0; r + 1 < convK - 1; r++) win[r * H + c] = win[(r + 1) * H + c];
        win[(convK - 2) * H + c] = in_c;
    }
    float ff = __fmul_rn(__fadd_rn(s, in_c), invDiv);
    xOut[c] = __fadd_rn(res[c], ff);
}

// clip_scale: grid = rows, block 32 (one warp a row). x *= scale when hasScale; then the row is scaled down to an L2 norm of thr;
// then with applyTau the log position scale 1 + alpha ln((pos+1)/floor) when (pos+1)/floor >= 1.
__global__ void ink2_clip_scale(float* x, const float* scale, int d, int hasScale, float thr, int applyTau, int pos, float logFloor, float logAlpha) {
    const int lane = threadIdx.x;
    float* row = x + (long)blockIdx.x * d;
    const float* sc = scale + (long)blockIdx.x * d;
    float ss = 0.f;
    for (int i = lane; i < d; i += 32) {
        float v = row[i];
        if (hasScale != 0) v = __fmul_rn(v, sc[i]);
        row[i] = v;
        ss = __fmaf_rn(v, v, ss);
    }
    ss = ink_warp_sum(ss);
    float f = __fdiv_rn(thr, __fadd_rn(__fsqrt_rn(ss), 1e-6f));
    float mul = f < 1.f ? f : 1.f;
    if (applyTau != 0) {
        float r = __fdiv_rn((float)(pos + 1), logFloor);
        if (r >= 1.f) mul = __fmul_rn(mul, __fadd_rn(1.f, __fmul_rn(logAlpha, logf(r))));
    }
    if (mul != 1.f) {
        for (int i = lane; i < d; i += 32) row[i] = __fmul_rn(row[i], mul);
    }
}

// conv_step: thread per channel. taps is [ch, k] with tap k-1 on the current input; win is [(k-1), ch], oldest row first; dyn (when
// hasDyn) is [heads, k], tap lag on the input lag positions back, shared by the hw channels of each head. The output is
// (static + dynamic + x) * invDiv.
__global__ void ink2_conv_step(float* x, const float* taps, const float* dyn, float* win, int ch, int k, int hw, int hasDyn, float invDiv) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float in_c = x[c];
    float s = __fmul_rn(taps[c * k + (k - 1)], in_c);
    int hBase = 0;
    if (hasDyn != 0) {
        hBase = (c / hw) * k;
        s = __fmaf_rn(dyn[hBase], in_c, s);
    }
    for (int lag = 1; lag < k; lag++) {
        float p = win[(k - 1 - lag) * ch + c];
        s = __fmaf_rn(taps[c * k + (k - 1 - lag)], p, s);
        if (hasDyn != 0) s = __fmaf_rn(dyn[hBase + lag], p, s);
    }
    if (k > 1) {
        for (int r = 0; r + 1 < k - 1; r++) win[r * ch + c] = win[(r + 1) * ch + c];
        win[(k - 2) * ch + c] = in_c;
    }
    x[c] = __fmul_rn(__fadd_rn(s, in_c), invDiv);
}

// kv_store: this position's K and V rows through the block table. One thread per element of the kvDim row.
__global__ void ink2_kv_store(const float* k, const float* v, KV_T* kc, KV_T* vc, const int* kvt, int kvDim, int pos) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kvDim) return;
    long row = KV_ROW(kvt, pos);
    KV_ST(kc + row * kvDim + i, k[i]);
    KV_ST(vc + row * kvDim + i, v[i]);
}


// ink2_kv_conv_norm_store: grid = nKV, block 128 (one block per KV head, hd <= 512).
// Fuses conv_step(k) + clip_scale(k, no scale/tau) + conv_step(v) + unit_rms(v) + kv_store(k, v).
__global__ void ink2_kv_conv_norm_store(float* __restrict__ k, float* __restrict__ v,
                                        const float* __restrict__ kConv, const float* __restrict__ vConv,
                                        const float* __restrict__ dk, const float* __restrict__ dv,
                                        float* __restrict__ kWin, float* __restrict__ vWin,
                                        KV_T* __restrict__ kc, KV_T* __restrict__ vc,
                                        const int* __restrict__ kvt,
                                        int kvDim, int hd, int convK, int hasDyn,
                                        float invKVDiv, float qkClip, float eps, int pos) {
    __shared__ float redK[128];
    __shared__ float redV[128];
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int base = h * hd;
    const int hBase = h * convK;
    float kv_local[4];
    float vv_local[4];
    float sk = 0.f, sv = 0.f;
    for (int slot = 0; slot < 4; slot++) {
        int d = tid + slot * 128;
        if (d >= hd) break;
        int c = base + d;
        float in_k = k[c];
        float acc_k = __fmul_rn(kConv[c * convK + (convK - 1)], in_k);
        if (hasDyn != 0) acc_k = __fmaf_rn(dk[hBase], in_k, acc_k);
        for (int lag = 1; lag < convK; lag++) {
            float p = kWin[(convK - 1 - lag) * kvDim + c];
            acc_k = __fmaf_rn(kConv[c * convK + (convK - 1 - lag)], p, acc_k);
            if (hasDyn != 0) acc_k = __fmaf_rn(dk[hBase + lag], p, acc_k);
        }
        if (convK > 1) {
            for (int r = 0; r + 1 < convK - 1; r++) kWin[r * kvDim + c] = kWin[(r + 1) * kvDim + c];
            kWin[(convK - 2) * kvDim + c] = in_k;
        }
        float ok = __fmul_rn(__fadd_rn(acc_k, in_k), invKVDiv);
        kv_local[slot] = ok;
        sk = __fmaf_rn(ok, ok, sk);

        float in_v = v[c];
        float acc_v = __fmul_rn(vConv[c * convK + (convK - 1)], in_v);
        if (hasDyn != 0) acc_v = __fmaf_rn(dv[hBase], in_v, acc_v);
        for (int lag = 1; lag < convK; lag++) {
            float p = vWin[(convK - 1 - lag) * kvDim + c];
            acc_v = __fmaf_rn(vConv[c * convK + (convK - 1 - lag)], p, acc_v);
            if (hasDyn != 0) acc_v = __fmaf_rn(dv[hBase + lag], p, acc_v);
        }
        if (convK > 1) {
            for (int r = 0; r + 1 < convK - 1; r++) vWin[r * kvDim + c] = vWin[(r + 1) * kvDim + c];
            vWin[(convK - 2) * kvDim + c] = in_v;
        }
        float ov = __fmul_rn(__fadd_rn(acc_v, in_v), invKVDiv);
        vv_local[slot] = ov;
        sv = __fmaf_rn(ov, ov, sv);
    }
    float totK = ink_block_sum(sk, redK);
    float totV = ink_block_sum(sv, redV);
    float fk = __fdiv_rn(qkClip, __fadd_rn(__fsqrt_rn(totK), 1e-6f));
    float mulK = fk < 1.f ? fk : 1.f;
    float invV = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(totV, (float)hd), eps)));
    long row = KV_ROW(kvt, pos);
    for (int slot = 0; slot < 4; slot++) {
        int d = tid + slot * 128;
        if (d >= hd) break;
        int c = base + d;
        float ok = mulK != 1.f ? __fmul_rn(kv_local[slot], mulK) : kv_local[slot];
        float ov = __fmul_rn(vv_local[slot], invV);
        KV_ST(kc + row * kvDim + c, ok);
        KV_ST(vc + row * kvDim + c, ov);
    }
}

// attend: grid = nH, block 128. The logit of key s is scale·q·k + rel[h]·relBias[pos-s] inside the extent; sinks[h] is one more logit
// that carries no value; the context is gated by sigmoid(gate). Keys at a backward distance >= window are skipped when window > 0.
// Scores are held in 4096-key tiles with an online softmax, so any context length runs. hd <= 512.
__global__ void ink2_attend(const float* q, const KV_T* kc, const KV_T* vc, const float* rel, const float* relBias, const float* sinks,
                            const float* gate, float* out, int nH, int nKV, int hd, int dRel, int extent, int window, int nKeys, float scale,
                            const int* kvt) {
    __shared__ float sc[4096];
    __shared__ float red[128];
    const int qh = blockIdx.x, tid = threadIdx.x, tgs = blockDim.x;
    const int kvDim = nKV * hd;
    const int kvh = qh / (nH / nKV);
    const int pos = nKeys - 1;
    const int winStart = (window > 0 && nKeys > window) ? (nKeys - window) : 0;
    const float* qr = q + (long)qh * hd;
    const float* rh = rel + (long)qh * dRel;
    float m_prev = sinks[qh];
    float l_prev = 1.f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int tileBase = winStart; tileBase < nKeys; tileBase += 4096) {
        const int tileEnd = min(tileBase + 4096, nKeys);
        const int tileLen = tileEnd - tileBase;
        for (int s = tileBase + tid; s < tileEnd; s += tgs) {
            const KV_T* kp = kc + KV_ROW(kvt, s) * kvDim + (long)kvh * hd;
            float a = 0.f;
            for (int d = 0; d < hd; d++) a = __fmaf_rn(qr[d], KV_LD(kp + d), a);
            float score = __fmul_rn(a, scale);
            int dist = pos - s;
            if (dist < extent) {
                const float* rb = relBias + (long)dist * dRel;
                float b = 0.f;
                for (int r = 0; r < dRel; r++) b = __fmaf_rn(rh[r], rb[r], b);
                score = __fadd_rn(score, b);
            }
            sc[s - tileBase] = score;
        }
        __syncthreads();
        float m_t = -3.402823466e38f;
        for (int s = tid; s < tileLen; s += tgs) m_t = fmaxf(m_t, sc[s]);
        red[tid] = m_t;
        __syncthreads();
        for (int st = tgs >> 1; st > 0; st >>= 1) {
            if (tid < st) red[tid] = fmaxf(red[tid], red[tid + st]);
            __syncthreads();
        }
        const float m_new = fmaxf(m_prev, red[0]);
        const float alpha = expf(__fsub_rn(m_prev, m_new));
        __syncthreads();
        float ls = 0.f;
        for (int s = tid; s < tileLen; s += tgs) {
            float p = expf(__fsub_rn(sc[s], m_new));
            sc[s] = p;
            ls = __fadd_rn(ls, p);
        }
        red[tid] = ls;
        __syncthreads();
        for (int st = tgs >> 1; st > 0; st >>= 1) {
            if (tid < st) red[tid] = __fadd_rn(red[tid], red[tid + st]);
            __syncthreads();
        }
        l_prev = __fmaf_rn(l_prev, alpha, red[0]);
        m_prev = m_new;
        __syncthreads();
        for (int slot = 0; slot < 4; slot++) {
            int d = tid + slot * tgs;
            if (d >= hd) break;
            float av = __fmul_rn(acc[slot], alpha);
            for (int s = tileBase; s < tileEnd; s++) {
                const KV_T* vp = vc + KV_ROW(kvt, s) * kvDim + (long)kvh * hd;
                av = __fmaf_rn(sc[s - tileBase], KV_LD(vp + d), av);
            }
            acc[slot] = av;
        }
        __syncthreads();
    }
    for (int slot = 0; slot < 4; slot++) {
        int d = tid + slot * tgs;
        if (d >= hd) break;
        float g = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-gate[(long)qh * hd + d])));
        out[(long)qh * hd + d] = __fmul_rn(__fdiv_rn(acc[slot], l_prev), g);
    }
}

// situ_quant: one block of 256. s_i = betaG tanh(g/betaG) sigmoid(g) · betaU tanh(u/betaU), quantized to int8 with scale max|s|/127
// (1 for an all-zero row), the way every activation quantizer here rounds: half away from zero.
__device__ __forceinline__ float ink_situ(float gv, float uv, float betaG, float betaU) {
    float a = __fdiv_rn(__fmul_rn(betaG, tanhf(fminf(fmaxf(__fdiv_rn(gv, betaG), -15.f), 15.f))), __fadd_rn(1.f, expf(-gv)));
    return __fmul_rn(__fmul_rn(a, betaU), tanhf(fminf(fmaxf(__fdiv_rn(uv, betaU), -15.f), 15.f)));
}

__global__ void ink2_situ_quant(const float* g, const float* u, signed char* dq, float* ds, int I, float betaG, float betaU) {
    __shared__ float red[256];
    const int tid = threadIdx.x;
    float mx = 0.f;
    for (int i = tid; i < I; i += blockDim.x) mx = fmaxf(mx, fabsf(ink_situ(g[i], u[i], betaG, betaU)));
    red[tid] = mx;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) red[tid] = fmaxf(red[tid], red[tid + st]);
        __syncthreads();
    }
    float sc = __fdiv_rn(red[0], 127.f);
    if (sc == 0.f) sc = 1.f;
    if (tid == 0) ds[0] = sc;
    const float inv = __fdiv_rn(1.f, sc);
    for (int i = tid; i < I; i += blockDim.x) {
        float x = roundf(__fmul_rn(ink_situ(g[i], u[i], betaG, betaU), inv));
        dq[i] = (signed char)(int)fminf(127.f, fmaxf(-127.f, x));
    }
}

// ink2_situ_f32: dst[i] = SITU(g[i], u[i]) in f32, the down projection's activation when its experts are native GGUF blocks
// (native_moe.cu reads f32). dst may be g: each element reads its own g[i] and u[i] before writing.
__global__ void ink2_situ_f32(const float* g, const float* u, float* dst, int I, float betaG, float betaU) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < I) dst[i] = ink_situ(g[i], u[i], betaG, betaU);
}


// ink2_situ_f32_batch: grid = (ceil(I/256), topK), block 256. Reads gate||up at src + j*(2*I) and writes SITU to dst + j*I.
__global__ void ink2_situ_f32_batch(const float* __restrict__ src, float* __restrict__ dst, int I, float betaG, float betaU, unsigned int rankPack) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= I) return;
    int j = (int)((rankPack >> (4 * blockIdx.y)) & 15u);
    const float* g = src + (long)j * (2 * I);
    dst[(long)j * I + i] = ink_situ(g[i], g[I + i], betaG, betaU);
}

// ink2_wsum: grid = ceil(H/256), block 256. dst[i] = sum_{j=0..topK-1} src[j*H + i] in exact j order.
__global__ void ink2_wsum(const float* __restrict__ src, float* __restrict__ dst, int H, int topK) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    float acc = 0.f;
    for (int j = 0; j < topK; j++) acc = __fadd_rn(acc, src[(long)j * H + i]);
    dst[i] = acc;
}

// ink2_w8a8_moe: indexed stacked-expert W8A8 GEMV (rowsPerExpert rows per expert, 4 int8/word, per-row f32 scale).
__global__ void ink2_w8a8_moe(const int* __restrict__ W, const int* __restrict__ a, const float* __restrict__ wScale,
                              const float* __restrict__ aScalePtr, const unsigned int* __restrict__ idx, int slot,
                              int rowsPerExpert, int N, int Kdiv4, float* __restrict__ dst) {
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    long wrow = (long)idx[slot] * rowsPerExpert + row;
    const int* wr = W + wrow * Kdiv4;
    int acc = 0;
    for (int k = lane; k < Kdiv4; k += 32) acc = __dp4a(wr[k], a[k], acc);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) dst[row] = __fmul_rn(__fmul_rn((float)acc, wScale[wrow]), *aScalePtr);
}

// ink2_w8a8_moe_wacc: indexed stacked-expert W8A8 GEMV, weight-accumulating into dst[row] += wgt[slot] * result.
__global__ void ink2_w8a8_moe_wacc(const int* __restrict__ W, const int* __restrict__ a, const float* __restrict__ wScale,
                                   const float* __restrict__ aScalePtr, const unsigned int* __restrict__ idx,
                                   const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kdiv4,
                                   float* __restrict__ dst) {
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    long wrow = (long)idx[slot] * rowsPerExpert + row;
    const int* wr = W + wrow * Kdiv4;
    int acc = 0;
    for (int k = lane; k < Kdiv4; k += 32) acc = __dp4a(wr[k], a[k], acc);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) {
        float val = __fmul_rn(__fmul_rn((float)acc, wScale[wrow]), *aScalePtr);
        dst[row] = __fmaf_rn(wgt[slot], val, dst[row]);
    }
}

// --- Batched prefill kernels (M rows per pass, bit-identical to M sequential decode calls) ---

// ink2_rep3_batched: grid = (ceil(H/256), M), block 256. Copies row m of src[M,H] to all 3 planes of dst[3,M,H].
__global__ void ink2_rep3_batched(const float* __restrict__ src, float* __restrict__ dst, int H, int M) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (i >= H || m >= M) return;
    float v = src[(long)m * H + i];
    long off = (long)m * H + i;
    long plane = (long)M * H;
    dst[off] = v;
    dst[plane + off] = v;
    dst[2 * plane + off] = v;
}

// ink2_depth_mix_batched: grid = (nQ, M), block 256. states is [maxStates, M, H]; out is [outPlanes, M, H].
// With rep3 != 0, query 0's output is replicated to planes 1 and 2 of out[3, M, H].
__global__ void ink2_depth_mix_batched(const float* __restrict__ queries, const float* __restrict__ states,
                                       float* __restrict__ out, int H, int M, int nStates, float scale, int rep3) {
    __shared__ float red[256];
    __shared__ float w[128];
    const int q = blockIdx.x;
    const int m = blockIdx.y;
    const float* qv = queries + (long)q * H;
    const long plane = (long)M * H;
    const long mOff = (long)m * H;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nWarps = blockDim.x >> 5;
    for (int j = warp; j < nStates; j += nWarps) {
        const float* sv = states + (long)j * plane + mOff;
        float d = 0.f;
        for (int i = lane; i < H; i += 32) d = __fmaf_rn(qv[i], sv[i], d);
        d = ink_warp_sum(d);
        if (lane == 0) w[j] = __fmul_rn(d, scale);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = w[0];
        for (int j = 1; j < nStates; j++) mx = fmaxf(mx, w[j]);
        float sum = 0.f;
        for (int j = 0; j < nStates; j++) {
            float e = expf(__fsub_rn(w[j], mx));
            w[j] = e;
            sum = __fadd_rn(sum, e);
        }
        red[0] = __fdiv_rn(1.f, sum);
    }
    __syncthreads();
    const float invSum = red[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < nStates; j++) acc = __fmaf_rn(w[j], states[(long)j * plane + mOff + i], acc);
        float val = __fmul_rn(acc, invSum);
        out[(long)q * plane + mOff + i] = val;
        if (rep3 != 0 && q == 0) {
            out[plane + mOff + i] = val;
            out[2 * plane + mOff + i] = val;
        }
    }
}

// ink2_control_down_batched: grid = (rank, M), block 256. x and m are [M, H], g is [M, rank].
__global__ void ink2_control_down_batched(const float* __restrict__ xAll, const float* __restrict__ mAll,
                                          const float* __restrict__ down, float* __restrict__ gAll,
                                          int H, int rank) {
    __shared__ float red[4][8];
    const int r = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const float* x = xAll + (long)row * H;
    const float* mv = mAll + (long)row * H;
    const float* dr = down + (long)r * (2 * H);
    float sx = 0.f, sm = 0.f, dx = 0.f, dm = 0.f;
    for (int i = tid; i < H; i += 256) {
        float xi = x[i];
        float mi = mv[i];
        sx = __fmaf_rn(xi, xi, sx);
        sm = __fmaf_rn(mi, mi, sm);
        dx = __fmaf_rn(dr[i], xi, dx);
        dm = __fmaf_rn(dr[H + i], mi, dm);
    }
    sx = ink_warp_sum(sx);
    sm = ink_warp_sum(sm);
    dx = ink_warp_sum(dx);
    dm = ink_warp_sum(dm);
    if (lane == 0) {
        red[0][warp] = sx;
        red[1][warp] = sm;
        red[2][warp] = dx;
        red[3][warp] = dm;
    }
    __syncthreads();
    if (tid == 0) {
        float tx = 0.f, tm = 0.f, tdx = 0.f, tdm = 0.f;
        for (int w = 0; w < 8; w++) {
            tx = __fadd_rn(tx, red[0][w]);
            tm = __fadd_rn(tm, red[1][w]);
            tdx = __fadd_rn(tdx, red[2][w]);
            tdm = __fadd_rn(tdm, red[3][w]);
        }
        float invX = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tx, (float)H), 1e-6f)));
        float invM = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tm, (float)H), 1e-6f)));
        gAll[(long)row * rank + r] = __fmaf_rn(tdx, invX, __fmul_rn(tdm, invM));
    }
}

// ink2_control_apply_batched: grid = (ceil(H/8), M), block 256.
__global__ void ink2_control_apply_batched(float* __restrict__ xAll, const float* __restrict__ mAll,
                                           const float* __restrict__ gain, const float* __restrict__ forget,
                                           const float* __restrict__ gAll, int H, int rank) {
    __shared__ float sg[256];
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    if (tid < rank) sg[tid] = gAll[(long)row * rank + tid];
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int i = blockIdx.x * 8 + warp;
    if (i >= H) return;
    float* x = xAll + (long)row * H;
    const float* mv = mAll + (long)row * H;
    const float* gr = gain + (long)i * rank;
    const float* fr = forget + (long)i * rank;
    float gn = 0.f, fg = 0.f;
    for (int r = lane; r < rank; r += 32) {
        float gv = sg[r];
        gn = __fmaf_rn(gr[r], gv, gn);
        fg = __fmaf_rn(fr[r], gv, fg);
    }
    gn = ink_warp_sum(gn);
    fg = ink_warp_sum(fg);
    if (lane == 0) {
        float f = tanhf(fminf(fmaxf(fg, -15.f), 15.f));
        float a = tanhf(fminf(fmaxf(gn, -15.f), 15.f));
        x[i] = __fmaf_rn(a, mv[i], __fmul_rn(__fsub_rn(1.f, f), x[i]));
    }
}

// ink2_control_down3_batched: grid = (rank, 3, M), block 256. in3 and msgs3 are [3, M, H]; g3 is [3, M, rank].
__global__ void ink2_control_down3_batched(const float* __restrict__ in3, const float* __restrict__ msgs3,
                                           const float* __restrict__ down0, const float* __restrict__ down1,
                                           const float* __restrict__ down2, float* __restrict__ g3,
                                           int H, int M, int rank) {
    __shared__ float red[4][8];
    const int j = blockIdx.y;
    const int row = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const long off = ((long)j * M + row) * H;
    const float* x = in3 + off;
    const float* mv = msgs3 + off;
    const float* down = (j == 0) ? down0 : ((j == 1) ? down1 : down2);
    const float* dr = down + (long)blockIdx.x * (2 * H);
    float sx = 0.f, sm = 0.f, dx = 0.f, dm = 0.f;
    for (int i = tid; i < H; i += 256) {
        float xi = x[i];
        float mi = mv[i];
        sx = __fmaf_rn(xi, xi, sx);
        sm = __fmaf_rn(mi, mi, sm);
        dx = __fmaf_rn(dr[i], xi, dx);
        dm = __fmaf_rn(dr[H + i], mi, dm);
    }
    sx = ink_warp_sum(sx);
    sm = ink_warp_sum(sm);
    dx = ink_warp_sum(dx);
    dm = ink_warp_sum(dm);
    if (lane == 0) {
        red[0][warp] = sx;
        red[1][warp] = sm;
        red[2][warp] = dx;
        red[3][warp] = dm;
    }
    __syncthreads();
    if (tid == 0) {
        float tx = 0.f, tm = 0.f, tdx = 0.f, tdm = 0.f;
        for (int w = 0; w < 8; w++) {
            tx = __fadd_rn(tx, red[0][w]);
            tm = __fadd_rn(tm, red[1][w]);
            tdx = __fadd_rn(tdx, red[2][w]);
            tdm = __fadd_rn(tdm, red[3][w]);
        }
        float invX = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tx, (float)H), 1e-6f)));
        float invM = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tm, (float)H), 1e-6f)));
        g3[((long)j * M + row) * rank + blockIdx.x] = __fmaf_rn(tdx, invX, __fmul_rn(tdm, invM));
    }
}

// ink2_control_apply3_batched: grid = (ceil(H/8), 3, M), block 256.
__global__ void ink2_control_apply3_batched(float* __restrict__ in3, const float* __restrict__ msgs3,
                                            const float* __restrict__ gain0, const float* __restrict__ gain1,
                                            const float* __restrict__ gain2, const float* __restrict__ forget0,
                                            const float* __restrict__ forget1, const float* __restrict__ forget2,
                                            const float* __restrict__ g3, int H, int M, int rank) {
    __shared__ float sg[256];
    const int j = blockIdx.y;
    const int row = blockIdx.z;
    const int tid = threadIdx.x;
    if (tid < rank) sg[tid] = g3[((long)j * M + row) * rank + tid];
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int i = blockIdx.x * 8 + warp;
    if (i >= H) return;
    const long off = ((long)j * M + row) * H;
    float* x = in3 + off;
    const float* mv = msgs3 + off;
    const float* gain = (j == 0) ? gain0 : ((j == 1) ? gain1 : gain2);
    const float* forget = (j == 0) ? forget0 : ((j == 1) ? forget1 : forget2);
    const float* gr = gain + (long)i * rank;
    const float* fr = forget + (long)i * rank;
    float gn = 0.f, fg = 0.f;
    for (int r = lane; r < rank; r += 32) {
        float gv = sg[r];
        gn = __fmaf_rn(gr[r], gv, gn);
        fg = __fmaf_rn(fr[r], gv, fg);
    }
    gn = ink_warp_sum(gn);
    fg = ink_warp_sum(fg);
    if (lane == 0) {
        float f = tanhf(fminf(fmaxf(fg, -15.f), 15.f));
        float a = tanhf(fminf(fmaxf(gn, -15.f), 15.f));
        x[i] = __fmaf_rn(a, mv[i], __fmul_rn(__fsub_rn(1.f, f), x[i]));
    }
}

// ink2_clip_q_rel_batched: grid = (2*nH, M), block 32. Supports strided q/rel (stacked qrsg or separate buffers).
__global__ void ink2_clip_q_rel_batched(float* __restrict__ q, int qStride, const float* __restrict__ qClip,
                                        int hd, float qkThr,
                                        float* __restrict__ rel, int relStride, const float* __restrict__ relClip,
                                        int dRel, float relThr,
                                        int nH, int applyTau, int startPos, float logFloor, float logAlpha) {
    const int lane = threadIdx.x;
    const int m = blockIdx.y;
    const int pos = startPos + m;
    const bool isRel = (int)blockIdx.x >= nH;
    const int h = isRel ? ((int)blockIdx.x - nH) : (int)blockIdx.x;
    const int d = isRel ? dRel : hd;
    float* row = (isRel ? (rel + (long)m * relStride) : (q + (long)m * qStride)) + (long)h * d;
    const float* sc = (isRel ? relClip : qClip) + (long)h * d;
    const float thr = isRel ? relThr : qkThr;
    float ss = 0.f;
    for (int i = lane; i < d; i += 32) {
        float v = __fmul_rn(row[i], sc[i]);
        row[i] = v;
        ss = __fmaf_rn(v, v, ss);
    }
    ss = ink_warp_sum(ss);
    float f = __fdiv_rn(thr, __fadd_rn(__fsqrt_rn(ss), 1e-6f));
    float mul = f < 1.f ? f : 1.f;
    if (applyTau != 0) {
        float r = __fdiv_rn((float)(pos + 1), logFloor);
        if (r >= 1.f) mul = __fmul_rn(mul, __fadd_rn(1.f, __fmul_rn(logAlpha, logf(r))));
    }
    if (mul != 1.f) {
        for (int i = lane; i < d; i += 32) row[i] = __fmul_rn(row[i], mul);
    }
}

// ink2_conv_win_update: grid = ceil(ch/256), block 256. Advances rolling conv window win[(convK-1), ch] by M rows
// from src[M, srcStride] (reading elements 0..ch-1 of each row). Supports convK <= 9.
__global__ void ink2_conv_win_update(const float* __restrict__ src, float* __restrict__ win,
                                     int ch, int srcStride, int convK, int M) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch || convK <= 1 || M <= 0) return;
    int W = convK - 1;
    float tmp[8];
    for (int r = 0; r < W; r++) {
        int idx = M - (W - r);
        if (idx >= 0) {
            tmp[r] = src[(long)idx * srcStride + c];
        } else {
            tmp[r] = win[(long)(r + M) * ch + c];
        }
    }
    for (int r = 0; r < W; r++) {
        win[(long)r * ch + c] = tmp[r];
    }
}

// ink2_kv_conv_norm_store_batched: grid = (nKV, M), block 128. Causal depthwise K/V conv over M rows reading pre-chunk
// kWin/vWin without mutating them (ink2_conv_win_update advances them after), L2-clips K, unit-RMS-norms V, and stores
// row m into paged KV at startPos + m.
__global__ void ink2_kv_conv_norm_store_batched(const float* __restrict__ k, int kStride,
                                                const float* __restrict__ v, int vStride,
                                                const float* __restrict__ kConv, const float* __restrict__ vConv,
                                                const float* __restrict__ dk, int dkStride,
                                                const float* __restrict__ dv, int dvStride,
                                                const float* __restrict__ kWin, const float* __restrict__ vWin,
                                                KV_T* __restrict__ kc, KV_T* __restrict__ vc,
                                                const int* __restrict__ kvt,
                                                int kvDim, int hd, int convK, int hasDyn,
                                                float invKVDiv, float qkClip, float eps, int startPos) {
    __shared__ float redK[128];
    __shared__ float redV[128];
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int base = h * hd;
    const int hBase = h * convK;
    const float* dkm = dk + (long)m * dkStride;
    const float* dvm = dv + (long)m * dvStride;
    float kv_local[4];
    float vv_local[4];
    float sk = 0.f, sv = 0.f;
    for (int slot = 0; slot < 4; slot++) {
        int d = tid + slot * 128;
        if (d >= hd) break;
        int c = base + d;
        float in_k = k[(long)m * kStride + c];
        float acc_k = __fmul_rn(kConv[c * convK + (convK - 1)], in_k);
        if (hasDyn != 0) acc_k = __fmaf_rn(dkm[hBase], in_k, acc_k);
        for (int lag = 1; lag < convK; lag++) {
            float p = (m >= lag) ? k[(long)(m - lag) * kStride + c] : kWin[(long)(convK - 1 - (lag - m)) * kvDim + c];
            acc_k = __fmaf_rn(kConv[c * convK + (convK - 1 - lag)], p, acc_k);
            if (hasDyn != 0) acc_k = __fmaf_rn(dkm[hBase + lag], p, acc_k);
        }
        float ok = __fmul_rn(__fadd_rn(acc_k, in_k), invKVDiv);
        kv_local[slot] = ok;
        sk = __fmaf_rn(ok, ok, sk);

        float in_v = v[(long)m * vStride + c];
        float acc_v = __fmul_rn(vConv[c * convK + (convK - 1)], in_v);
        if (hasDyn != 0) acc_v = __fmaf_rn(dvm[hBase], in_v, acc_v);
        for (int lag = 1; lag < convK; lag++) {
            float p = (m >= lag) ? v[(long)(m - lag) * vStride + c] : vWin[(long)(convK - 1 - (lag - m)) * kvDim + c];
            acc_v = __fmaf_rn(vConv[c * convK + (convK - 1 - lag)], p, acc_v);
            if (hasDyn != 0) acc_v = __fmaf_rn(dvm[hBase + lag], p, acc_v);
        }
        float ov = __fmul_rn(__fadd_rn(acc_v, in_v), invKVDiv);
        vv_local[slot] = ov;
        sv = __fmaf_rn(ov, ov, sv);
    }
    float totK = ink_block_sum(sk, redK);
    float totV = ink_block_sum(sv, redV);
    float fk = __fdiv_rn(qkClip, __fadd_rn(__fsqrt_rn(totK), 1e-6f));
    float mulK = fk < 1.f ? fk : 1.f;
    float invV = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(totV, (float)hd), eps)));
    long row = KV_ROW(kvt, startPos + m);
    for (int slot = 0; slot < 4; slot++) {
        int d = tid + slot * 128;
        if (d >= hd) break;
        int c = base + d;
        float ok = mulK != 1.f ? __fmul_rn(kv_local[slot], mulK) : kv_local[slot];
        float ov = __fmul_rn(vv_local[slot], invV);
        KV_ST(kc + row * kvDim + c, ok);
        KV_ST(vc + row * kvDim + c, ov);
    }
}

// ink2_attend_batched: grid = (nH, M), block 128. Causal relative-bias attention for row m at position startPos + m.
__global__ void ink2_attend_batched(const float* __restrict__ q, int qStride,
                                    const KV_T* __restrict__ kc, const KV_T* __restrict__ vc,
                                    const float* __restrict__ rel, int relStride,
                                    const float* __restrict__ relBias,
                                    const float* __restrict__ sinks, int sinkStride,
                                    const float* __restrict__ gate, int gateStride,
                                    float* __restrict__ out,
                                    int nH, int nKV, int hd, int dRel, int extent, int window,
                                    int startPos, float scale, const int* __restrict__ kvt) {
    __shared__ float sc[4096];
    __shared__ float red[128];
    const int qh = blockIdx.x, m = blockIdx.y, tid = threadIdx.x, tgs = blockDim.x;
    const int kvDim = nKV * hd;
    const int qDim = nH * hd;
    const int kvh = qh / (nH / nKV);
    const int pos = startPos + m;
    const int nKeys = pos + 1;
    const int winStart = (window > 0 && nKeys > window) ? (nKeys - window) : 0;
    const float* qr = q + (long)m * qStride + (long)qh * hd;
    const float* rh = rel + (long)m * relStride + (long)qh * dRel;
    const float* gr = gate + (long)m * gateStride + (long)qh * hd;
    float* outr = out + (long)m * qDim + (long)qh * hd;
    float m_prev = sinks[(long)m * sinkStride + qh];
    float l_prev = 1.f;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int tileBase = winStart; tileBase < nKeys; tileBase += 4096) {
        const int tileEnd = min(tileBase + 4096, nKeys);
        const int tileLen = tileEnd - tileBase;
        for (int s = tileBase + tid; s < tileEnd; s += tgs) {
            const KV_T* kp = kc + KV_ROW(kvt, s) * kvDim + (long)kvh * hd;
            float a = 0.f;
            for (int d = 0; d < hd; d++) a = __fmaf_rn(qr[d], KV_LD(kp + d), a);
            float score = __fmul_rn(a, scale);
            int dist = pos - s;
            if (dist < extent) {
                const float* rb = relBias + (long)dist * dRel;
                float b = 0.f;
                for (int r = 0; r < dRel; r++) b = __fmaf_rn(rh[r], rb[r], b);
                score = __fadd_rn(score, b);
            }
            sc[s - tileBase] = score;
        }
        __syncthreads();
        float m_t = -3.402823466e38f;
        for (int s = tid; s < tileLen; s += tgs) m_t = fmaxf(m_t, sc[s]);
        red[tid] = m_t;
        __syncthreads();
        for (int st = tgs >> 1; st > 0; st >>= 1) {
            if (tid < st) red[tid] = fmaxf(red[tid], red[tid + st]);
            __syncthreads();
        }
        const float m_new = fmaxf(m_prev, red[0]);
        const float alpha = expf(__fsub_rn(m_prev, m_new));
        __syncthreads();
        float ls = 0.f;
        for (int s = tid; s < tileLen; s += tgs) {
            float p = expf(__fsub_rn(sc[s], m_new));
            sc[s] = p;
            ls = __fadd_rn(ls, p);
        }
        red[tid] = ls;
        __syncthreads();
        for (int st = tgs >> 1; st > 0; st >>= 1) {
            if (tid < st) red[tid] = __fadd_rn(red[tid], red[tid + st]);
            __syncthreads();
        }
        l_prev = __fmaf_rn(l_prev, alpha, red[0]);
        m_prev = m_new;
        __syncthreads();
        for (int slot = 0; slot < 4; slot++) {
            int d = tid + slot * tgs;
            if (d >= hd) break;
            float av = __fmul_rn(acc[slot], alpha);
            for (int s = tileBase; s < tileEnd; s++) {
                const KV_T* vp = vc + KV_ROW(kvt, s) * kvDim + (long)kvh * hd;
                av = __fmaf_rn(sc[s - tileBase], KV_LD(vp + d), av);
            }
            acc[slot] = av;
        }
        __syncthreads();
    }
    for (int slot = 0; slot < 4; slot++) {
        int d = tid + slot * tgs;
        if (d >= hd) break;
        float g = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-gr[d])));
        outr[d] = __fmul_rn(__fdiv_rn(acc[slot], l_prev), g);
    }
}

// ink2_attn_post_batched: grid = M, block 256. Reads pre-conv resIn[M,H] + pre-chunk win, writes post-conv (+ optional x)
// into resOut[M,H] and unit-RMS into stateOut[M,H] (without mutating resIn or win).
__global__ void ink2_attn_post_batched(const float* __restrict__ resIn, const float* __restrict__ x,
                                       const float* __restrict__ taps, const float* __restrict__ win,
                                       float* __restrict__ resOut, float* __restrict__ stateOut,
                                       int H, int convK, float invDiv, int addX) {
    __shared__ float red[8];
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const float* xm = x + (long)m * H;
    float* om = resOut + (long)m * H;
    float* sm = stateOut + (long)m * H;
    float ss = 0.f;
    for (int c = tid; c < H; c += 256) {
        float in_c = resIn[(long)m * H + c];
        float s = __fmul_rn(taps[c * convK + (convK - 1)], in_c);
        for (int lag = 1; lag < convK; lag++) {
            float p = (m >= lag) ? resIn[(long)(m - lag) * H + c] : win[(long)(convK - 1 - (lag - m)) * H + c];
            s = __fmaf_rn(taps[c * convK + (convK - 1 - lag)], p, s);
        }
        float v = __fmul_rn(__fadd_rn(s, in_c), invDiv);
        if (addX != 0) v = __fadd_rn(v, xm[c]);
        om[c] = v;
        ss = __fmaf_rn(v, v, ss);
    }
    ss = ink_warp_sum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        for (int w = 0; w < 8; w++) tot = __fadd_rn(tot, red[w]);
        red[0] = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tot, (float)H), 1e-6f)));
    }
    __syncthreads();
    const float inv = red[0];
    for (int c = tid; c < H; c += 256) {
        sm[c] = __fmul_rn(om[c], inv);
    }
}

// ink2_router_batched: grid = (nE, M), block 256. Exact f32 dot of routerW[e] with x[m] matching gemv_f32_f32.
__global__ void ink2_router_batched(const float* __restrict__ W, const float* __restrict__ x,
                                    int nE, int H, float* __restrict__ out) {
    __shared__ float red[256];
    const int e = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const float* wr = W + (long)e * H;
    const float* xr = x + (long)m * H;
    float s = 0.f;
    for (int k = tid; k < H; k += 256) s = __fmaf_rn(wr[k], xr[k], s);
    float tot = ink_block_sum(s, red);
    if (tid == 0) out[(long)m * nE + e] = tot;
}

// ink2_route_batched: grid = M, block 128. Parallel sigmoid + bias-selected top-k + normalized moeScale weights per row (nE <= 256).
__global__ void ink2_route_batched(const float* __restrict__ logits, const float* __restrict__ bias,
                                   unsigned int* __restrict__ outIdx, float* __restrict__ outWgt,
                                   int nE, int topK, float moeScale) {
    __shared__ float sig[256];
    __shared__ float sel[256];
    __shared__ float wMax[4];
    __shared__ int wIdx[4];
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const float* lr = logits + (long)m * nE;
    unsigned int* ir = outIdx + (long)m * topK;
    float* wr = outWgt + (long)m * topK;
    for (int e = tid; e < nE; e += 128) {
        float sv = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-lr[e])));
        sig[e] = sv;
        sel[e] = __fadd_rn(sv, bias[e]);
    }
    __syncthreads();
    float wsum = 0.f;
    for (int k = 0; k < topK; k++) {
        float bestV = -3.402823466e38f;
        int bestI = nE;
        for (int e = tid; e < nE; e += 128) {
            float v = sel[e];
            if (v > bestV || (v == bestV && e < bestI)) {
                bestV = v;
                bestI = e;
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bestV, o);
            int oi = __shfl_xor_sync(0xffffffffu, bestI, o);
            if (ov > bestV || (ov == bestV && oi < bestI)) {
                bestV = ov;
                bestI = oi;
            }
        }
        if (lane == 0) {
            wMax[warp] = bestV;
            wIdx[warp] = bestI;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = wMax[0];
            int bi = wIdx[0];
            for (int w = 1; w < 4; w++) {
                if (wMax[w] > bv || (wMax[w] == bv && wIdx[w] < bi)) {
                    bv = wMax[w];
                    bi = wIdx[w];
                }
            }
            ir[k] = (unsigned int)bi;
            float wv = sig[bi];
            wr[k] = wv;
            wsum = __fadd_rn(wsum, wv);
            sel[bi] = -3.402823466e38f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float inv = wsum > 0.f ? __fdiv_rn(moeScale, wsum) : moeScale;
        for (int k = 0; k < topK; k++) wr[k] = __fmul_rn(wr[k], inv);
    }
}

// ink2_situ_f32_rows: grid = (ceil(I/256), nPairs), block 256. Reads gate||up at src + p*(2*I), writes SITU to dst + p*I.
__global__ void ink2_situ_f32_rows(const float* __restrict__ src, float* __restrict__ dst,
                                   int I, float betaG, float betaU, int nPairs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int p = blockIdx.y;
    if (i >= I || p >= nPairs) return;
    const float* g = src + (long)p * (2 * I);
    dst[(long)p * I + i] = ink_situ(g[i], g[I + i], betaG, betaU);
}

// ink2_situ_quant_rows: grid = nPairs, block 256. Quantizes SITU(gate, up) per row for int4/int8 down experts.
__global__ void ink2_situ_quant_rows(const float* __restrict__ src, signed char* __restrict__ dq,
                                     float* __restrict__ ds, int I, float betaG, float betaU) {
    __shared__ float red[256];
    const int p = blockIdx.x;
    const int tid = threadIdx.x;
    const float* g = src + (long)p * (2 * I);
    const float* u = g + I;
    signed char* out = dq + (long)p * I;
    float mx = 0.f;
    for (int i = tid; i < I; i += blockDim.x) mx = fmaxf(mx, fabsf(ink_situ(g[i], u[i], betaG, betaU)));
    red[tid] = mx;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) red[tid] = fmaxf(red[tid], red[tid + st]);
        __syncthreads();
    }
    float sc = __fdiv_rn(red[0], 127.f);
    if (sc == 0.f) sc = 1.f;
    if (tid == 0) ds[p] = sc;
    const float inv = __fdiv_rn(1.f, sc);
    for (int i = tid; i < I; i += blockDim.x) {
        float x = roundf(__fmul_rn(ink_situ(g[i], u[i], betaG, betaU), inv));
        out[i] = (signed char)(int)fminf(127.f, fmaxf(-127.f, x));
    }
}

// ink2_wsum_batched: grid = (ceil(H/256), M), block 256. Sums moeDown[topK, M, H] over rank j in exact order into ff[M, H].
__global__ void ink2_wsum_batched(const float* __restrict__ moeDown, float* __restrict__ ff,
                                  int H, int M, int topK) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (c >= H || m >= M) return;
    float acc = 0.f;
    for (int j = 0; j < topK; j++) acc = __fadd_rn(acc, moeDown[((long)j * M + m) * H + c]);
    ff[(long)m * H + c] = acc;
}

// ink2_wsum_wgt_batched: grid = (ceil(H/256), M), block 256. Weighted rank-order sum for unweighted int4/int8 down outputs.
__global__ void ink2_wsum_wgt_batched(const float* __restrict__ moeDown, const float* __restrict__ wgt,
                                      float* __restrict__ ff, int H, int M, int topK) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (c >= H || m >= M) return;
    float acc = 0.f;
    for (int j = 0; j < topK; j++) {
        acc = __fmaf_rn(wgt[(long)m * topK + j], moeDown[((long)j * M + m) * H + c], acc);
    }
    ff[(long)m * H + c] = acc;
}

// ink2_conv_add_batched: grid = (ceil(H/256), M), block 256. Causal ffConv over pre-conv ff[M,H] + win, then xOut = res + ff_conv.
__global__ void ink2_conv_add_batched(const float* __restrict__ ffIn, const float* __restrict__ res,
                                      const float* __restrict__ taps, const float* __restrict__ win,
                                      float* __restrict__ xOut, int H, int M, int convK, float invDiv) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (c >= H || m >= M) return;
    float in_c = ffIn[(long)m * H + c];
    float s = __fmul_rn(taps[c * convK + (convK - 1)], in_c);
    for (int lag = 1; lag < convK; lag++) {
        float p = (m >= lag) ? ffIn[(long)(m - lag) * H + c] : win[(long)(convK - 1 - (lag - m)) * H + c];
        s = __fmaf_rn(taps[c * convK + (convK - 1 - lag)], p, s);
    }
    float ff = __fmul_rn(__fadd_rn(s, in_c), invDiv);
    xOut[(long)m * H + c] = __fadd_rn(res[(long)m * H + c], ff);
}

// ink2_w8a8_moe_rows: grid = (ceil(N/8), nPairs), block 256. Multi-pair indexed W8A8 expert GEMV for one expert at slotIdx[0].
__global__ void ink2_w8a8_moe_rows(const int* __restrict__ W, const int* __restrict__ a, const float* __restrict__ wScale,
                                   const float* __restrict__ aScale, const unsigned int* __restrict__ slotIdx,
                                   int rowsPerExpert, int N, int Kdiv4,
                                   const unsigned int* __restrict__ aIdx, const unsigned int* __restrict__ dIdx,
                                   int nPairs, float* __restrict__ dst) {
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x / 32);
    int p = blockIdx.y;
    int lane = threadIdx.x & 31;
    if (row >= N || p >= nPairs) return;
    long arow = aIdx ? (long)aIdx[p] : (long)p;
    long drow = dIdx ? (long)dIdx[p] : (long)p;
    long wrow = (long)slotIdx[0] * rowsPerExpert + row;
    const int* wr = W + wrow * Kdiv4;
    const int* ar = a + arow * Kdiv4;
    int acc = 0;
    for (int k = lane; k < Kdiv4; k += 32) acc = __dp4a(wr[k], ar[k], acc);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) dst[drow * N + row] = __fmul_rn(__fmul_rn((float)acc, wScale[wrow]), aScale[arow]);
}

}  // extern "C"
