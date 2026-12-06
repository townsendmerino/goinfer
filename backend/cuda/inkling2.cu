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
    for (int j = 0; j < nStates; j++) {
        const float* sv = states + (long)j * H;
        float d = 0.f;
        for (int i = threadIdx.x; i < H; i += blockDim.x) d = __fmaf_rn(qv[i], sv[i], d);
        float tot = ink_block_sum(d, red);
        if (threadIdx.x == 0) w[j] = __fmul_rn(tot, scale);
        __syncthreads();
    }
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

}  // extern "C"
