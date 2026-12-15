// qwen4.cu — self-contained decode kernels for Qwen4-MoE (model_type qwen4_moe / qwen4_moe_text).
//
// Keeps the audited PTX modules untouched and holds zero per-thread local memory across every entry point:
//   - RoPE cos/sin tables are precomputed in float64 on the host (matching CPU fillRoPECosSin) and passed
//     in device buffers so no kernel calls cosf/sinf.
//   - No variable-indexed per-thread local arrays exist anywhere in this file.
//   - Every float multiply/add/sub/div/sqrt uses explicit IEEE round-to-nearest-even intrinsics
//     (__fmaf_rn / __fmul_rn / __fadd_rn / __fsub_rn / __fdiv_rn / __fsqrt_rn).
//   - Includes kvtype.cuh and kvpage.cuh so build_ptx.sh builds both qwen4.ptx (f32 KV) and qwen4_kv16.ptx (f16 KV).

#include "kvtype.cuh"
#include "kvpage.cuh"

extern "C" {

// qwen4_rep_streams: replicate x[0..H-1] across hcCount contiguous hyper-connection streams in hyper[hcCount*H].
__global__ void qwen4_rep_streams(const float* __restrict__ x, float* __restrict__ hyper, int hcCount, int H) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hcCount * H) return;
    hyper[i] = x[i % H];
}

// qwen4_grouped_rmsnorm_addone: grouped (1+w) RMSNorm over `groups` contiguous rows of length `groupSize`.
// Grid = groups, block = 256. Safe in-place (dst == src).
__global__ void qwen4_grouped_rmsnorm_addone(const float* __restrict__ src, const float* __restrict__ w,
                                             float* __restrict__ dst, int groups, int groupSize, float eps) {
    __shared__ float red[256];
    int g = blockIdx.x;
    if (g >= groups) return;
    int tid = threadIdx.x, nt = blockDim.x;
    int off = g * groupSize;
    float ss = 0.f;
    for (int i = tid; i < groupSize; i += nt) {
        float v = src[off + i];
        ss = __fmaf_rn(v, v, ss);
    }
    red[tid] = ss;
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) {
        if (tid < o) red[tid] = __fadd_rn(red[tid], red[tid + o]);
        __syncthreads();
    }
    float inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(red[0], (float)groupSize), eps)));
    __syncthreads();
    for (int i = tid; i < groupSize; i += nt) {
        float scale = __fadd_rn(1.f, w[off + i]);
        dst[off + i] = __fmul_rn(__fmul_rn(src[off + i], inv), scale);
    }
}

// qwen4_hc_silu_scale: down[i] = silu(down[i] * invHC).
__global__ void qwen4_hc_silu_scale(float* __restrict__ down, int N, float invHC) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float v = __fmul_rn(down[i], invHC);
    down[i] = __fdiv_rn(v, __fadd_rn(1.f, expf(-v)));
}

// qwen4_hc_mix_combine: mixed[j] = invHC * sum_{s=0..hcCount-1} sigmoid(up[s*H+j]) * normBuf[s*H+j].
__global__ void qwen4_hc_mix_combine(const float* __restrict__ up, const float* __restrict__ normBuf,
                                     float* __restrict__ mixed, int hcCount, int H, float invHC) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= H) return;
    float acc = 0.f;
    for (int s = 0; s < hcCount; s++) {
        int idx = s * H + j;
        float g = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-up[idx])));
        acc = __fmaf_rn(g, normBuf[idx], acc);
    }
    mixed[j] = __fmul_rn(acc, invHC);
}

// qwen4_hc_inject_gate: inj[s] = 2 * sigmoid(inj[s] * invHC).
__global__ void qwen4_hc_inject_gate(float* __restrict__ inj, int hcCount, float invHC) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= hcCount) return;
    float v = __fmul_rn(inj[s], invHC);
    inj[s] = __fdiv_rn(2.f, __fadd_rn(1.f, expf(-v)));
}

// qwen4_inject_residual: hyper[s*H + j] += subOut[j] * inj[s].
__global__ void qwen4_inject_residual(float* __restrict__ hyper, const float* __restrict__ subOut,
                                      const float* __restrict__ inj, int hcCount, int H) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hcCount * H) return;
    int s = i / H;
    int j = i - s * H;
    hyper[i] = __fmaf_rn(subOut[j], inj[s], hyper[i]);
}

// qwen4_delta_gnorm: Gated DeltaNet output RMSNorm (standard w, NOT 1+w) with configurable output gate
// activation (useSigmoid != 0 -> sigmoid(z), else silu(z)). Grid = nv, block = 128.
__global__ void qwen4_delta_gnorm(const float* __restrict__ core, const float* __restrict__ z,
                                  const float* __restrict__ normW, float* __restrict__ out,
                                  int nv, int hv, float eps, int useSigmoid) {
    __shared__ float red[128];
    int h = blockIdx.x;
    if (h >= nv) return;
    int tid = threadIdx.x, nt = blockDim.x;
    int base = h * hv;
    float ss = 0.f;
    for (int i = tid; i < hv; i += nt) {
        float c = core[base + i];
        ss = __fmaf_rn(c, c, ss);
    }
    red[tid] = ss;
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) {
        if (tid < o) red[tid] = __fadd_rn(red[tid], red[tid + o]);
        __syncthreads();
    }
    float inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(red[0], (float)hv), eps)));
    __syncthreads();
    for (int i = tid; i < hv; i += nt) {
        float g = __fmul_rn(__fmul_rn(core[base + i], inv), normW[i]);
        float zv = z[base + i];
        float act = useSigmoid ? __fdiv_rn(1.f, __fadd_rn(1.f, expf(-zv)))
                               : __fdiv_rn(zv, __fadd_rn(1.f, expf(-zv)));
        out[base + i] = __fmul_rn(g, act);
    }
}

// qwen4_qsa_rope_kv_store: applies partial NeoX RoPE (dims [0..2*half)) to q[nH*hd] in place and to k[nKV*hd],
// and stores rotated K and raw V into paged KV pools at logical position pos through kvTab.
// Grid = nH + nKV, block = 256. Uses host-precomputed cosBuf/sinBuf (zero local memory).
__global__ void qwen4_qsa_rope_kv_store(float* __restrict__ q, float* __restrict__ k,
                                        const float* __restrict__ v, KV_T* __restrict__ kc,
                                        KV_T* __restrict__ vc, const int* __restrict__ kvTab,
                                        const float* __restrict__ cosBuf, const float* __restrict__ sinBuf,
                                        int nH, int nKV, int hd, int half, int pos) {
    int b = blockIdx.x;
    int tid = threadIdx.x, nt = blockDim.x;
    if (b < nH) {
        float* qh = q + (long)b * hd;
        for (int d = tid; d < half; d += nt) {
            float c = cosBuf[d], s = sinBuf[d];
            float x0 = qh[d], x1 = qh[d + half];
            qh[d] = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
            qh[d + half] = __fmaf_rn(x1, c, __fmul_rn(x0, s));
        }
        return;
    }
    int kvh = b - nH;
    if (kvh >= nKV) return;
    long kvDim = (long)nKV * hd;
    long base = (long)kvh * hd;
    long kvOff = KV_ROW(kvTab, pos) * kvDim + base;
    float* kh = k + base;
    const float* vh = v + base;
    KV_T* kdst = kc + kvOff;
    KV_T* vdst = vc + kvOff;
    for (int d = tid; d < hd; d += nt) {
        if (d < half) {
            float c = cosBuf[d], s = sinBuf[d];
            float x0 = kh[d], x1 = kh[d + half];
            float r0 = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
            float r1 = __fmaf_rn(x1, c, __fmul_rn(x0, s));
            kh[d] = r0;
            kh[d + half] = r1;
            KV_ST(kdst + d, r0);
            KV_ST(kdst + d + half, r1);
            KV_ST(vdst + d, vh[d]);
            KV_ST(vdst + d + half, vh[d + half]);
        } else if (d >= 2 * half) {
            KV_ST(kdst + d, kh[d]);
            KV_ST(vdst + d, vh[d]);
        }
    }
}

// qwen4_qsa_iq_norm_rope: per-head (1+w) RMSNorm on iq[idxNH*idxHD] followed by partial NeoX RoPE using cosBuf/sinBuf.
// Grid = idxNH, block = 128.
__global__ void qwen4_qsa_iq_norm_rope(float* __restrict__ iq, const float* __restrict__ qNormW,
                                       const float* __restrict__ cosBuf, const float* __restrict__ sinBuf,
                                       int idxNH, int idxHD, int half, float eps) {
    __shared__ float red[128];
    int h = blockIdx.x;
    if (h >= idxNH) return;
    int tid = threadIdx.x, nt = blockDim.x;
    float* qh = iq + (long)h * idxHD;
    float ss = 0.f;
    for (int i = tid; i < idxHD; i += nt) {
        float v = qh[i];
        ss = __fmaf_rn(v, v, ss);
    }
    red[tid] = ss;
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) {
        if (tid < o) red[tid] = __fadd_rn(red[tid], red[tid + o]);
        __syncthreads();
    }
    float inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(red[0], (float)idxHD), eps)));
    __syncthreads();
    for (int i = tid; i < idxHD; i += nt) {
        qh[i] = __fmul_rn(__fmul_rn(qh[i], inv), __fadd_rn(1.f, qNormW[i]));
    }
    __syncthreads();
    for (int d = tid; d < half; d += nt) {
        float c = cosBuf[d], s = sinBuf[d];
        float x0 = qh[d], x1 = qh[d + half];
        qh[d] = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
        qh[d + half] = __fmaf_rn(x1, c, __fmul_rn(x0, s));
    }
}

// qwen4_qsa_ik_compress: appends ikRaw[idxHD] to idxTail[tailIdx*idxHD]; when doCompress != 0, mean-pools
// cr rows of idxTail, applies (1+w) RMSNorm (kNormW) and partial NeoX RoPE (cosBlock/sinBlock), and writes
// idxCompKeys[blockIdxOut*idxHD]. Grid = 1, block = 128. Requires idxHD <= 256.
__global__ void qwen4_qsa_ik_compress(const float* __restrict__ ikRaw, float* __restrict__ idxTail,
                                      float* __restrict__ idxCompKeys, const float* __restrict__ kNormW,
                                      const float* __restrict__ cosBlock, const float* __restrict__ sinBlock,
                                      int idxHD, int half, int cr, int tailIdx, int doCompress,
                                      int blockIdxOut, float eps) {
    __shared__ float red[128];
    __shared__ float comp[256];
    int tid = threadIdx.x, nt = blockDim.x;
    for (int j = tid; j < idxHD; j += nt) {
        idxTail[(long)tailIdx * idxHD + j] = ikRaw[j];
    }
    if (!doCompress) return;
    __syncthreads();
    float invCR = __fdiv_rn(1.f, (float)cr);
    float ss = 0.f;
    for (int j = tid; j < idxHD; j += nt) {
        float acc = 0.f;
        for (int t = 0; t < cr; t++) {
            acc = __fadd_rn(acc, idxTail[(long)t * idxHD + j]);
        }
        float v = __fmul_rn(acc, invCR);
        comp[j] = v;
        ss = __fmaf_rn(v, v, ss);
    }
    red[tid] = ss;
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) {
        if (tid < o) red[tid] = __fadd_rn(red[tid], red[tid + o]);
        __syncthreads();
    }
    float inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(red[0], (float)idxHD), eps)));
    __syncthreads();
    for (int j = tid; j < idxHD; j += nt) {
        comp[j] = __fmul_rn(__fmul_rn(comp[j], inv), __fadd_rn(1.f, kNormW[j]));
    }
    __syncthreads();
    float* dst = idxCompKeys + (long)blockIdxOut * idxHD;
    for (int j = tid; j < idxHD; j += nt) {
        if (j < half) {
            float c = cosBlock[j], s = sinBlock[j];
            float x0 = comp[j], x1 = comp[j + half];
            dst[j] = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
            dst[j + half] = __fmaf_rn(x1, c, __fmul_rn(x0, s));
        } else if (j >= 2 * half) {
            dst[j] = comp[j];
        }
    }
}

// qwen4_qsa_score_groups: computes per-group indexer scores[g] = invSqrtIdx * sum_{h=0..idxNH-1} max(0, dot(iq[h], idxCompKeys[g])).
// Grid = ceil(nGroups/256), block = 256.
__global__ void qwen4_qsa_score_groups(const float* __restrict__ iq, const float* __restrict__ idxCompKeys,
                                       float* __restrict__ scores, int nGroups, int idxNH, int idxHD,
                                       float invSqrtIdx) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= nGroups) return;
    const float* ck = idxCompKeys + (long)g * idxHD;
    float sum = 0.f;
    for (int h = 0; h < idxNH; h++) {
        const float* qh = iq + (long)h * idxHD;
        float dot = 0.f;
        for (int j = 0; j < idxHD; j++) {
            dot = __fmaf_rn(qh[j], ck[j], dot);
        }
        if (dot > 0.f) sum = __fadd_rn(sum, dot);
    }
    scores[g] = __fmul_rn(sum, invSqrtIdx);
}

// qwen4_qsa_attend_sparse: tiled online-softmax GQA attention over `nSel` positions (given by selPos[0..nSel-1],
// or contiguous 0..nSel-1 when selPos == nullptr) with fused sigmoid output gate.
// Grid = nH, block = 128. Supports hd <= 512 using 4 scalar registers per thread (zero local memory).
__global__ void qwen4_qsa_attend_sparse(const float* __restrict__ q, const KV_T* __restrict__ kc,
                                        const KV_T* __restrict__ vc, const int* __restrict__ kvTab,
                                        const int* __restrict__ selPos, const float* __restrict__ gate,
                                        float* __restrict__ out, int nH, int nKV, int hd,
                                        int nSel, float scale) {
    __shared__ float qSh[512];
    __shared__ float sc[128];
    __shared__ float red[128];
    int qh = blockIdx.x;
    if (qh >= nH) return;
    int tid = threadIdx.x;
    const int tgs = 128;
    int kvh = qh / (nH / nKV);
    long kvDim = (long)nKV * hd;
    const float* qp = q + (long)qh * hd;
    for (int d = tid; d < hd; d += tgs) {
        qSh[d] = qp[d];
    }
    __syncthreads();

    int d0 = tid, d1 = tid + 128, d2 = tid + 256, d3 = tid + 384;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    float m_prev = -3.402823466e38f;
    float l_prev = 0.f;

    for (int tileBase = 0; tileBase < nSel; tileBase += tgs) {
        int tileEnd = tileBase + tgs;
        if (tileEnd > nSel) tileEnd = nSel;
        int tileLen = tileEnd - tileBase;

        float myScore = -3.402823466e38f;
        if (tid < tileLen) {
            int s = tileBase + tid;
            int p = selPos ? selPos[s] : s;
            const KV_T* kp = kc + KV_ROW(kvTab, p) * kvDim + (long)kvh * hd;
            float dot = 0.f;
            for (int d = 0; d < hd; d++) {
                dot = __fmaf_rn(qSh[d], KV_LD(kp + d), dot);
            }
            myScore = __fmul_rn(dot, scale);
            sc[tid] = myScore;
        }
        red[tid] = myScore;
        __syncthreads();
        for (int st = tgs >> 1; st > 0; st >>= 1) {
            if (tid < st) red[tid] = fmaxf(red[tid], red[tid + st]);
            __syncthreads();
        }
        float m_new = (tileBase == 0) ? red[0] : fmaxf(m_prev, red[0]);
        float alpha = (tileBase == 0) ? 0.f : expf(__fsub_rn(m_prev, m_new));
        __syncthreads();

        float myP = 0.f;
        if (tid < tileLen) {
            myP = expf(__fsub_rn(sc[tid], m_new));
            sc[tid] = myP;
        }
        red[tid] = myP;
        __syncthreads();
        for (int st = tgs >> 1; st > 0; st >>= 1) {
            if (tid < st) red[tid] = __fadd_rn(red[tid], red[tid + st]);
            __syncthreads();
        }
        l_prev = __fmaf_rn(l_prev, alpha, red[0]);
        m_prev = m_new;
        __syncthreads();

        acc0 = __fmul_rn(acc0, alpha);
        acc1 = __fmul_rn(acc1, alpha);
        acc2 = __fmul_rn(acc2, alpha);
        acc3 = __fmul_rn(acc3, alpha);
        for (int k = 0; k < tileLen; k++) {
            int s = tileBase + k;
            int p = selPos ? selPos[s] : s;
            const KV_T* vp = vc + KV_ROW(kvTab, p) * kvDim + (long)kvh * hd;
            float w = sc[k];
            if (d0 < hd) acc0 = __fmaf_rn(w, KV_LD(vp + d0), acc0);
            if (d1 < hd) acc1 = __fmaf_rn(w, KV_LD(vp + d1), acc1);
            if (d2 < hd) acc2 = __fmaf_rn(w, KV_LD(vp + d2), acc2);
            if (d3 < hd) acc3 = __fmaf_rn(w, KV_LD(vp + d3), acc3);
        }
        __syncthreads();
    }

    float invL = __fdiv_rn(1.f, l_prev);
    const float* gp = gate + (long)qh * hd;
    float* op = out + (long)qh * hd;
    if (d0 < hd) {
        float g = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-gp[d0])));
        op[d0] = __fmul_rn(__fmul_rn(acc0, invL), g);
    }
    if (d1 < hd) {
        float g = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-gp[d1])));
        op[d1] = __fmul_rn(__fmul_rn(acc1, invL), g);
    }
    if (d2 < hd) {
        float g = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-gp[d2])));
        op[d2] = __fmul_rn(__fmul_rn(acc2, invL), g);
    }
    if (d3 < hd) {
        float g = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-gp[d3])));
        op[d3] = __fmul_rn(__fmul_rn(acc3, invL), g);
    }
}

// qwen4_ple_gate: per-stream signed-sqrt sigmoid gate on pleKey·pleQuery * invSqrtH, writing pleGated[st*H+j] = sg * pleVal[j].
// Grid = hcCount, block = 256.
__global__ void qwen4_ple_gate(const float* __restrict__ pleKey, const float* __restrict__ pleQuery,
                               const float* __restrict__ pleVal, float* __restrict__ pleGated,
                               int hcCount, int H, float invSqrtH) {
    __shared__ float red[256];
    int st = blockIdx.x;
    if (st >= hcCount) return;
    int tid = threadIdx.x, nt = blockDim.x;
    int off = st * H;
    float dot = 0.f;
    for (int j = tid; j < H; j += nt) {
        dot = __fmaf_rn(pleKey[off + j], pleQuery[off + j], dot);
    }
    red[tid] = dot;
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) {
        if (tid < o) red[tid] = __fadd_rn(red[tid], red[tid + o]);
        __syncthreads();
    }
    float g = __fmul_rn(red[0], invSqrtH);
    float signedSqrt = 0.f;
    if (g != 0.f) {
        float absG = fabsf(g);
        if (absG < 1e-6f) absG = 1e-6f;
        signedSqrt = __fsqrt_rn(absG);
        if (g < 0.f) signedSqrt = -signedSqrt;
    }
    float sg = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-signedSqrt)));
    __syncthreads();
    for (int j = tid; j < H; j += nt) {
        pleGated[off + j] = __fmul_rn(sg, pleVal[j]);
    }
}

// qwen4_ple_dilated_conv_add: dilated causal depthwise conv1d over pleGNorm + ring buffer convBuf,
// adds pleGated + silu(conv) into hyper, and writes pleGNorm into ring slot convPos % histLen.
// Grid = ceil(hcDim / 256), block = 256.
__global__ void qwen4_ple_dilated_conv_add(float* __restrict__ hyper, const float* __restrict__ pleGated,
                                           const float* __restrict__ pleGNorm, const float* __restrict__ convW,
                                           float* __restrict__ convBuf, int hcDim, int kSize, int dil,
                                           int histLen, int convPos) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hcDim) return;
    int wOff = c * kSize;
    float gnc = pleGNorm[c];
    float acc = __fmul_rn(convW[wOff + kSize - 1], gnc);
    for (int k = 0; k < kSize - 1; k++) {
        int lag = (kSize - 1 - k) * dil;
        if (convPos >= lag) {
            int ringIdx = (convPos - lag) % histLen;
            acc = __fmaf_rn(convW[wOff + k], convBuf[(long)ringIdx * hcDim + c], acc);
        }
    }
    float act = __fdiv_rn(acc, __fadd_rn(1.f, expf(-acc)));
    hyper[c] = __fadd_rn(hyper[c], __fadd_rn(pleGated[c], act));
    if (histLen > 0) {
        int slot = convPos % histLen;
        convBuf[(long)slot * hcDim + c] = gnc;
    }
}

// qwen4_w8a8_moe: indexed stacked-expert W8A8 GEMV (rowsPerExpert rows per expert, 4 int8/word, per-row f32 scale).
__global__ void qwen4_w8a8_moe(const int* __restrict__ W, const int* __restrict__ a, const float* __restrict__ wScale,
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

// qwen4_w8a8_moe_wacc: indexed stacked-expert W8A8 GEMV, weight-accumulating into dst[row] += wgt[slot] * result.
__global__ void qwen4_w8a8_moe_wacc(const int* __restrict__ W, const int* __restrict__ a, const float* __restrict__ wScale,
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

} // extern "C"
