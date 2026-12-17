package kernels

// Qwen4Kernels holds the MSL kernels specific to Qwen4-MoE (qwen4_moe / qwen4_moe_text):
// 4-stream gated residual hyper-connections, configurable sigmoid/SiLU Gated-DeltaNet output
// norm, QSA partial NeoX RoPE, QSA indexer query norm+RoPE, key block compression, group
// scoring, tiled online-softmax block-sparse GQA attention (f16, f32, and int8 KV), and
// PLE signed-sqrt gating + dilated causal depthwise convolution.
const Qwen4Kernels = mslPrelude + KVRowMSL + `
// qwen4_rep_streams: replicate x[0..H-1] across hcCount contiguous streams in hyper[hcCount*H].
kernel void qwen4_rep_streams(device const float* x[[buffer(0)]], device float* hyper[[buffer(1)]],
    constant uint& hcCount[[buffer(2)]], constant uint& H[[buffer(3)]],
    uint i[[thread_position_in_grid]]) {
    if (i >= hcCount * H) return;
    hyper[i] = x[i % H];
}

// qwen4_grouped_rmsnorm_addone: grouped (1+w) RMSNorm over groups contiguous rows of length groupSize.
// Grid = groups * 256, TG = 256. Safe in-place (dst == src).
kernel void qwen4_grouped_rmsnorm_addone(device const float* src[[buffer(0)]], device const float* w[[buffer(1)]],
    device float* dst[[buffer(2)]], constant uint& groups[[buffer(3)]], constant uint& groupSize[[buffer(4)]],
    constant float& eps[[buffer(5)]], uint g[[threadgroup_position_in_grid]],
    uint tid[[thread_index_in_threadgroup]], uint nt[[threads_per_threadgroup]]) {
    if (g >= groups) return;
    threadgroup float red[256];
    uint off = g * groupSize;
    float ss = 0.0f;
    for (uint i = tid; i < groupSize; i += nt) {
        float v = src[off + i];
        ss = fma(v, v, ss);
    }
    red[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint o = nt >> 1u; o > 0u; o >>= 1u) {
        if (tid < o) red[tid] += red[tid + o];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = precise::rsqrt(red[0] / float(groupSize) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < groupSize; i += nt) {
        dst[off + i] = (src[off + i] * inv) * (1.0f + w[off + i]);
    }
}

// qwen4_hc_silu_scale: down[i] = silu(down[i] * invHC).
kernel void qwen4_hc_silu_scale(device float* down[[buffer(0)]], constant uint& N[[buffer(1)]],
    constant float& invHC[[buffer(2)]], uint i[[thread_position_in_grid]]) {
    if (i >= N) return;
    float v = down[i] * invHC;
    down[i] = v / (1.0f + exp(-v));
}

// qwen4_hc_mix_combine: mixed[j] = invHC * sum_{s=0..hcCount-1} sigmoid(up[s*H+j]) * normBuf[s*H+j].
kernel void qwen4_hc_mix_combine(device const float* up[[buffer(0)]], device const float* normBuf[[buffer(1)]],
    device float* mixed[[buffer(2)]], constant uint& hcCount[[buffer(3)]], constant uint& H[[buffer(4)]],
    constant float& invHC[[buffer(5)]], uint j[[thread_position_in_grid]]) {
    if (j >= H) return;
    float acc = 0.0f;
    for (uint s = 0u; s < hcCount; s++) {
        uint idx = s * H + j;
        float g = 1.0f / (1.0f + exp(-up[idx]));
        acc = fma(g, normBuf[idx], acc);
    }
    mixed[j] = acc * invHC;
}

// qwen4_hc_inject_gate: inj[s] = 2 * sigmoid(inj[s] * invHC).
kernel void qwen4_hc_inject_gate(device float* inj[[buffer(0)]], constant uint& hcCount[[buffer(1)]],
    constant float& invHC[[buffer(2)]], uint s[[thread_position_in_grid]]) {
    if (s >= hcCount) return;
    float v = inj[s] * invHC;
    inj[s] = 2.0f / (1.0f + exp(-v));
}

// qwen4_inject_residual: hyper[s*H + j] += subOut[j] * inj[s].
kernel void qwen4_inject_residual(device float* hyper[[buffer(0)]], device const float* subOut[[buffer(1)]],
    device const float* inj[[buffer(2)]], constant uint& hcCount[[buffer(3)]], constant uint& H[[buffer(4)]],
    uint i[[thread_position_in_grid]]) {
    if (i >= hcCount * H) return;
    uint s = i / H;
    uint j = i - s * H;
    hyper[i] = fma(subOut[j], inj[s], hyper[i]);
}

// qwen4_delta_gnorm: Gated DeltaNet output RMSNorm (standard w, not 1+w) with configurable output gate
// activation (useSigmoid != 0 -> sigmoid(z), else silu(z)). Grid = nv * 128, TG = 128.
kernel void qwen4_delta_gnorm(device const float* core[[buffer(0)]], device const float* z[[buffer(1)]],
    device const float* normW[[buffer(2)]], device float* out[[buffer(3)]],
    constant uint& nv[[buffer(4)]], constant uint& hv[[buffer(5)]], constant float& eps[[buffer(6)]],
    constant uint& useSigmoid[[buffer(7)]], uint h[[threadgroup_position_in_grid]],
    uint tid[[thread_index_in_threadgroup]], uint nt[[threads_per_threadgroup]]) {
    if (h >= nv) return;
    threadgroup float red[128];
    uint base = h * hv;
    float ss = 0.0f;
    for (uint i = tid; i < hv; i += nt) {
        float c = core[base + i];
        ss = fma(c, c, ss);
    }
    red[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint o = nt >> 1u; o > 0u; o >>= 1u) {
        if (tid < o) red[tid] += red[tid + o];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = precise::rsqrt(red[0] / float(hv) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < hv; i += nt) {
        float g = (core[base + i] * inv) * normW[i];
        float zv = z[base + i];
        float act = useSigmoid != 0u ? (1.0f / (1.0f + exp(-zv))) : (zv / (1.0f + exp(-zv)));
        out[base + i] = g * act;
    }
}

// qwen4_qsa_rope: applies partial NeoX RoPE (dims [0..2*halfDim)) in place to q[nH*hd] and k[nKV*hd]
// using host-precomputed float64 cosBuf/sinBuf. Grid = (nH + nKV) * 128, TG = 128.
kernel void qwen4_qsa_rope(device float* q[[buffer(0)]], device float* k[[buffer(1)]],
    device const float* cosBuf[[buffer(2)]], device const float* sinBuf[[buffer(3)]],
    constant uint& nH[[buffer(4)]], constant uint& nKV[[buffer(5)]], constant uint& hd[[buffer(6)]],
    constant uint& halfDim[[buffer(7)]], uint b[[threadgroup_position_in_grid]],
    uint tid[[thread_index_in_threadgroup]], uint nt[[threads_per_threadgroup]]) {
    device float* vec;
    if (b < nH) {
        vec = q + b * hd;
    } else if (b < nH + nKV) {
        vec = k + (b - nH) * hd;
    } else {
        return;
    }
    for (uint d = tid; d < halfDim; d += nt) {
        float c = cosBuf[d], s = sinBuf[d];
        float x0 = vec[d], x1 = vec[d + halfDim];
        vec[d] = x0 * c - x1 * s;
        vec[d + halfDim] = fma(x1, c, x0 * s);
    }
}

// qwen4_qsa_iq_norm_rope: per-head (1+w) RMSNorm on iq[idxNH*idxHD] followed by partial NeoX RoPE.
// Grid = idxNH * 128, TG = 128.
kernel void qwen4_qsa_iq_norm_rope(device float* iq[[buffer(0)]], device const float* qNormW[[buffer(1)]],
    device const float* cosBuf[[buffer(2)]], device const float* sinBuf[[buffer(3)]],
    constant uint& idxNH[[buffer(4)]], constant uint& idxHD[[buffer(5)]], constant uint& halfDim[[buffer(6)]],
    constant float& eps[[buffer(7)]], uint h[[threadgroup_position_in_grid]],
    uint tid[[thread_index_in_threadgroup]], uint nt[[threads_per_threadgroup]]) {
    if (h >= idxNH) return;
    threadgroup float red[128];
    device float* qh = iq + h * idxHD;
    float ss = 0.0f;
    for (uint i = tid; i < idxHD; i += nt) {
        float v = qh[i];
        ss = fma(v, v, ss);
    }
    red[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint o = nt >> 1u; o > 0u; o >>= 1u) {
        if (tid < o) red[tid] += red[tid + o];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = precise::rsqrt(red[0] / float(idxHD) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < idxHD; i += nt) {
        qh[i] = (qh[i] * inv) * (1.0f + qNormW[i]);
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (uint d = tid; d < halfDim; d += nt) {
        float c = cosBuf[d], s = sinBuf[d];
        float x0 = qh[d], x1 = qh[d + halfDim];
        qh[d] = x0 * c - x1 * s;
        qh[d + halfDim] = fma(x1, c, x0 * s);
    }
}

// qwen4_qsa_ik_compress: appends ikRaw[idxHD] to idxTail[tailIdx*idxHD]; when doCompress != 0, mean-pools
// cr rows of idxTail, applies (1+w) RMSNorm (kNormW) and partial NeoX RoPE (cosBlock/sinBlock), and writes
// idxCompKeys[blockIdxOut*idxHD]. Grid = 128, TG = 128. Requires idxHD <= 256.
kernel void qwen4_qsa_ik_compress(device const float* ikRaw[[buffer(0)]], device float* idxTail[[buffer(1)]],
    device float* idxCompKeys[[buffer(2)]], device const float* kNormW[[buffer(3)]],
    device const float* cosBlock[[buffer(4)]], device const float* sinBlock[[buffer(5)]],
    constant uint& idxHD[[buffer(6)]], constant uint& halfDim[[buffer(7)]], constant uint& cr[[buffer(8)]],
    constant uint& tailIdx[[buffer(9)]], constant uint& doCompress[[buffer(10)]],
    constant uint& blockIdxOut[[buffer(11)]], constant float& eps[[buffer(12)]],
    uint tid[[thread_index_in_threadgroup]], uint nt[[threads_per_threadgroup]]) {
    threadgroup float red[128];
    threadgroup float comp[256];
    for (uint j = tid; j < idxHD; j += nt) {
        idxTail[tailIdx * idxHD + j] = ikRaw[j];
    }
    if (doCompress == 0u) return;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    float invCR = 1.0f / float(cr);
    float ss = 0.0f;
    for (uint j = tid; j < idxHD; j += nt) {
        float acc = 0.0f;
        for (uint t = 0u; t < cr; t++) {
            acc += idxTail[t * idxHD + j];
        }
        float v = acc * invCR;
        comp[j] = v;
        ss = fma(v, v, ss);
    }
    red[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint o = nt >> 1u; o > 0u; o >>= 1u) {
        if (tid < o) red[tid] += red[tid + o];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = precise::rsqrt(red[0] / float(idxHD) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < idxHD; j += nt) {
        comp[j] = (comp[j] * inv) * (1.0f + kNormW[j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* dst = idxCompKeys + blockIdxOut * idxHD;
    for (uint j = tid; j < idxHD; j += nt) {
        if (j < halfDim) {
            float c = cosBlock[j], s = sinBlock[j];
            float x0 = comp[j], x1 = comp[j + halfDim];
            dst[j] = x0 * c - x1 * s;
            dst[j + halfDim] = fma(x1, c, x0 * s);
        } else if (j >= 2u * halfDim) {
            dst[j] = comp[j];
        }
    }
}

// qwen4_qsa_score_groups: per-group indexer score = invSqrtIdx * sum_{h} max(0, dot(iq[h], idxCompKeys[g])).
kernel void qwen4_qsa_score_groups(device const float* iq[[buffer(0)]], device const float* idxCompKeys[[buffer(1)]],
    device float* scores[[buffer(2)]], constant uint& nGroups[[buffer(3)]], constant uint& idxNH[[buffer(4)]],
    constant uint& idxHD[[buffer(5)]], constant float& invSqrtIdx[[buffer(6)]],
    uint g[[thread_position_in_grid]]) {
    if (g >= nGroups) return;
    device const float* ck = idxCompKeys + g * idxHD;
    float sum = 0.0f;
    for (uint h = 0u; h < idxNH; h++) {
        device const float* qh = iq + h * idxHD;
        float dot = 0.0f;
        for (uint j = 0u; j < idxHD; j++) {
            dot = fma(qh[j], ck[j], dot);
        }
        if (dot > 0.0f) sum += dot;
    }
    scores[g] = sum * invSqrtIdx;
}

// Tiled online-softmax GQA attention over nSel positions (selPos[0..nSel-1] when useSel != 0, else 0..nSel-1)
// with fused sigmoid output gate. Grid = nH * 128, TG = 128. Supports hd <= 512.
#define QWEN4_QSA_ATTEND_BODY(K_TYPE, K_DOT_SCALE, V_LOAD) \
    if (qh >= nH) return; \
    threadgroup float qSh[512]; \
    threadgroup float sc[128]; \
    threadgroup float red[128]; \
    const uint tgs = 128u; \
    uint kvh = qh / (nH / nKV); \
    uint kvDim = nKV * hd; \
    device const float* qp = q + qh * hd; \
    for (uint d = tid; d < hd; d += tgs) qSh[d] = qp[d]; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    uint d0 = tid, d1 = tid + 128u, d2 = tid + 256u, d3 = tid + 384u; \
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f; \
    float m_prev = -3.402823466e38f; \
    float l_prev = 0.0f; \
    for (uint tileBase = 0u; tileBase < nSel; tileBase += tgs) { \
        uint tileEnd = min(tileBase + tgs, nSel); \
        uint tileLen = tileEnd - tileBase; \
        float myScore = -3.402823466e38f; \
        if (tid < tileLen) { \
            uint s = tileBase + tid; \
            uint p = (useSel != 0u) ? selPos[s] : s; \
            uint kRow = kv_row(kt, p); \
            device const K_TYPE* kp = kc + kRow * kvDim + kvh * hd; \
            float dot = 0.0f; \
            for (uint d = 0u; d < hd; d++) dot = fma(qSh[d], float(kp[d]), dot); \
            myScore = (dot * K_DOT_SCALE(kRow)) * scale; \
            sc[tid] = myScore; \
        } \
        red[tid] = myScore; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint st = tgs >> 1u; st > 0u; st >>= 1u) { \
            if (tid < st) red[tid] = max(red[tid], red[tid + st]); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        float m_new = (tileBase == 0u) ? red[0] : max(m_prev, red[0]); \
        float alpha = (tileBase == 0u) ? 0.0f : exp(m_prev - m_new); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        float myP = 0.0f; \
        if (tid < tileLen) { \
            myP = exp(sc[tid] - m_new); \
            sc[tid] = myP; \
        } \
        red[tid] = myP; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint st = tgs >> 1u; st > 0u; st >>= 1u) { \
            if (tid < st) red[tid] += red[tid + st]; \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        l_prev = fma(l_prev, alpha, red[0]); \
        m_prev = m_new; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        acc0 *= alpha; acc1 *= alpha; acc2 *= alpha; acc3 *= alpha; \
        for (uint k = 0u; k < tileLen; k++) { \
            uint s = tileBase + k; \
            uint p = (useSel != 0u) ? selPos[s] : s; \
            uint vRow = kv_row(kt, p); \
            float w = sc[k]; \
            if (d0 < hd) acc0 = fma(w, V_LOAD(vRow, d0), acc0); \
            if (d1 < hd) acc1 = fma(w, V_LOAD(vRow, d1), acc1); \
            if (d2 < hd) acc2 = fma(w, V_LOAD(vRow, d2), acc2); \
            if (d3 < hd) acc3 = fma(w, V_LOAD(vRow, d3), acc3); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    float invL = 1.0f / l_prev; \
    device const float* gp = gate + qh * hd; \
    device float* op = out + qh * hd; \
    if (d0 < hd) { float g = 1.0f / (1.0f + exp(-gp[d0])); op[d0] = (acc0 * invL) * g; } \
    if (d1 < hd) { float g = 1.0f / (1.0f + exp(-gp[d1])); op[d1] = (acc1 * invL) * g; } \
    if (d2 < hd) { float g = 1.0f / (1.0f + exp(-gp[d2])); op[d2] = (acc2 * invL) * g; } \
    if (d3 < hd) { float g = 1.0f / (1.0f + exp(-gp[d3])); op[d3] = (acc3 * invL) * g; }

#define Q4_UNIT_KSCALE(r) 1.0f
#define Q4_PLAIN_VLOAD(r, d) float(vc[(r) * kvDim + kvh * hd + (d)])
kernel void qwen4_qsa_attend_sparse(device const float* q[[buffer(0)]], device const half* kc[[buffer(1)]],
    device const half* vc[[buffer(2)]], device const uint* kt[[buffer(3)]],
    device const uint* selPos[[buffer(4)]], device const float* gate[[buffer(5)]],
    device float* out[[buffer(6)]], constant uint& nH[[buffer(7)]], constant uint& nKV[[buffer(8)]],
    constant uint& hd[[buffer(9)]], constant uint& nSel[[buffer(10)]], constant uint& useSel[[buffer(11)]],
    constant float& scale[[buffer(12)]], uint qh[[threadgroup_position_in_grid]],
    uint tid[[thread_index_in_threadgroup]]) {
    QWEN4_QSA_ATTEND_BODY(half, Q4_UNIT_KSCALE, Q4_PLAIN_VLOAD)
}

kernel void qwen4_qsa_attend_sparse_f32(device const float* q[[buffer(0)]], device const float* kc[[buffer(1)]],
    device const float* vc[[buffer(2)]], device const uint* kt[[buffer(3)]],
    device const uint* selPos[[buffer(4)]], device const float* gate[[buffer(5)]],
    device float* out[[buffer(6)]], constant uint& nH[[buffer(7)]], constant uint& nKV[[buffer(8)]],
    constant uint& hd[[buffer(9)]], constant uint& nSel[[buffer(10)]], constant uint& useSel[[buffer(11)]],
    constant float& scale[[buffer(12)]], uint qh[[threadgroup_position_in_grid]],
    uint tid[[thread_index_in_threadgroup]]) {
    QWEN4_QSA_ATTEND_BODY(float, Q4_UNIT_KSCALE, Q4_PLAIN_VLOAD)
}

#define Q4_I8_KSCALE(r) ks[(r) * nKV + kvh]
#define Q4_I8_VLOAD(r, d) (float(vc[(r) * kvDim + kvh * hd + (d)]) * vs[(r) * nKV + kvh])
kernel void qwen4_qsa_attend_sparse_i8(device const float* q[[buffer(0)]], device const char* kc[[buffer(1)]],
    device const char* vc[[buffer(2)]], device const float* ks[[buffer(3)]], device const float* vs[[buffer(4)]],
    device const uint* kt[[buffer(5)]], device const uint* selPos[[buffer(6)]],
    device const float* gate[[buffer(7)]], device float* out[[buffer(8)]],
    constant uint& nH[[buffer(9)]], constant uint& nKV[[buffer(10)]], constant uint& hd[[buffer(11)]],
    constant uint& nSel[[buffer(12)]], constant uint& useSel[[buffer(13)]], constant float& scale[[buffer(14)]],
    uint qh[[threadgroup_position_in_grid]], uint tid[[thread_index_in_threadgroup]]) {
    QWEN4_QSA_ATTEND_BODY(char, Q4_I8_KSCALE, Q4_I8_VLOAD)
}

// qwen4_ple_gate: per-stream signed-sqrt sigmoid gate on pleKey·pleQuery * invSqrtH, writing pleGated[st*H+j] = sg * pleVal[j].
// Grid = hcCount * 256, TG = 256.
kernel void qwen4_ple_gate(device const float* pleKey[[buffer(0)]], device const float* pleQuery[[buffer(1)]],
    device const float* pleVal[[buffer(2)]], device float* pleGated[[buffer(3)]],
    constant uint& hcCount[[buffer(4)]], constant uint& H[[buffer(5)]], constant float& invSqrtH[[buffer(6)]],
    uint st[[threadgroup_position_in_grid]], uint tid[[thread_index_in_threadgroup]],
    uint nt[[threads_per_threadgroup]]) {
    if (st >= hcCount) return;
    threadgroup float red[256];
    uint off = st * H;
    float dot = 0.0f;
    for (uint j = tid; j < H; j += nt) {
        dot = fma(pleKey[off + j], pleQuery[off + j], dot);
    }
    red[tid] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint o = nt >> 1u; o > 0u; o >>= 1u) {
        if (tid < o) red[tid] += red[tid + o];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float g = red[0] * invSqrtH;
    float signedSqrt = 0.0f;
    if (g != 0.0f) {
        float absG = fabs(g);
        if (absG < 1e-6f) absG = 1e-6f;
        signedSqrt = sqrt(absG);
        if (g < 0.0f) signedSqrt = -signedSqrt;
    }
    float sg = 1.0f / (1.0f + exp(-signedSqrt));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < H; j += nt) {
        pleGated[off + j] = sg * pleVal[j];
    }
}

// qwen4_ple_dilated_conv_add: dilated causal depthwise conv1d over pleGNorm + ring buffer convBuf,
// adds pleGated + silu(conv) into hyper, and writes pleGNorm into ring slot convPos % histLen.
kernel void qwen4_ple_dilated_conv_add(device float* hyper[[buffer(0)]], device const float* pleGated[[buffer(1)]],
    device const float* pleGNorm[[buffer(2)]], device const float* convW[[buffer(3)]],
    device float* convBuf[[buffer(4)]], constant uint& hcDim[[buffer(5)]], constant uint& kSize[[buffer(6)]],
    constant uint& dil[[buffer(7)]], constant uint& histLen[[buffer(8)]], constant uint& convPos[[buffer(9)]],
    uint c[[thread_position_in_grid]]) {
    if (c >= hcDim) return;
    uint wOff = c * kSize;
    float gnc = pleGNorm[c];
    float acc = convW[wOff + kSize - 1u] * gnc;
    for (uint k = 0u; k < kSize - 1u; k++) {
        uint lag = (kSize - 1u - k) * dil;
        if (convPos >= lag) {
            uint ringIdx = (convPos - lag) % histLen;
            acc = fma(convW[wOff + k], convBuf[ringIdx * hcDim + c], acc);
        }
    }
    float act = acc / (1.0f + exp(-acc));
    hyper[c] += pleGated[c] + act;
    if (histLen > 0u) {
        uint slot = convPos % histLen;
        convBuf[slot * hcDim + c] = gnc;
    }
}
`
