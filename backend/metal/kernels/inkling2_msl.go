package kernels

// Inkling2Kernels holds the MSL kernels specific to Inkling 2 (inkling2, inkling2_loop):
// unit-RMS normalization, attention-residual depth mixing, cross-pass message controllers,
// per-head L2 clipping and log position scaling, causal short convolutions, relative-bias
// attention with per-token sinks and sigmoid output gate (f16, f32 and int8 KV variants),
// SITU expert activation with int8 quantization, and narrow-K W4A8 expert down-projection.
const Inkling2Kernels = mslPrelude + KVRowMSL + `
kernel void ink2_unit_rms_rows(device const float* src[[buffer(0)]], device float* dst[[buffer(1)]],
    constant uint& D[[buffer(2)]], constant float& eps[[buffer(3)]],
    uint row[[threadgroup_position_in_grid]], uint tid[[thread_index_in_threadgroup]],
    uint tgs[[threads_per_threadgroup]]) {
    threadgroup float red[256];
    uint base = row * D;
    float ss = 0.0f;
    for (uint i = tid; i < D; i += tgs) {
        float v = src[base + i];
        ss += v * v;
    }
    red[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tgs / 2u; s > 0u; s >>= 1u) {
        if (tid < s) red[tid] += red[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = precise::rsqrt(red[0] / float(D) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < D; i += tgs) {
        dst[base + i] = src[base + i] * inv;
    }
}

kernel void ink2_rep3(device const float* src[[buffer(0)]], device float* dst[[buffer(1)]],
    constant uint& H[[buffer(2)]], uint i[[thread_position_in_grid]]) {
    if (i >= H) return;
    float v = src[i];
    dst[i] = v;
    dst[H + i] = v;
    dst[2u * H + i] = v;
}

kernel void ink2_add2(device float* dst[[buffer(0)]], device const float* a[[buffer(1)]],
    device const float* b[[buffer(2)]], constant uint& N[[buffer(3)]],
    uint i[[thread_position_in_grid]]) {
    if (i < N) dst[i] = a[i] + b[i];
}

kernel void ink2_depth_mix(device const float* queries[[buffer(0)]], device const float* states[[buffer(1)]],
    device float* out[[buffer(2)]], constant uint& H[[buffer(3)]], constant uint& nStates[[buffer(4)]],
    constant float& scale[[buffer(5)]], constant uint& rep3[[buffer(6)]],
    uint q[[threadgroup_position_in_grid]], uint tid[[thread_index_in_threadgroup]],
    uint tgs[[threads_per_threadgroup]]) {
    threadgroup float red[256];
    threadgroup float w[128];
    device const float* qv = queries + q * H;
    for (uint j = 0u; j < nStates; j++) {
        device const float* sv = states + j * H;
        float d = 0.0f;
        for (uint i = tid; i < H; i += tgs) d += qv[i] * sv[i];
        red[tid] = d;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tgs / 2u; s > 0u; s >>= 1u) {
            if (tid < s) red[tid] += red[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) w[j] = red[0] * scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float mx = w[0];
        for (uint j = 1u; j < nStates; j++) mx = max(mx, w[j]);
        float sum = 0.0f;
        for (uint j = 0u; j < nStates; j++) {
            float e = exp(w[j] - mx);
            w[j] = e;
            sum += e;
        }
        red[0] = 1.0f / sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invSum = red[0];
    for (uint i = tid; i < H; i += tgs) {
        float acc = 0.0f;
        for (uint j = 0u; j < nStates; j++) acc += w[j] * states[j * H + i];
        float val = acc * invSum;
        out[q * H + i] = val;
        if (rep3 != 0u && q == 0u) {
            out[H + i] = val;
            out[2u * H + i] = val;
        }
    }
}

kernel void ink2_control(device float* x[[buffer(0)]], device const float* m[[buffer(1)]],
    device const float* down[[buffer(2)]], device const float* gain[[buffer(3)]],
    device const float* forget[[buffer(4)]], constant uint& H[[buffer(5)]], constant uint& rank[[buffer(6)]],
    uint tid[[thread_index_in_threadgroup]], uint tgs[[threads_per_threadgroup]]) {
    threadgroup float redX[256];
    threadgroup float redM[256];
    threadgroup float g[256];
    float sx = 0.0f, sm = 0.0f;
    for (uint i = tid; i < H; i += tgs) {
        float xv = x[i], mv = m[i];
        sx += xv * xv;
        sm += mv * mv;
    }
    redX[tid] = sx;
    redM[tid] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tgs / 2u; s > 0u; s >>= 1u) {
        if (tid < s) {
            redX[tid] += redX[tid + s];
            redM[tid] += redM[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float invX = precise::rsqrt(redX[0] / float(H) + 1e-6f);
    float invM = precise::rsqrt(redM[0] / float(H) + 1e-6f);
    uint sgid = tid >> 5u, lane = tid & 31u, nsg = tgs >> 5u;
    for (uint r = sgid; r < rank; r += nsg) {
        device const float* dr = down + r * (2u * H);
        float acc = 0.0f;
        for (uint i = lane; i < H; i += 32u) {
            acc += dr[i] * (x[i] * invX) + dr[H + i] * (m[i] * invM);
        }
        acc = simd_sum(acc);
        if (lane == 0u) g[r] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < H; i += tgs) {
        device const float* gr = gain + i * rank;
        device const float* fr = forget + i * rank;
        float gn = 0.0f, fg = 0.0f;
        for (uint r = 0u; r < rank; r++) {
            float gv = g[r];
            gn += gr[r] * gv;
            fg += fr[r] * gv;
        }
        float f = precise::tanh(clamp(fg, -15.0f, 15.0f));
        float a = precise::tanh(clamp(gn, -15.0f, 15.0f));
        x[i] = (1.0f - f) * x[i] + a * m[i];
    }
}

kernel void ink2_clip_scale(device float* x[[buffer(0)]], device const float* scale[[buffer(1)]],
    constant uint& d[[buffer(2)]], constant uint& hasScale[[buffer(3)]], constant float& thr[[buffer(4)]],
    constant uint& applyTau[[buffer(5)]], constant uint& pos[[buffer(6)]],
    constant float& logFloor[[buffer(7)]], constant float& logAlpha[[buffer(8)]],
    uint row[[threadgroup_position_in_grid]], uint lane[[thread_index_in_threadgroup]]) {
    uint base = row * d;
    float ss = 0.0f;
    for (uint i = lane; i < d; i += 32u) {
        float v = x[base + i];
        if (hasScale != 0u) v *= scale[base + i];
        x[base + i] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    float f = thr / (sqrt(ss) + 1e-6f);
    float mul = (f < 1.0f) ? f : 1.0f;
    if (applyTau != 0u) {
        float r = float(pos + 1u) / logFloor;
        if (r >= 1.0f) mul *= (1.0f + logAlpha * log(r));
    }
    if (mul != 1.0f) {
        for (uint i = lane; i < d; i += 32u) x[base + i] *= mul;
    }
}

kernel void ink2_conv_step(device float* x[[buffer(0)]], device const float* taps[[buffer(1)]],
    device const float* dyn[[buffer(2)]], device float* win[[buffer(3)]],
    constant uint& ch[[buffer(4)]], constant uint& k[[buffer(5)]], constant uint& hw[[buffer(6)]],
    constant uint& hasDyn[[buffer(7)]], constant float& invDiv[[buffer(8)]],
    uint c[[thread_position_in_grid]]) {
    if (c >= ch) return;
    float in_c = x[c];
    float s = taps[c * k + (k - 1u)] * in_c;
    uint hBase = 0u;
    if (hasDyn != 0u) {
        hBase = (c / hw) * k;
        s += dyn[hBase] * in_c;
    }
    for (uint lag = 1u; lag < k; lag++) {
        float p = win[(k - 1u - lag) * ch + c];
        s += taps[c * k + (k - 1u - lag)] * p;
        if (hasDyn != 0u) s += dyn[hBase + lag] * p;
    }
    if (k > 1u) {
        for (uint r = 0u; r + 1u < k - 1u; r++) {
            win[r * ch + c] = win[(r + 1u) * ch + c];
        }
        win[(k - 2u) * ch + c] = in_c;
    }
    x[c] = (s + in_c) * invDiv;
}

#define INK2_ATTEND_BODY(K_TYPE, K_DOT_SCALE, V_LOAD) \
    uint kvDim = nKV * hd; \
    uint kvh = qh / (nH / nKV); \
    uint pos = nKeys - 1u; \
    uint winStart = (window > 0u && nKeys > window) ? (nKeys - window) : 0u; \
    device const float* qr = q + qh * hd; \
    device const float* rh = rel + qh * dRel; \
    device const K_TYPE* kb = kc + kvh * hd; \
    device const K_TYPE* vb = vc + kvh * hd; \
    threadgroup float sc[4096]; \
    threadgroup float red[128]; \
    float m_prev = sinks[qh]; \
    float l_prev = 1.0f; \
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
    for (uint tileBase = winStart; tileBase < nKeys; tileBase += 4096u) { \
        uint tileEnd = min(tileBase + 4096u, nKeys); \
        uint tileLen = tileEnd - tileBase; \
        for (uint s = tileBase + tid; s < tileEnd; s += tgs) { \
            uint kRow = kv_row(kt, s); \
            device const K_TYPE* k = kb + kRow * kvDim; \
            float a = 0.0f; \
            for (uint d = 0u; d < hd; d++) a += qr[d] * float(k[d]); \
            float score = (a * K_DOT_SCALE(kRow)) * scale; \
            uint dist = pos - s; \
            if (dist < extent) { \
                device const float* rb = relBias + dist * dRel; \
                float b = 0.0f; \
                for (uint r = 0u; r < dRel; r++) b += rh[r] * rb[r]; \
                score += b; \
            } \
            sc[s - tileBase] = score; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        float m_t = -INFINITY; \
        for (uint s = tid; s < tileLen; s += tgs) m_t = max(m_t, sc[s]); \
        red[tid] = m_t; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint st = tgs / 2u; st > 0u; st >>= 1u) { \
            if (tid < st) red[tid] = max(red[tid], red[tid + st]); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        float m_new = max(m_prev, red[0]); \
        float alpha = exp(m_prev - m_new); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        float ls = 0.0f; \
        for (uint s = tid; s < tileLen; s += tgs) { \
            float p = exp(sc[s] - m_new); \
            sc[s] = p; \
            ls += p; \
        } \
        red[tid] = ls; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint st = tgs / 2u; st > 0u; st >>= 1u) { \
            if (tid < st) red[tid] += red[tid + st]; \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        l_prev = l_prev * alpha + red[0]; \
        m_prev = m_new; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint slot = 0u; slot < 4u; slot++) { \
            uint d = tid + slot * tgs; \
            if (d >= hd) break; \
            float av = acc[slot] * alpha; \
            for (uint s = tileBase; s < tileEnd; s++) { \
                uint vRow = kv_row(kt, s); \
                av += sc[s - tileBase] * V_LOAD(vRow, d); \
            } \
            acc[slot] = av; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    for (uint slot = 0u; slot < 4u; slot++) { \
        uint d = tid + slot * tgs; \
        if (d >= hd) break; \
        float g = 1.0f / (1.0f + exp(-gate[qh * hd + d])); \
        out[qh * hd + d] = (acc[slot] / l_prev) * g; \
    }

#define INK2_UNIT_KSCALE(r) 1.0f
#define INK2_F16_VLOAD(r, d) float(vb[(r) * kvDim + (d)])
kernel void ink2_attend(device const float* q[[buffer(0)]], device const half* kc[[buffer(1)]],
    device const half* vc[[buffer(2)]], device const float* rel[[buffer(3)]],
    device const float* relBias[[buffer(4)]], device const float* sinks[[buffer(5)]],
    device const float* gate[[buffer(6)]], device float* out[[buffer(7)]],
    constant uint& nH[[buffer(8)]], constant uint& nKV[[buffer(9)]], constant uint& hd[[buffer(10)]],
    constant uint& dRel[[buffer(11)]], constant uint& extent[[buffer(12)]], constant uint& window[[buffer(13)]],
    constant uint& nKeys[[buffer(14)]], constant float& scale[[buffer(15)]], device const uint* kt[[buffer(16)]],
    uint qh[[threadgroup_position_in_grid]], uint tid[[thread_index_in_threadgroup]],
    uint tgs[[threads_per_threadgroup]]) {
    INK2_ATTEND_BODY(half, INK2_UNIT_KSCALE, INK2_F16_VLOAD)
}

kernel void ink2_attend_f32(device const float* q[[buffer(0)]], device const float* kc[[buffer(1)]],
    device const float* vc[[buffer(2)]], device const float* rel[[buffer(3)]],
    device const float* relBias[[buffer(4)]], device const float* sinks[[buffer(5)]],
    device const float* gate[[buffer(6)]], device float* out[[buffer(7)]],
    constant uint& nH[[buffer(8)]], constant uint& nKV[[buffer(9)]], constant uint& hd[[buffer(10)]],
    constant uint& dRel[[buffer(11)]], constant uint& extent[[buffer(12)]], constant uint& window[[buffer(13)]],
    constant uint& nKeys[[buffer(14)]], constant float& scale[[buffer(15)]], device const uint* kt[[buffer(16)]],
    uint qh[[threadgroup_position_in_grid]], uint tid[[thread_index_in_threadgroup]],
    uint tgs[[threads_per_threadgroup]]) {
    INK2_ATTEND_BODY(float, INK2_UNIT_KSCALE, INK2_F16_VLOAD)
}

#define INK2_I8_KSCALE(r) ks[(r) * nKV + kvh]
#define INK2_I8_VLOAD(r, d) (float(vb[(r) * kvDim + (d)]) * vs[(r) * nKV + kvh])
kernel void ink2_attend_i8(device const float* q[[buffer(0)]], device const char* kc[[buffer(1)]],
    device const char* vc[[buffer(2)]], device const float* ks[[buffer(3)]],
    device const float* vs[[buffer(4)]], device const float* rel[[buffer(5)]],
    device const float* relBias[[buffer(6)]], device const float* sinks[[buffer(7)]],
    device const float* gate[[buffer(8)]], device float* out[[buffer(9)]],
    constant uint& nH[[buffer(10)]], constant uint& nKV[[buffer(11)]], constant uint& hd[[buffer(12)]],
    constant uint& dRel[[buffer(13)]], constant uint& extent[[buffer(14)]], constant uint& window[[buffer(15)]],
    constant uint& nKeys[[buffer(16)]], constant float& scale[[buffer(17)]], device const uint* kt[[buffer(18)]],
    uint qh[[threadgroup_position_in_grid]], uint tid[[thread_index_in_threadgroup]],
    uint tgs[[threads_per_threadgroup]]) {
    INK2_ATTEND_BODY(char, INK2_I8_KSCALE, INK2_I8_VLOAD)
}

inline float ink2_situ(float gv, float uv, float betaG, float betaU) {
    float a = betaG * precise::tanh(clamp(gv / betaG, -15.0f, 15.0f)) / (1.0f + exp(-gv));
    return a * betaU * precise::tanh(clamp(uv / betaU, -15.0f, 15.0f));
}

kernel void ink2_situ_quant(device const float* g[[buffer(0)]], device const float* u[[buffer(1)]],
    device char* dq[[buffer(2)]], device float* ds[[buffer(3)]], constant uint& I[[buffer(4)]],
    constant float& betaG[[buffer(5)]], constant float& betaU[[buffer(6)]],
    uint tid[[thread_position_in_threadgroup]], uint tgs[[threads_per_threadgroup]]) {
    threadgroup float red[256];
    float mx = 0.0f;
    for (uint i = tid; i < I; i += tgs) {
        float s = ink2_situ(g[i], u[i], betaG, betaU);
        mx = max(mx, fabs(s));
    }
    mx = simd_max(mx);
    uint sgid = tid >> 5u, lane = tid & 31u;
    if (lane == 0u) red[sgid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nsg = tgs >> 5u;
    if (tid == 0u) {
        float v = red[0];
        for (uint k = 1u; k < nsg; k++) v = max(v, red[k]);
        red[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = red[0] / 127.0f;
    if (sc == 0.0f) sc = 1.0f;
    if (tid == 0u) ds[0] = sc;
    float inv = 1.0f / sc;
    for (uint i = tid; i < I; i += tgs) {
        float s = ink2_situ(g[i], u[i], betaG, betaU);
        dq[i] = char(clamp(int(round(s * inv)), -127, 127));
    }
}

kernel void ink2_situ_f32(device const float* g[[buffer(0)]], device const float* u[[buffer(1)]],
    device float* dst[[buffer(2)]], constant uint& I[[buffer(3)]],
    constant float& betaG[[buffer(4)]], constant float& betaU[[buffer(5)]],
    uint i[[thread_position_in_grid]]) {
    if (i < I) dst[i] = ink2_situ(g[i], u[i], betaG, betaU);
}

kernel void ink2_moe_down_wacc(device const uint* wq[[buffer(0)]], device const half* sct[[buffer(1)]],
    device const char* aq[[buffer(2)]], device const float* asc[[buffer(3)]], device float* out[[buffer(4)]],
    constant uint& K[[buffer(5)]], device const uint* idx[[buffer(6)]], device const float* wgt[[buffer(7)]],
    constant uint& slot[[buffer(8)]], constant uint& rowsPerExpert[[buffer(9)]],
    uint row[[threadgroup_position_in_grid]], uint lid[[thread_index_in_threadgroup]]) {
    uint wpr = K >> 3u;
    uint ngs = (K + 31u) >> 5u;
    uint wrow = idx[slot] * rowsPerExpert + row;
    device const uint* brow = wq + wrow * wpr;
    device const half* srow = sct + wrow * ngs;
    float acc = 0.0f;
    for (uint wi = lid; wi < wpr; wi += 32u) {
        uint x = brow[wi];
        device const char* a = aq + wi * 8u;
        int gi = (int((x)&0xF)-8)*int(a[0]) + (int((x>>4)&0xF)-8)*int(a[1])
               + (int((x>>8)&0xF)-8)*int(a[2]) + (int((x>>12)&0xF)-8)*int(a[3])
               + (int((x>>16)&0xF)-8)*int(a[4]) + (int((x>>20)&0xF)-8)*int(a[5])
               + (int((x>>24)&0xF)-8)*int(a[6]) + (int((x>>28)&0xF)-8)*int(a[7]);
        acc += float(gi) * float(srow[wi >> 2u]);
    }
    acc = simd_sum(acc);
    if (lid == 0u) out[row] += wgt[slot] * (acc * asc[0]);
}
`
