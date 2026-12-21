package kernels

// KDAKernels implements Kimi Delta Attention (Ling 3.0 / bailing_hybrid) on Metal:
// per-channel lower-bounded decay, transposed-state [H, D, D] delta-rule recurrence,
// and sigmoid-gated RMSNorm. The depthwise causal convolutions and Q/K L2 normalization
// reuse DeltaNetKernels' delta_conv and delta_norm.
const KDAKernels = `
// kda_decay computes KDA's safe_gate per-channel decay:
//   decay[c] = exp(lowerBound * sigmoid(expA[h] * (fRaw[c] + dtBias[c])))
// where h = c / D and expA[h] = exp(A_log[h]) is precomputed at load.
kernel void kda_decay(device const float* fRaw[[buffer(0)]], device const float* dtBias[[buffer(1)]],
    device const float* expA[[buffer(2)]], device float* decay[[buffer(3)]],
    constant uint& dim[[buffer(4)]], constant uint& D[[buffer(5)]], constant float& lowerBound[[buffer(6)]],
    uint c[[thread_position_in_grid]]) {
    if (c >= dim) return;
    uint h = c / D;
    float x = expA[h] * (fRaw[c] + dtBias[c]);
    float g = lowerBound / (1.0f + exp(-x));
    decay[c] = exp(g);
}

// kda_rule advances KDA's per-channel-decay delta-rule recurrence for one token.
// State is stored transposed [H, D(v), D(k)] so thread (h, vd) owns contiguous S[0:D].
kernel void kda_rule(device const float* qn[[buffer(0)]], device const float* kn[[buffer(1)]],
    device const float* conv[[buffer(2)]], device const float* decay[[buffer(3)]],
    device const float* bt[[buffer(4)]], device float* state[[buffer(5)]], device float* yout[[buffer(6)]],
    constant uint& nH[[buffer(7)]], constant uint& D[[buffer(8)]], constant uint& vBase[[buffer(9)]],
    uint t[[thread_position_in_grid]]) {
    if (t >= nH*D) return;
    uint h = t / D;
    uint vd = t % D;
    float beta = 1.0f / (1.0f + exp(-bt[h]));
    device float* S = state + (uint)(h*D + vd) * D;
    device const float* k = kn + h*D;
    device const float* q = qn + h*D;
    device const float* dec = decay + h*D;

    float kvdot = 0.0f;
    for (uint kd = 0; kd < D; kd++) {
        float s = S[kd] * dec[kd];
        S[kd] = s;
        kvdot = fma(s, k[kd], kvdot);
    }
    float delta = (conv[vBase + h*D + vd] - kvdot) * beta;
    float o = 0.0f;
    for (uint kd = 0; kd < D; kd++) {
        float s = fma(k[kd], delta, S[kd]);
        S[kd] = s;
        o = fma(s, q[kd], o);
    }
    yout[h*D + vd] = o;
}

// kda_gnorm normalizes each head's recurrence output with RMSNorm and gates by sigmoid(gRaw).
kernel void kda_gnorm(device const float* core[[buffer(0)]], device const float* gRaw[[buffer(1)]],
    device const float* normW[[buffer(2)]], device float* out[[buffer(3)]],
    constant uint& nH[[buffer(4)]], constant uint& D[[buffer(5)]], constant float& eps[[buffer(6)]],
    uint h[[threadgroup_position_in_grid]],
    uint t[[thread_index_in_threadgroup]], uint nt[[threads_per_threadgroup]]) {
    if (h >= nH) return;
    threadgroup float red[128];
    uint base = h * D;
    float ss = 0.0f;
    for (uint i = t; i < D; i += nt) { float c = core[base+i]; ss = fma(c, c, ss); }
    red[t] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint o = nt >> 1; o > 0; o >>= 1) { if (t < o) red[t] += red[t+o]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    float inv = rsqrt(red[0]/float(D) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < D; i += nt) {
        float g = core[base+i] * inv * normW[i];
        out[base+i] = g / (1.0f + exp(-gRaw[base+i]));
    }
}
`
