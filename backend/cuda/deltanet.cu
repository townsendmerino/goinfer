// deltanet.cu — the Gated-DeltaNet decode mixer (Qwen3.5/3.6-MoE, Qwen3-Next, Qwen3.8).
//
// WHY ITS OWN FILE. moe.ptx and glue.ptx are audited artifacts; decode_splitkv.cu and
// gptoss_act.cu set the precedent that a self-contained kernel gets its own module rather than
// dragging a re-audit into unrelated work. This is more self-contained than either: CUDA has no
// recurrent state at all today — nothing in this directory carries a persistent per-layer buffer,
// a conv ring, or a scan — so none of it belongs anywhere existing.
//
// WHAT IS NEW HERE VS THE WEBGPU PORT. The WebGPU backend reused its Mamba-2 engine for the causal
// conv and the state plumbing, so only the delta rule was new. CUDA has neither, so delta_conv
// below is a port of the Mamba-2 conv rather than a reuse — same ring-buffer discipline, same
// SiLU, and bias-free (DeltaNet's conv has no bias; passing a null bias makes that explicit rather
// than requiring the caller to allocate a zero vector).
//
// THE MATH is decoder/deltanet.go's gatedDeltaNetStep, split at the same four seams the WebGPU
// kernels use, because those seams are where the CPU reference can be captured and compared
// (deltaCapHook):
//
//   1. delta_conv   [q|k|v] = silu(depthwise causal conv over the last K mixed_qkv vectors)
//   2. delta_gates  beta = betaScale·sigmoid(b);  gt = exp(negExpA · softplus(a + dt_bias))
//   3. delta_norm   q, k l2-normalized PER KEY HEAD; q additionally scaled by 1/sqrt(hk)
//   4. delta_rule   the recurrence itself, state updated in place
//   5. delta_gnorm  out = core/rms(core) · normW · silu(z)
//
// THE STATE IS STORED TRANSPOSED RELATIVE TO THE CPU, and that is the design, not an artifact.
// decoder/deltanet.go holds S as [hk, hv] and walks it COLUMN-wise with stride hv, in two passes.
// Here S is [hv, hk], so thread (headV, vd) OWNS the contiguous row S[headV][vd][0:hk] and folds
// it with stride 1 — no atomics and no cross-thread sharing.
//
// STEP 5 IS NOT THE MAMBA GATED NORM, and the two are easy to confuse because they spell the same
// words. Mamba normalizes the GATED PRODUCT (g = y·silu(z); out = w·g/rms(g)); DeltaNet normalizes
// the recurrence output and gates AFTERWARDS. Substituting one for the other measures cosine 0.986
// with a 12× RMS error on the WebGPU side — a plausible tensor of the right shape and the wrong
// values. Whoever reuses a norm here should re-check the order, not the shape.
//
// EVERY float multiply-accumulate is an explicit intrinsic (__fmaf_rn / __fmul_rn / __fadd_rn),
// per the bit-identity rule TestKernelFMALint enforces: a bare MAC lets the compiler choose
// fma-vs-mul+add, and a recurrence is the worst place to leave that to chance — the difference
// compounds over every token rather than washing out.

__device__ __forceinline__ float dn_silu(float x) { return x / (1.f + __expf(-x)); }

// softplus with torch's threshold=20 linear branch. Without it exp(a) overflows to +inf for large
// a and the decay becomes NaN; the CPU reference (softplusf) has the same branch, so matching it
// is not a robustness nicety but a parity requirement.
__device__ __forceinline__ float dn_softplus(float x) {
    return x > 20.f ? x : __logf(1.f + __expf(x));
}

// delta_conv: depthwise causal conv over [q|k|v] with SiLU, plus the ring-window slide.
//
// One thread per channel c of convDim. win holds the last K-1 mixed vectors, oldest first, and is
// updated in place after the read — the same ring discipline the WebGPU mambaConv uses.
//
// NO PER-THREAD ARRAY, deliberately. The obvious spelling caches the K-1 window taps in a
// `float w[K]` local so the shift can reuse them, and K is a runtime argument, so the array is
// dynamically indexed and lands in LOCAL MEMORY. That is not merely slow: a kernel with per-thread
// local memory makes the driver reserve a backing store sized by occupancy, which A9 measured at
// 138 MB for a single kernel on this card — a cost paid at first launch, on a device where this
// family is already fighting for VRAM. TestKernelLocalMemoryCensus exists to catch exactly this,
// and the first draft of this kernel tripped it (32 B/thread, __local_depot0).
//
// So the shift re-reads the window instead. Ascending j writes slot j from slot j+1, which has not
// been written yet, so the in-place slide is safe without a copy; the re-reads hit L1/L2 having
// just been read by the dot above. K-1 extra cached loads per channel against a 138 MB reservation
// is not a close call.
extern "C" __global__ void delta_conv(const float* __restrict__ mixed,
                                      const float* __restrict__ convW,   // [convDim*K]
                                      float* __restrict__ win,           // [(K-1)*convDim], in place
                                      float* __restrict__ conv,          // [convDim]
                                      int convDim, int K) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= convDim) return;
    float xc = mixed[c];
    // tap j=K-1 is the current token; taps 0..K-2 come from the window, oldest first.
    float s = __fmul_rn(convW[c * K + (K - 1)], xc);
    for (int j = 0; j < K - 1; j++) s = __fmaf_rn(convW[c * K + j], win[j * convDim + c], s);
    conv[c] = dn_silu(s);
    for (int j = 0; j + 1 < K - 1; j++) win[j * convDim + c] = win[(j + 1) * convDim + c];
    win[(K - 2) * convDim + c] = xc;
}

// delta_gates: the two per-value-head scalars the recurrence consumes, packed interleaved as
// (beta, gt) so the rule kernel reads one aligned pair per head.
//
// negExpA is ALREADY −exp(A_log) — precomputed at load (negExpAFromLog), and the GGUF path stores
// it that way natively. Re-exponentiating here would be silently wrong on both loaders.
//
// betaScale is 1, or 2 where the layer widens the write gate to [0, 2) (Olmo Hybrid's
// linear_allow_neg_eigval). Both scales are exact, so a scale of 1 leaves beta bit-identical.
extern "C" __global__ void delta_gates(const float* __restrict__ bt,      // [nv]
                                       const float* __restrict__ at,      // [nv]
                                       const float* __restrict__ dtBias,  // [nv]
                                       const float* __restrict__ negExpA, // [nv]
                                       float* __restrict__ headP,         // [nv*2]
                                       int nv, float betaScale) {
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= nv) return;
    float sp = dn_softplus(__fadd_rn(at[h], dtBias[h]));
    headP[h * 2 + 0] = __fmul_rn(1.f / (1.f + __expf(-bt[h])), betaScale);
    headP[h * 2 + 1] = __expf(__fmul_rn(negExpA[h], sp));
}

// delta_norm: l2-normalize the per-head q and k slices of the conv output and apply the query
// scale. ONE BLOCK PER KEY HEAD, reducing in shared memory — unlike the WebGPU version, which
// gives each key head a single thread, because hk is 128 on every released model and a serial
// 128-element pass per head wastes a CUDA block.
//
// sqrt(1/(ss+eps)), not rsqrtf(ss): the epsilon is FLA's 1e-6 and it is NOT a precision knob. On a
// head whose conv output is all zero — reachable, since silu(0) is exactly 0 — rsqrtf(0) is +inf
// and every downstream state entry becomes NaN, where the reference yields a finite 1e3 scale on a
// zero vector. rsqrtf is also only ~2 ULP where sqrtf and divide are correctly rounded, and this
// feeds a recurrence.
extern "C" __global__ void delta_norm(const float* __restrict__ conv,  // [q|k|v]
                                      float* __restrict__ qn,          // [nk*hk]
                                      float* __restrict__ kn,          // [nk*hk]
                                      int nk, int hk, int keyDim, float qScale) {
    extern __shared__ float red[];   // [2*blockDim]
    int h = blockIdx.x;
    if (h >= nk) return;
    int t = threadIdx.x, nt = blockDim.x, base = h * hk;
    float qs = 0.f, ks = 0.f;
    for (int i = t; i < hk; i += nt) {
        float qv = conv[base + i], kv = conv[keyDim + base + i];
        qs = __fmaf_rn(qv, qv, qs);
        ks = __fmaf_rn(kv, kv, ks);
    }
    red[t] = qs; red[nt + t] = ks;
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) {
        if (t < o) { red[t] += red[t + o]; red[nt + t] += red[nt + t + o]; }
        __syncthreads();
    }
    float qi = __fmul_rn(sqrtf(1.f / (red[0] + 1e-6f)), qScale);
    float ki = sqrtf(1.f / (red[nt] + 1e-6f));
    __syncthreads();
    for (int i = t; i < hk; i += nt) {
        qn[base + i] = __fmul_rn(conv[base + i], qi);
        kn[base + i] = __fmul_rn(conv[keyDim + base + i], ki);
    }
}

// delta_rule: the recurrence. One thread per (headV, vd); each owns a contiguous state row.
//
//   S[kd] *= gt                      // decay
//   kv     = sum_kd S[kd]·k[kd]
//   delta  = (v[vd] − kv)·beta
//   S[kd] += k[kd]·delta ; o += S[kd]·q[kd]
//
// THE ROWS GO THROUGH SHARED MEMORY. A thread walking its own row in global memory loads hk·4 bytes away from its neighbour,
// so a warp's load touches a cache line per thread, and the two passes would read and write the whole state twice. Instead a
// block of RB = blockDim.x threads owns RB consecutive rows of ONE value head: it copies them in with coalesced float4 loads,
// runs both passes from shared memory, and copies them back, so the state is read once and written once. Rows are hk+1 floats
// apart in shared memory, so the threads of a warp, each on its own row at the same kd, hit different banks.
//
// Needs hv % RB == 0 and hk % 4 == 0, and RB·(hk+1) + 2·hk floats of dynamic shared memory (dnetParams.ruleCfg).
//
// vBase lets the caller point at the v slice of the whole post-conv [q|k|v] buffer instead of
// copying it out.
extern "C" __global__ void delta_rule(const float* __restrict__ qn,    // [nk*hk] normalized
                                      const float* __restrict__ kn,    // [nk*hk] normalized
                                      const float* __restrict__ v,     // [nv*hv] at vBase
                                      const float* __restrict__ headP, // [nv*2] (beta, gt)
                                      float* __restrict__ state,       // [nv*hv*hk], in place, [hv,hk]
                                      float* __restrict__ yout,        // [nv*hv]
                                      int nv, int hk, int hv, int rep, int vBase) {
    extern __shared__ float sm[];
    const int RB = blockDim.x, tid = threadIdx.x;
    const int row0 = blockIdx.x * RB;
    if (row0 >= nv * hv) return;
    const int headV = row0 / hv;
    const int headK = headV / rep;        // GVA: rep value heads share one key head
    const int vd = row0 + tid - headV * hv;
    const int stride = hk + 1, hk4 = hk >> 2;
    const float beta = headP[headV * 2 + 0];
    const float gt = headP[headV * 2 + 1];
    float* rows = sm;                     // [RB][hk+1]
    float* k = sm + RB * stride;          // [hk]
    float* q = k + hk;                    // [hk]
    float4* slab = reinterpret_cast<float4*>(state + (size_t)row0 * hk);

#pragma unroll 4
    for (int i = tid; i < RB * hk4; i += RB) {
        const float4 x = slab[i];
        float* d = rows + (i / hk4) * stride + (i % hk4) * 4;
        d[0] = x.x;
        d[1] = x.y;
        d[2] = x.z;
        d[3] = x.w;
    }
    for (int i = tid; i < hk; i += RB) {
        k[i] = kn[headK * hk + i];
        q[i] = qn[headK * hk + i];
    }
    __syncthreads();

    // UNROLL 8-WIDE, SINGLE ACCUMULATOR. The fold order is ascending kd in one chain of __fmaf_rn,
    // which is what keeps this bit-identical to the row-batched scans. Multiple accumulators would
    // be the obvious way to expose ILP and are FORBIDDEN here — they reorder a float sum. What the
    // unroll buys is independent LOADS (S[kd], k[kd]) in flight while the dependent FMA chain
    // retires, which costs nothing numerically because the explicit intrinsics stop the compiler
    // reassociating in either direction.
    float* S = rows + tid * stride;
    float kvdot = 0.f;
#pragma unroll 8
    for (int kd = 0; kd < hk; kd++) {
        float s = __fmul_rn(S[kd], gt);
        S[kd] = s;
        kvdot = __fmaf_rn(s, k[kd], kvdot);
    }
    const float delta = __fmul_rn(__fadd_rn(v[vBase + headV * hv + vd], -kvdot), beta);
    float o = 0.f;
#pragma unroll 8
    for (int kd = 0; kd < hk; kd++) {
        float s = __fmaf_rn(k[kd], delta, S[kd]);
        S[kd] = s;
        o = __fmaf_rn(s, q[kd], o);
    }
    yout[headV * hv + vd] = o;
    __syncthreads();

#pragma unroll 4
    for (int i = tid; i < RB * hk4; i += RB) {
        const float* s4 = rows + (i / hk4) * stride + (i % hk4) * 4;
        slab[i] = make_float4(s4[0], s4[1], s4[2], s4[3]);
    }
}

// delta_gnorm: DeltaNet's gated RMSNorm — normalize the recurrence output, THEN gate.
// One block per value head. normW is [hv], shared across heads and indexed by vd, so unlike a
// mamba-style [dInner] weight it needs no per-head tiling at load.
extern "C" __global__ void delta_gnorm(const float* __restrict__ core,  // [nv*hv]
                                       const float* __restrict__ z,     // [nv*hv] pre-silu gate
                                       const float* __restrict__ normW, // [hv]
                                       float* __restrict__ out,         // [nv*hv]
                                       int nv, int hv, float eps) {
    extern __shared__ float red[];
    int h = blockIdx.x;
    if (h >= nv) return;
    int t = threadIdx.x, nt = blockDim.x, base = h * hv;
    float ss = 0.f;
    for (int i = t; i < hv; i += nt) { float c = core[base + i]; ss = __fmaf_rn(c, c, ss); }
    red[t] = ss;
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) { if (t < o) red[t] += red[t + o]; __syncthreads(); }
    float inv = rsqrtf(red[0] / hv + eps);
    __syncthreads();
    for (int i = t; i < hv; i += nt) {
        float g = __fmul_rn(__fmul_rn(core[base + i], inv), normW[i]);
        out[base + i] = __fmul_rn(g, dn_silu(z[base + i]));
    }
}

// The SOFTMAX layers of this family are not ordinary GQA either: with attn_output_gate, q_proj
// emits [query ‖ gate] PER HEAD at double width and the context is scaled by sigmoid(gate) before
// o_proj. Interleaved per head, NOT two concatenated blocks — reading it as two blocks yields
// plausible logits from the wrong tensor (measured cosine 0.90 on the WebGPU side).
//
// The split is on the ACTIVATION, not the weight, because the weight is quantized and slicing rows
// out of an int4 bundle with its per-group scales is real surgery.
extern "C" __global__ void delta_qsplit(const float* __restrict__ qg,  // [nH*2*hd]
                                        float* __restrict__ q,         // [nH*hd]
                                        float* __restrict__ gate,      // [nH*hd]
                                        int n, int hd) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int h = t / hd, d = t % hd;
    int base = h * 2 * hd + d;
    q[t] = qg[base];
    gate[t] = qg[base + hd];
}

// delta_attn_gate: ctx *= sigmoid(gate), in place, after attention and before o_proj.
extern "C" __global__ void delta_attn_gate(float* __restrict__ ctx,
                                           const float* __restrict__ gate, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    ctx[t] = ctx[t] / (1.f + __expf(-gate[t]));
}

// ---------------------------------------------------------------------------------------------------------------
// ROW-BATCHED TWINS for a prompt prefill (docs/completed/task-cuda-deltanet-prefill-2026-09.md). A prefill of M tokens
// used to cost 5 launches per token per layer; these cover all M rows in one launch each. Every body is its
// single-token twin's, line for line, with a row offset added — the same intrinsics in the same order, so each
// element is bit-identical to what the per-token path computes. Only two carry state across rows, and both walk the
// rows IN ORDER inside one thread: the conv ring (per channel) and the delta rule (per state row). The gates, the
// q/k norm and the gated norm have no cross-row dependency and run parallel over rows.
// ---------------------------------------------------------------------------------------------------------------

// delta_conv_rows: delta_conv for M consecutive tokens. One thread per channel, rows in order.
extern "C" __global__ void delta_conv_rows(const float* __restrict__ mixed,  // [M*convDim]
                                           const float* __restrict__ convW,  // [convDim*K]
                                           float* __restrict__ win,          // [(K-1)*convDim], in place
                                           float* __restrict__ conv,         // [M*convDim]
                                           int convDim, int K, int M) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= convDim) return;
    for (int m = 0; m < M; m++) {
        float xc = mixed[(size_t)m * convDim + c];
        float s = __fmul_rn(convW[c * K + (K - 1)], xc);
        for (int j = 0; j < K - 1; j++) s = __fmaf_rn(convW[c * K + j], win[j * convDim + c], s);
        conv[(size_t)m * convDim + c] = dn_silu(s);
        for (int j = 0; j + 1 < K - 1; j++) win[j * convDim + c] = win[(j + 1) * convDim + c];
        win[(K - 2) * convDim + c] = xc;
    }
}

// delta_conv_rows_spec: delta_conv_rows that never slides the window for the pass's own rows (SP2). It first folds the previous
// verify's pM committed rows (pmixed) into the window, the slide alone as delta_conv_rows slides it, with no conv output (that row's
// was the previous pass's). Row m's taps then come from the window followed by the pass's rows before m, the history the slide
// would have built, with delta_conv_rows's FMA chain.
extern "C" __global__ void delta_conv_rows_spec(const float* __restrict__ mixed,  // [M*convDim]
                                                const float* __restrict__ convW,  // [convDim*K]
                                                float* __restrict__ win,          // [(K-1)*convDim], slid by the pM rows only
                                                float* __restrict__ conv,         // [M*convDim]
                                                int convDim, int K, int M,
                                                const float* __restrict__ pmixed, // [pM*convDim], the previous verify's conv inputs
                                                int pM) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= convDim) return;
    for (int p = 0; p < pM; p++) {
        for (int j = 0; j + 1 < K - 1; j++) win[j * convDim + c] = win[(j + 1) * convDim + c];
        win[(K - 2) * convDim + c] = pmixed[(size_t)p * convDim + c];
    }
    for (int m = 0; m < M; m++) {
        float xc = mixed[(size_t)m * convDim + c];
        float s = __fmul_rn(convW[c * K + (K - 1)], xc);
        for (int j = 0; j < K - 1; j++) {
            int v = m + j; // index into window ++ mixed
            float tap = v < K - 1 ? win[v * convDim + c] : mixed[(size_t)(v - (K - 1)) * convDim + c];
            s = __fmaf_rn(convW[c * K + j], tap, s);
        }
        conv[(size_t)m * convDim + c] = dn_silu(s);
    }
}

// delta_gates_rows: delta_gates for M rows. One thread per (row, value head).
extern "C" __global__ void delta_gates_rows(const float* __restrict__ bt,      // [M*nv]
                                            const float* __restrict__ at,      // [M*nv]
                                            const float* __restrict__ dtBias,  // [nv]
                                            const float* __restrict__ negExpA, // [nv]
                                            float* __restrict__ headP,         // [M*nv*2]
                                            int nv, int M, float betaScale) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= M * nv) return;
    int h = t % nv;
    float sp = dn_softplus(__fadd_rn(at[t], dtBias[h]));
    headP[t * 2 + 0] = __fmul_rn(1.f / (1.f + __expf(-bt[t])), betaScale);
    headP[t * 2 + 1] = __expf(__fmul_rn(negExpA[h], sp));
}

// delta_norm_rows: delta_norm for M rows. Grid (nk, M); the same block reduction per (row, key head).
extern "C" __global__ void delta_norm_rows(const float* __restrict__ convAll, // [M*convDim]
                                           float* __restrict__ qnAll,         // [M*nk*hk]
                                           float* __restrict__ knAll,         // [M*nk*hk]
                                           int nk, int hk, int keyDim, int convDim, float qScale) {
    extern __shared__ float red[];   // [2*blockDim]
    int h = blockIdx.x;
    if (h >= nk) return;
    const float* conv = convAll + (size_t)blockIdx.y * convDim;
    float* qn = qnAll + (size_t)blockIdx.y * keyDim;
    float* kn = knAll + (size_t)blockIdx.y * keyDim;
    int t = threadIdx.x, nt = blockDim.x, base = h * hk;
    float qs = 0.f, ks = 0.f;
    for (int i = t; i < hk; i += nt) {
        float qv = conv[base + i], kv = conv[keyDim + base + i];
        qs = __fmaf_rn(qv, qv, qs);
        ks = __fmaf_rn(kv, kv, ks);
    }
    red[t] = qs; red[nt + t] = ks;
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) {
        if (t < o) { red[t] += red[t + o]; red[nt + t] += red[nt + t + o]; }
        __syncthreads();
    }
    float qi = __fmul_rn(sqrtf(1.f / (red[0] + 1e-6f)), qScale);
    float ki = sqrtf(1.f / (red[nt] + 1e-6f));
    __syncthreads();
    for (int i = t; i < hk; i += nt) {
        qn[base + i] = __fmul_rn(conv[base + i], qi);
        kn[base + i] = __fmul_rn(conv[keyDim + base + i], ki);
    }
}

// delta_rule_rows: delta_rule scanned over M rows in order. One thread per (headV, vd) state row, as in decode.
extern "C" __global__ void delta_rule_rows(const float* __restrict__ qnAll,    // [M*nk*hk]
                                           const float* __restrict__ knAll,    // [M*nk*hk]
                                           const float* __restrict__ vAll,     // [M*convDim], v at vBase in each row
                                           const float* __restrict__ headPAll, // [M*nv*2]
                                           float* __restrict__ state,          // [nv*hv*hk], in place
                                           float* __restrict__ youtAll,        // [M*nv*hv]
                                           int nv, int hk, int hv, int rep, int vBase, int keyDim, int convDim, int M) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nv * hv) return;
    int headV = t / hv;
    int vd = t % hv;
    int headK = headV / rep;
    float* S = state + (size_t)(headV * hv + vd) * hk;
    for (int m = 0; m < M; m++) {
        const float* headP = headPAll + (size_t)m * nv * 2;
        float beta = headP[headV * 2 + 0];
        float gt = headP[headV * 2 + 1];
        const float* k = knAll + (size_t)m * keyDim + headK * hk;
        const float* q = qnAll + (size_t)m * keyDim + headK * hk;
        float kvdot = 0.f;
#pragma unroll 8
        for (int kd = 0; kd < hk; kd++) {
            float s = __fmul_rn(S[kd], gt);
            S[kd] = s;
            kvdot = __fmaf_rn(s, k[kd], kvdot);
        }
        float delta = __fmul_rn(__fadd_rn(vAll[(size_t)m * convDim + vBase + headV * hv + vd], -kvdot), beta);
        float o = 0.f;
#pragma unroll 8
        for (int kd = 0; kd < hk; kd++) {
            float s = __fmaf_rn(k[kd], delta, S[kd]);
            S[kd] = s;
            o = __fmaf_rn(s, q[kd], o);
        }
        youtAll[(size_t)m * nv * hv + headV * hv + vd] = o;
    }
}

// delta_rule_rows_spec: delta_rule_rows that never writes its own rows into the state, for any hk and hv up to 128; it first folds
// pM committed rows of the previous verify and stores the state, as delta_rule_rows_128_spec does. Each thread's state row is
// copied into registers (indices fixed at compile time, predicated on hk, so TestKernelLocalMemoryCensus sees no spill) and
// scanned there; the FMA chains are delta_rule_rows's, in ascending kd, so every output is bit-identical to it (SP2).
extern "C" __global__ void delta_rule_rows_spec(const float* __restrict__ qnAll,    // [M*nk*hk]
                                                const float* __restrict__ knAll,    // [M*nk*hk]
                                                const float* __restrict__ vAll,     // [M*convDim], v at vBase in each row
                                                const float* __restrict__ headPAll, // [M*nv*2]
                                                float* __restrict__ state,          // [nv*hv*hk], written by the pM rows only
                                                float* __restrict__ youtAll,        // [M*nv*hv]
                                                int nv, int hk, int hv, int rep, int vBase, int keyDim, int convDim, int M,
                                                const float* __restrict__ pknAll, const float* __restrict__ pvAll,
                                                const float* __restrict__ pheadPAll, int pM) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nv * hv) return;
    int headV = t / hv;
    int vd = t % hv;
    int headK = headV / rep;
    float* S = state + (size_t)(headV * hv + vd) * hk;
    float Sr[128];
#pragma unroll
    for (int kd = 0; kd < 128; kd++) Sr[kd] = kd < hk ? S[kd] : 0.f;
    // First the previous verify's pM committed rows, folded and stored, as in delta_rule_rows_128_spec.
    if (pM > 0) {
        for (int m = 0; m < pM; m++) {
            const float* headP = pheadPAll + (size_t)m * nv * 2;
            float beta = headP[headV * 2 + 0];
            float gt = headP[headV * 2 + 1];
            const float* k = pknAll + (size_t)m * keyDim + headK * hk;
            float kvdot = 0.f;
#pragma unroll
            for (int kd = 0; kd < 128; kd++) {
                if (kd < hk) {
                    float s = __fmul_rn(Sr[kd], gt);
                    Sr[kd] = s;
                    kvdot = __fmaf_rn(s, k[kd], kvdot);
                }
            }
            float delta = __fmul_rn(__fadd_rn(pvAll[(size_t)m * convDim + vBase + headV * hv + vd], -kvdot), beta);
#pragma unroll
            for (int kd = 0; kd < 128; kd++) {
                if (kd < hk) Sr[kd] = __fmaf_rn(k[kd], delta, Sr[kd]);
            }
        }
#pragma unroll
        for (int kd = 0; kd < 128; kd++) {
            if (kd < hk) S[kd] = Sr[kd];
        }
    }
    for (int m = 0; m < M; m++) {
        const float* headP = headPAll + (size_t)m * nv * 2;
        float beta = headP[headV * 2 + 0];
        float gt = headP[headV * 2 + 1];
        const float* k = knAll + (size_t)m * keyDim + headK * hk;
        const float* q = qnAll + (size_t)m * keyDim + headK * hk;
        float kvdot = 0.f;
#pragma unroll
        for (int kd = 0; kd < 128; kd++) {
            if (kd < hk) {
                float s = __fmul_rn(Sr[kd], gt);
                Sr[kd] = s;
                kvdot = __fmaf_rn(s, k[kd], kvdot);
            }
        }
        float delta = __fmul_rn(__fadd_rn(vAll[(size_t)m * convDim + vBase + headV * hv + vd], -kvdot), beta);
        float o = 0.f;
#pragma unroll
        for (int kd = 0; kd < 128; kd++) {
            if (kd < hk) {
                float s = __fmaf_rn(k[kd], delta, Sr[kd]);
                Sr[kd] = s;
                o = __fmaf_rn(s, q[kd], o);
            }
        }
        youtAll[(size_t)m * nv * hv + headV * hv + vd] = o;
    }
}

// delta_gnorm_rows: delta_gnorm for M rows. Grid (nv, M); the same block reduction per (row, value head).
extern "C" __global__ void delta_gnorm_rows(const float* __restrict__ coreAll,  // [M*nv*hv]
                                            const float* __restrict__ zAll,     // [M*nv*hv] pre-silu gate
                                            const float* __restrict__ normW,    // [hv]
                                            float* __restrict__ outAll,         // [M*nv*hv]
                                            int nv, int hv, float eps) {
    extern __shared__ float red[];
    int h = blockIdx.x;
    if (h >= nv) return;
    size_t row = (size_t)blockIdx.y * nv * hv;
    const float* core = coreAll + row;
    const float* z = zAll + row;
    float* out = outAll + row;
    int t = threadIdx.x, nt = blockDim.x, base = h * hv;
    float ss = 0.f;
    for (int i = t; i < hv; i += nt) { float c = core[base + i]; ss = __fmaf_rn(c, c, ss); }
    red[t] = ss;
    __syncthreads();
    for (int o = nt >> 1; o > 0; o >>= 1) { if (t < o) red[t] += red[t + o]; __syncthreads(); }
    float inv = rsqrtf(red[0] / hv + eps);
    __syncthreads();
    for (int i = t; i < hv; i += nt) {
        float g = __fmul_rn(__fmul_rn(core[base + i], inv), normW[i]);
        out[base + i] = __fmul_rn(g, dn_silu(z[base + i]));
    }
}

// delta_rule_rows_128: delta_rule_rows for the released geometry (hk == hv == 128), with each thread's state row held
// in REGISTERS across the M rows and each row's q/k staged once per block in shared memory. The generic twin re-reads
// and re-writes its 128-float state row in global memory at every row, with only nv·hv threads to hide that latency:
// measured 1.23 s of a 621-token Qwen3.5-9B prefill. The arithmetic is unchanged — the same two passes, the same
// single-accumulator FMA chains in ascending kd — so each output is bit-identical to delta_rule's.
// Grid: nv blocks of 128 threads; thread vd of block headV owns state row (headV, vd). The state row is fully unrolled
// with compile-time indices so it stays in registers (TestKernelLocalMemoryCensus would catch a spill).
extern "C" __global__ void __launch_bounds__(128) delta_rule_rows_128(
        const float* __restrict__ qnAll,    // [M*nk*128]
        const float* __restrict__ knAll,    // [M*nk*128]
        const float* __restrict__ vAll,     // [M*convDim], v at vBase in each row
        const float* __restrict__ headPAll, // [M*nv*2]
        float* __restrict__ state,          // [nv*128*128], in place
        float* __restrict__ youtAll,        // [M*nv*128]
        int nv, int rep, int vBase, int keyDim, int convDim, int M) {
    __shared__ float ks[128], qs[128];
    int headV = blockIdx.x, vd = threadIdx.x;
    if (headV >= nv) return;
    int headK = headV / rep;
    float* S = state + (size_t)(headV * 128 + vd) * 128;
    float Sr[128];
#pragma unroll
    for (int kd = 0; kd < 128; kd++) Sr[kd] = S[kd];
    for (int m = 0; m < M; m++) {
        ks[vd] = knAll[(size_t)m * keyDim + headK * 128 + vd];
        qs[vd] = qnAll[(size_t)m * keyDim + headK * 128 + vd];
        __syncthreads();
        const float* headP = headPAll + (size_t)m * nv * 2;
        float beta = headP[headV * 2 + 0];
        float gt = headP[headV * 2 + 1];
        float kvdot = 0.f;
#pragma unroll
        for (int kd = 0; kd < 128; kd++) {
            float s = __fmul_rn(Sr[kd], gt);
            Sr[kd] = s;
            kvdot = __fmaf_rn(s, ks[kd], kvdot);
        }
        float delta = __fmul_rn(__fadd_rn(vAll[(size_t)m * convDim + vBase + headV * 128 + vd], -kvdot), beta);
        float o = 0.f;
#pragma unroll
        for (int kd = 0; kd < 128; kd++) {
            float s = __fmaf_rn(ks[kd], delta, Sr[kd]);
            Sr[kd] = s;
            o = __fmaf_rn(s, qs[kd], o);
        }
        youtAll[(size_t)m * nv * 128 + headV * 128 + vd] = o;
        __syncthreads(); // every thread done with ks/qs before the next row overwrites them
    }
#pragma unroll
    for (int kd = 0; kd < 128; kd++) S[kd] = Sr[kd];
}

// delta_rule_rows_128_spec: delta_rule_rows_128 that never writes its own rows into the state (SP2). One loop runs the previous
// verify's pM committed rows (pknAll, pvAll, pheadPAll) and then the pass's M rows through delta_rule_rows_128's row arithmetic,
// and stores the state once, after the committed rows: the pass's rows scan from it in registers, each from the row above it,
// its parent in a chain, and only they write output. One row body for both keeps the register footprint of the committing
// kernel (TestKernelLocalMemoryCensus pins it).
extern "C" __global__ void __launch_bounds__(128) delta_rule_rows_128_spec(
        const float* __restrict__ qnAll, const float* __restrict__ knAll, const float* __restrict__ vAll,
        const float* __restrict__ headPAll, float* __restrict__ state, float* __restrict__ youtAll,
        int nv, int rep, int vBase, int keyDim, int convDim, int M,
        const float* __restrict__ pknAll, const float* __restrict__ pvAll, const float* __restrict__ pheadPAll, int pM) {
    __shared__ float ks[128], qs[128];
    int headV = blockIdx.x, vd = threadIdx.x;
    if (headV >= nv) return;
    int headK = headV / rep;
    float* S = state + (size_t)(headV * 128 + vd) * 128;
    float Sr[128];
#pragma unroll
    for (int kd = 0; kd < 128; kd++) Sr[kd] = S[kd];
    for (int r = 0; r < pM + M; r++) {
        bool pend = r < pM;
        int m = pend ? r : r - pM;
        const float* kA = pend ? pknAll : knAll;
        ks[vd] = kA[(size_t)m * keyDim + headK * 128 + vd];
        qs[vd] = pend ? ks[vd] : qnAll[(size_t)m * keyDim + headK * 128 + vd]; // a committed row's output is never read
        __syncthreads();
        const float* headP = (pend ? pheadPAll : headPAll) + (size_t)m * nv * 2;
        float beta = headP[headV * 2 + 0];
        float gt = headP[headV * 2 + 1];
        float kvdot = 0.f;
#pragma unroll
        for (int kd = 0; kd < 128; kd++) {
            float s = __fmul_rn(Sr[kd], gt);
            Sr[kd] = s;
            kvdot = __fmaf_rn(s, ks[kd], kvdot);
        }
        float delta = __fmul_rn(__fadd_rn((pend ? pvAll : vAll)[(size_t)m * convDim + vBase + headV * 128 + vd], -kvdot), beta);
        float o = 0.f;
#pragma unroll
        for (int kd = 0; kd < 128; kd++) {
            float s = __fmaf_rn(ks[kd], delta, Sr[kd]);
            Sr[kd] = s;
            o = __fmaf_rn(s, qs[kd], o);
        }
        if (!pend) youtAll[(size_t)m * nv * 128 + headV * 128 + vd] = o;
        __syncthreads(); // every thread done with ks/qs before the next row overwrites them
        if (pend && r == pM - 1) {
#pragma unroll
            for (int kd = 0; kd < 128; kd++) S[kd] = Sr[kd];
        }
    }
}
