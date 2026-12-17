// gemma4_audio.cu — the kernels the CUDA Gemma 4 audio tower (internal/towers/gemma4_audio.go) adds to the tower base: SiLU, the
// scaled residual add, the GLU, the causal depthwise conv, the query/key scales and the local sliding-window attention with its
// relative-position keys. The GEMMs, RMSNorm, the plain add and ClippableLinear's clamps are the tower base's.
//
// Each kernel follows internal/audio's CPU walker (Gemma4AudioEncoder.walkBlock, attendLocal) step for step: the activations
// take their exponential in double and round once, as the CPU's float32(math.Exp(float64(.))) does, and every float multiply and
// add is an explicit intrinsic (kernel_fma_lint_test.go), so nothing is contracted that the CPU (Go on amd64 does not fuse) does
// not contract. A new .cu rather than new kernels in tower_base.cu, for the reason in testdata/REGEN.md.

// x = x / (1 + exp(-x)) over n values, in place.
extern "C" __global__ void g4a_silu(float* __restrict__ x, long n)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    x[i] = __fdiv_rn(v, __fadd_rn(1.0f, (float)exp(-(double)v)));
}

// out += s * in over n values (the half-step feed-forward's residual weight).
extern "C" __global__ void g4a_axpy(float* __restrict__ out, const float* __restrict__ in, long n, float s)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __fadd_rn(out[i], __fmul_rn(s, in[i]));
}

// out[t, j] = in[t, j] * sigmoid(in[t, H + j]): in is [rows, 2H], out [rows, H], n = rows * H. The sigmoid is taken in double and
// rounded once.
extern "C" __global__ void g4a_glu(const float* __restrict__ in, float* __restrict__ out, int H, long n)
{
    long g = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n) return;
    long t = g / H;
    int j = (int)(g % H);
    float a = in[t * 2 * H + j], b = in[t * 2 * H + H + j];
    float s = (float)(1.0 / (1.0 + exp(-(double)b)));
    out[g] = __fmul_rn(a, s);
}

// The causal depthwise conv: out[t, j] = sum over kk of w[j, kk] * in[t - (K-1) + kk, j], left-padded with zeros, summed in kk
// order. in and out are [rows, H], w is [H, K]; n = rows * H.
extern "C" __global__ void g4a_dwconv(const float* __restrict__ in, const float* __restrict__ w, float* __restrict__ out, int H, int K,
                                      long n)
{
    long g = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n) return;
    long t = g / H;
    int j = (int)(g % H);
    float s = 0.0f;
    for (int kk = 0; kk < K; kk++) {
        long ti = t - (K - 1) + kk;
        if (ti >= 0) s = __fadd_rn(s, __fmul_rn(w[(long)j * K + kk], in[ti * H + j]));
    }
    out[g] = s;
}

// q[i] *= qs[i % hd] and k[i] *= ks over n = rows * H values: the query's per-dimension scale (softplus(per_dim_scale) times
// head_dim^-1/2 / ln 2, computed on the host) and the key's constant.
extern "C" __global__ void g4a_scale_qk(float* __restrict__ q, float* __restrict__ k, const float* __restrict__ qs, float ks, int hd,
                                        long n)
{
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    q[i] = __fmul_rn(q[i], qs[i % hd]);
    k[i] = __fmul_rn(k[i], ks);
}

#define G4A_MAX_WINDOW 256

// The causal sliding-window attention, one block per (row t, head h): key j is seen iff 0 <= t - j < W. The logit is
// sum over d of (q[d]*k[j, d] + q[d]*relk[t-j, d]), summed in d order by one thread per key, softcapped as cap * tanh(s / cap)
// (tanh in double), then a softmax over the window (exp in double) and the context sum in key order, one thread per dimension.
// q, k, v and out are [rows, H] with H = nH * hd; relk is [W, H]. Launched with any block width; W <= G4A_MAX_WINDOW.
extern "C" __global__ void g4a_attn(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                    const float* __restrict__ relk, float* __restrict__ out, int H, int nH, int W, float cap)
{
    __shared__ float lg[G4A_MAX_WINDOW];
    __shared__ float inv;
    int t = blockIdx.x / nH, h = blockIdx.x % nH;
    int hd = H / nH;
    int lo = t - W + 1;
    if (lo < 0) lo = 0;
    int cnt = t - lo + 1;
    const float* qv = q + (long)t * H + (long)h * hd;
    for (int i = threadIdx.x; i < cnt; i += blockDim.x) {
        int j = lo + i;
        const float* kv = k + (long)j * H + (long)h * hd;
        const float* rk = relk + (long)(t - j) * H + (long)h * hd;
        float s = 0.0f;
        for (int d = 0; d < hd; d++) {
            float a = qv[d];
            s = __fadd_rn(s, __fadd_rn(__fmul_rn(a, kv[d]), __fmul_rn(a, rk[d])));
        }
        lg[i] = __fmul_rn(cap, (float)tanh((double)__fdiv_rn(s, cap)));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = lg[0];
        for (int i = 1; i < cnt; i++) mx = fmaxf(mx, lg[i]);
        float z = 0.0f;
        for (int i = 0; i < cnt; i++) {
            lg[i] = (float)exp((double)__fsub_rn(lg[i], mx));
            z = __fadd_rn(z, lg[i]);
        }
        inv = z;
    }
    __syncthreads();
    float z = inv;
    float* o = out + (long)t * H + (long)h * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (int i = 0; i < cnt; i++) {
            float p = __fdiv_rn(lg[i], z);
            acc = __fadd_rn(acc, __fmul_rn(p, v[(long)(lo + i) * H + (long)h * hd + d]));
        }
        o[d] = acc;
    }
}
