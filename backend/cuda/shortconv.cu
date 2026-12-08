// LFM2/LFM3 gated depthwise short convolution + head-wise sigmoid attention output gate.
// Compiled by ./build_ptx.sh shortconv (NVRTC -> testdata/shortconv.ptx).

extern "C" {

// short_conv_step: LFM2/LFM3 gated depthwise causal short convolution (NO activation).
// proj is [3*convDim] = [B | C | x]; convW is [convDim, K]; win is [(K-1)*convDim] (oldest first).
__global__ void short_conv_step(
    const float* __restrict__ proj,
    const float* __restrict__ convW,
    float* __restrict__ win,
    float* __restrict__ out,
    int convDim,
    int K)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= convDim) return;
    float B = proj[c];
    float C = proj[convDim + c];
    float x = proj[2 * convDim + c];
    float bx = __fmul_rn(B, x);
    float acc = 0.0f;
    int wbase = c * K;
    for (int j = 0; j + 1 < K; j++) {
        acc = __fmaf_rn(win[j * convDim + c], convW[wbase + j], acc);
    }
    acc = __fmaf_rn(bx, convW[wbase + (K - 1)], acc);
    if (K > 1) {
        for (int j = 0; j + 2 < K; j++) {
            win[j * convDim + c] = win[(j + 1) * convDim + c];
        }
        win[(K - 2) * convDim + c] = bx;
    }
    out[c] = __fmul_rn(C, acc);
}

// delta_attn_gate_head: head-wise ctx[t] *= sigmoid(gate[t / hd]), in place, before o_proj.
__global__ void delta_attn_gate_head(
    float* __restrict__ ctx,
    const float* __restrict__ gate,
    int n,
    int hd)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    ctx[t] = ctx[t] / (1.0f + expf(-gate[t / hd]));
}

// gemv_w8f32_sc: per-row int8 weight (4 signed bytes per int32, Kdiv4 words/row) * f32 activation.
// Keeps short-conv's unbounded C*conv activation in f32 (immune to per-vector int8 outlier collapse).
__global__ void gemv_w8f32_sc(
    const int* __restrict__ W,
    const float* __restrict__ ws,
    const float* __restrict__ x,
    float* __restrict__ out,
    int N,
    int Kdiv4,
    int accum)
{
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    const int* wr = W + (size_t)row * Kdiv4;
    float acc = 0.0f;
    for (int k = lane; k < Kdiv4; k += 32) {
        int pk = wr[k];
        int base = k << 2;
        acc = __fmaf_rn((float)((signed char)(pk & 0xff)), x[base], acc);
        acc = __fmaf_rn((float)((signed char)((pk >> 8) & 0xff)), x[base + 1], acc);
        acc = __fmaf_rn((float)((signed char)((pk >> 16) & 0xff)), x[base + 2], acc);
        acc = __fmaf_rn((float)((signed char)((pk >> 24) & 0xff)), x[base + 3], acc);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        float v = __fmul_rn(acc, ws[row]);
        out[row] = accum ? __fadd_rn(out[row], v) : v;
    }
}

// glu_quant_erf: exact-erf GELU (ActGelu) twin of glu_quant in glue.cu.
// Kept in shortconv.cu so audited glue.ptx stays untouched.
__global__ void glu_quant_erf(const float* __restrict__ g, const float* __restrict__ u,
                              int gOff, int uOff, int I, int act,
                              int* __restrict__ q, float* __restrict__ scale, float* __restrict__ dscratch) {
    (void)act;
    extern __shared__ float red[];
    int t = threadIdx.x, nt = blockDim.x;
    float ma = 0.f;
    for (int k = t; k < I; k += nt) {
        float x = g[gOff + k];
        float e = erff(__fmul_rn(x, 0.7071067811865475f));
        float a = __fmul_rn(__fmul_rn(0.5f, x), __fadd_rn(1.f, e));
        float d = __fmul_rn(a, u[uOff + k]);
        dscratch[k] = d;
        ma = fmaxf(ma, fabsf(d));
    }
    for (int o = 16; o > 0; o >>= 1) ma = fmaxf(ma, __shfl_down_sync(0xffffffff, ma, o));
    int lane = t & 31, warp = t >> 5, nWarps = (nt + 31) >> 5;
    if (lane == 0) red[warp] = ma;
    __syncthreads();
    if (warp == 0) {
        float mv = (lane < nWarps) ? red[lane] : 0.f;
        for (int o = 16; o > 0; o >>= 1) mv = fmaxf(mv, __shfl_down_sync(0xffffffff, mv, o));
        if (lane == 0) red[0] = mv;
    }
    __syncthreads();
    float sc = red[0] / 127.f;
    float inv = sc > 0.f ? 1.f / sc : 0.f;
    if (t == 0) *scale = sc;
    for (int j = t; j < I / 4; j += nt) {
        int packed = 0;
        for (int b = 0; b < 4; b++) {
            int v = __float2int_rn(__fmul_rn(dscratch[4 * j + b], inv));
            v = max(-127, min(127, v));
            packed |= (v & 0xff) << (8 * b);
        }
        q[j] = packed;
    }
}

// glu_quant_g32_erf: per-32 exact-erf GELU twin of glu_quant_g32 in actgroup.cu.
__global__ void glu_quant_g32_erf(const float* __restrict__ g, const float* __restrict__ u,
                                  int gOff, int uOff, int I, int act,
                                  int* __restrict__ q, float* __restrict__ scale, float* __restrict__ dscratch) {
    (void)act;
    int nG = I / 32;
    int lane = threadIdx.x & 31;
    int w0 = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int nw = (gridDim.x * blockDim.x) >> 5;
    for (int gr = w0; gr < nG; gr += nw) {
        int k = 32 * gr + lane;
        float x = g[gOff + k];
        float e = erff(__fmul_rn(x, 0.7071067811865475f));
        float a = __fmul_rn(__fmul_rn(0.5f, x), __fadd_rn(1.f, e));
        float v = __fmul_rn(a, u[uOff + k]);
        dscratch[k] = v;
        float ma = fabsf(v);
        for (int o = 16; o > 0; o >>= 1) ma = fmaxf(ma, __shfl_down_sync(0xffffffff, ma, o));
        float sc = ma / 127.f;
        float inv = sc > 0.f ? 1.f / sc : 0.f;
        if (lane == 0) scale[gr] = sc;
        int qv = __float2int_rn(__fmul_rn(v, inv));
        qv = max(-127, min(127, qv));
        int b0 = qv & 0xff;
        int b1 = __shfl_down_sync(0xffffffff, b0, 1);
        int b2 = __shfl_down_sync(0xffffffff, b0, 2);
        int b3 = __shfl_down_sync(0xffffffff, b0, 3);
        if ((lane & 3) == 0) {
            q[8 * gr + (lane >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
}

} // extern "C"
