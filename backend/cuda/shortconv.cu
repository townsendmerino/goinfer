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
        out[row] = accum ? (out[row] + v) : v;
    }
}

} // extern "C"
