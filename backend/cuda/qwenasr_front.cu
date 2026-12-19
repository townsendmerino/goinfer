// qwenasr_front.cu — the two kernels Qwen3-ASR's convolutional front end (internal/towers/qwenasr_encoder.go) adds to the tower base: the k=3, stride 2,
// pad 1 im2col that turns each of its three Conv2d into a GEMM, and the reorder in front of conv_out. Both only move values.
//
// A clip is B chunks of H x W images; every index fits 32 bits at the batch the tower runs.
//
// Regenerate with:  ./build_ptx.sh qwenasr_front

// dst[(b*Ho + i)*Wo + j, c*9 + kh*3 + kw] = src[b*sB + (2i-1+kh)*sH + (2j-1+kw)*sW + c], zero outside the H x W image and in the columns from C*9 to K. With
// Ho = (H+1)/2 and Wo = (W+1)/2, the Conv2d is dst · Wᵀ, W in the checkpoint's [Cout][C][3][3] layout padded to K columns. n = B*Ho*Wo*K.
extern "C" __global__ void qwenasr_im2col_k3s2(const float* __restrict__ src, float* __restrict__ dst, int H, int W, int C, int K, int sB, int sH, int sW, int n)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n) return;
    const int Ho = (H + 1) / 2, Wo = (W + 1) / 2;
    const int row = g / K, col = g - row * K;
    const int c = col / 9, k = col - c * 9, kh = k / 3, kw = k - kh * 3;
    const int bi = row / Wo, j = row - bi * Wo, b = bi / Ho, i = bi - b * Ho;
    const int h = 2 * i - 1 + kh, w = 2 * j - 1 + kw;
    dst[g] = (c >= C || h < 0 || h >= H || w < 0 || w >= W) ? 0.0f : src[b * sB + h * sH + w * sW + c];
}

// dst[b*W + t, c*H + f] = src[b][f][t][c] over [B][H][W][C]: one row per time step, the reference's (channel, frequency) order. n = B*H*W*C.
extern "C" __global__ void qwenasr_flatten(const float* __restrict__ src, float* __restrict__ dst, int H, int W, int C, int n)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n) return;
    const int R = C * H;
    const int row = g / R, col = g - row * R;
    const int c = col / H, f = col - c * H;
    const int b = row / W, t = row - b * W;
    dst[g] = src[((b * H + f) * W + t) * C + c];
}
