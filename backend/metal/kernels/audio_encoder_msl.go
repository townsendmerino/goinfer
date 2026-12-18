package kernels

// AudioEncoderMSL is the kernel the Whisper-style audio encoder adds to the grid towers' set.
const AudioEncoderMSL = `
#include <metal_stdlib>
using namespace metal;

// audio_im2col_k3: dst[t, ch*3 + k] = src[ch*chStride + (t*stride - 1 + k)*tStride], zero where t*stride - 1 + k falls
// outside [0, Tin). A k=3, pad=1 Conv1d as a matrix, so out[Tout, Cout] = dst[Tout, C*3] x W[Cout, C*3] transposed, with W
// in the checkpoint's [Cout][C][3] layout. n = Tout*C*3.
kernel void audio_im2col_k3(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant uint& Tin [[buffer(2)]],
    constant uint& stride [[buffer(3)]], constant uint& C [[buffer(4)]], constant uint& chStride [[buffer(5)]],
    constant uint& tStride [[buffer(6)]], constant uint& n [[buffer(7)]], uint gid [[thread_position_in_grid]])
{
    if (gid >= n) return;
    uint row = gid / (3u * C), rem = gid % (3u * C);
    uint ch = rem / 3u, k = rem % 3u;
    int ti = int(row * stride + k) - 1;
    dst[gid] = (ti < 0 || ti >= int(Tin)) ? 0.0f : src[ch * chStride + uint(ti) * tStride];
}
`
