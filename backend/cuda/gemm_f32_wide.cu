// gemm_f32_wide.cu — the towers' f32 projection in 128x128 output tiles: out[M][N] = A[M][K] · W[N][K]ᵀ + bias, or out += that with accum set.
//
// It is vit.cu's gemm_f32_bias and gemm_f32_bias_add with a tile twice as wide each way. An operand row is read from device memory once per tile along the
// other side, and at an encoder's shapes that reading is what takes the time: twice the side halves it. Each output is still one chain of
// fused multiply-adds in rising k, then the bias, then the accumulate, so it equals the 64x64 kernels' bit for bit (TestTowerGEMMWide_bitsMatchNarrow).
//
// K must be a multiple of 16 and both operands start on a 16-byte boundary. M and N are free: rows past them are staged as zeros and not stored.
// Every float multiply and add is an explicit intrinsic (kernel_fma_lint_test.go).
//
// Regenerate with:  ./build_ptx.sh gemm_f32_wide

#define GW_T 128  // the tile's side; gemmWideTile in internal/towers/tower_base.go
#define GW_K 16   // columns staged a step
#define GW_LD 130 // a staged column's stride: GW_T and 2 of padding, so the four columns one vector load fills lie in different banks

extern "C" __global__ void __launch_bounds__(256) gemm_f32_wide(const float* __restrict__ A, const float* __restrict__ W, const float* __restrict__ bias,
                                                                float* __restrict__ out, int M, int N, int K, int accum)
{
    __shared__ __align__(8) float As[GW_K * GW_LD]; // [k][row]
    __shared__ __align__(8) float Ws[GW_K * GW_LD];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int m0 = blockIdx.y * GW_T, n0 = blockIdx.x * GW_T;

    // A thread holds rows 8 ty .. 8 ty + 7 by columns 2 tx + 32 j and the one after, j < 4.
    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;

    for (int k0 = 0; k0 < K; k0 += GW_K) {
#pragma unroll
        for (int v = tid; v < GW_T * GW_K / 4; v += 256) {
            const int r = v >> 2, c = (v & 3) * 4;
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f), w = a;
            if (m0 + r < M) a = *reinterpret_cast<const float4*>(A + (long)(m0 + r) * K + k0 + c);
            if (n0 + r < N) w = *reinterpret_cast<const float4*>(W + (long)(n0 + r) * K + k0 + c);
            As[c * GW_LD + r] = a.x;
            As[(c + 1) * GW_LD + r] = a.y;
            As[(c + 2) * GW_LD + r] = a.z;
            As[(c + 3) * GW_LD + r] = a.w;
            Ws[c * GW_LD + r] = w.x;
            Ws[(c + 1) * GW_LD + r] = w.y;
            Ws[(c + 2) * GW_LD + r] = w.z;
            Ws[(c + 3) * GW_LD + r] = w.w;
        }
        __syncthreads();
#pragma unroll 4
        for (int k = 0; k < GW_K; ++k) {
            float a[8], w[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 x = *reinterpret_cast<const float2*>(&As[k * GW_LD + ty * 8 + i * 2]);
                const float2 y = *reinterpret_cast<const float2*>(&Ws[k * GW_LD + tx * 2 + i * 32]);
                a[2 * i] = x.x;
                a[2 * i + 1] = x.y;
                w[2 * i] = y.x;
                w[2 * i + 1] = y.y;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = __fmaf_rn(a[i], w[j], acc[i][j]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = m0 + ty * 8 + i;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = n0 + tx * 2 + (j >> 1) * 32 + (j & 1);
            if (n >= N) continue;
            const float v = __fadd_rn(acc[i][j], bias[n]);
            float* o = out + (long)m * N + n;
            *o = accum ? __fadd_rn(*o, v) : v;
        }
    }
}
