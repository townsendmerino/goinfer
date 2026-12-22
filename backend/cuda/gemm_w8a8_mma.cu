// gemm_w8a8_mma.cu — gemv_w8a8_batched's contract from the tensor cores:
//   dst[m,n] = ((float)acc[m,n] * wScale[n]) * aScale[m] + bias[n]
// acc is an exact int32 sum of int8 products, so its value does not depend on the order it is accumulated in, and the epilogue is
// gemv_w8a8_batched's expression. The output therefore equals that kernel's, and decode's, bit for bit: a pass that must stay
// exact may take it. No overflow: a row of K products of at most 127 * 128 needs K > 132,000.
//
// TILE. 64 rows of M by 64 rows of W, 4 warps, each warp 64 x 16. A step stages 128 elements of both operands in shared memory,
// with the next step's loads issued before this step's arithmetic.
//
// PRECONDITION: K is a multiple of 32 (every load is a 16-byte vector; a step past K stages zeros).
//
// Regenerate with:  ./build_ptx.sh gemm_w8a8_mma

#define W8BM 64     // M rows per block
#define W8BN 64     // W rows per block
#define W8WARPS 4   // warps per block (128 threads)
#define W8STEP 32   // words of a row staged a step
#define W8PAD 4     // padding words on a staged row, so neighbouring rows start in different banks

__device__ __forceinline__ void mma_w8_m8n8k16_s32(int &d0, int &d1, unsigned int a, unsigned int b) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1}, {%2}, {%3}, {%0,%1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a), "r"(b));
}

extern "C" {

// W [N, Kdiv4] and A [M, Kdiv4]: four int8 a word. wScale [N], aScale [M], bias [N] or null, dst [M, N].
// grid: (ceil(N / 64), ceil(M / 64)) blocks x 128 threads.
__global__ void gemm_w8a8_mma(
    const int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ wScale,
    const float* __restrict__ aScale, const float* __restrict__ bias,
    int N, int Kdiv4, int M, float* __restrict__ dst, int accum)
{
    const int n0 = blockIdx.x * W8BN, m0 = blockIdx.y * W8BM;
    if (n0 >= N || m0 >= M) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 3, lr = lane >> 2;
    const int nWarp = n0 + warp * 16;
    extern __shared__ __align__(16) int sh[];
    int* Ash = sh;                              // [W8BM][W8STEP + W8PAD]
    int* Wsh = sh + W8BM * (W8STEP + W8PAD);    // [W8BN][W8STEP + W8PAD]
    int acc[8][2][2]; // [8-row tile of M][8-row tile of the warp's 16 rows of W][the MMA fragment's two columns]
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) acc[i][j][0] = acc[i][j][1] = 0;

    // A thread stages 4 of a block's 64 rows, one 16-byte vector of each.
    const int c4 = (lane & 7) << 2;
    int4 na[4], nw[4];
    auto load = [&](int k0) {
#pragma unroll
        for (int x = 0; x < 4; x++) {
            const int rr = warp * 16 + x * 4 + (lane >> 3);
            const long k = k0 + c4;
            na[x] = nw[x] = make_int4(0, 0, 0, 0);
            if (k < Kdiv4 && m0 + rr < M) na[x] = *reinterpret_cast<const int4*>(A + (long)(m0 + rr) * Kdiv4 + k);
            if (k < Kdiv4 && n0 + rr < N) nw[x] = *reinterpret_cast<const int4*>(W + (long)(n0 + rr) * Kdiv4 + k);
        }
    };
    load(0);
    for (int k0 = 0; k0 < Kdiv4; k0 += W8STEP) {
        __syncthreads();
#pragma unroll
        for (int x = 0; x < 4; x++) {
            const int at = (warp * 16 + x * 4 + (lane >> 3)) * (W8STEP + W8PAD) + c4;
            *reinterpret_cast<int4*>(&Ash[at]) = na[x];
            *reinterpret_cast<int4*>(&Wsh[at]) = nw[x];
        }
        __syncthreads();
        if (k0 + W8STEP < Kdiv4) load(k0 + W8STEP);
#pragma unroll
        for (int g = 0; g < W8STEP; g += 4) { // 16 elements, one MMA's k
            unsigned int wf[2];
#pragma unroll
            for (int j = 0; j < 2; j++) wf[j] = (unsigned int)Wsh[(warp * 16 + j * 8 + lr) * (W8STEP + W8PAD) + g + q];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const unsigned int af = (unsigned int)Ash[(i * 8 + lr) * (W8STEP + W8PAD) + g + q];
#pragma unroll
                for (int j = 0; j < 2; j++) mma_w8_m8n8k16_s32(acc[i][j][0], acc[i][j][1], af, wf[j]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int m = m0 + i * 8 + lr;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int n = nWarp + j * 8 + q * 2 + e;
                if (n >= N) continue;
                const float val = __fmaf_rn(__fmul_rn((float)acc[i][j][e], wScale[n]), aScale[m], (bias ? bias[n] : 0.f));
                const long o = (long)m * N + n;
                dst[o] = accum ? __fadd_rn(dst[o], val) : val;
            }
    }
}

} // extern "C"
