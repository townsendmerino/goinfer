// gemm_g32_exact.cu — tensor-core GEMMs for GGUF K-quant (Q4_K, Q5_K, Q6_K) and int8 weights under per-32 activations whose every
// output equals prefill_g32.cu's rows GEMV, and so decode's, bit for bit. gemm_g32_mma.cu is the faster, re-associated form
// for prompts past the fast-prefill floor; these serve the passes that must stay exact.
//
// THE FOLD. The integer sums of a rows GEMV are exact, so its result is fixed by the order of its float operations: each of a
// warp's 32 lanes folds its own blocks' terms (rowQ4K, rowsQ5K, rowsQ6K), then warpSum adds the 32 partials as a binary tree,
// lane l with l + 16, then + 8, down to + 1. Here one thread holds 16 outputs and runs all 32 lane folds one after another.
// Fold i is lane rev5(i)'s, so the tree is closed depth first and five saved partials hold it (closeFold). Keep both the lane
// map and the term order of a fold equal to the rows body's: TestGemmG32Exact_matchesRows compares every output's bits.
//
// The int8 kernel folds in another shape, described at gemm_w8a8_g32_exact.
//
// TILE (K-quants). 32 rows of M by 64 columns of N, 4 warps, each warp 32 x 16. blockIdx.x runs over M, so blocks that read the
// same weights are neighbours. Shared: one block's activation words and scales a row of M, and its weight words a column of N.
//
// Regenerate with:  ./build_ptx.sh gemm_g32_exact

#define ACTGROUP_DEVICE_ONLY
#include "actgroup.cu"

#define GXM 32       // M rows per block
#define GXN 64       // N columns per block
#define GXWARPS 4    // warps per block (128 threads)
#define GXASTR 20    // shared words an activation row takes: 16 of codes, 4 of scales and scaled sums
#define GXWSTR 12    // shared words a weight column takes: 8 of codes, 4 of scales
#define GXT (GXM / 8) // 8-row MMA tiles a warp covers

__device__ __forceinline__ void mma_gx_m8n8k16_s32(int &d0, int &d1, unsigned int a, unsigned int b) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1}, {%2}, {%3}, {%0,%1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a), "r"(b));
}

// Acc is one thread's 16 outputs: [8-row tile of M][8-column tile of N][the MMA fragment's two columns].
struct Acc {
    float v[GXT][2][2];
};

// foldLane is the rows body's lane that fold i of 0..31 runs.
__device__ __forceinline__ int foldLane(int i) { return (int)(__brev((unsigned int)i) >> 27); }

// closeFold adds fold i's partial `cur` into warpSum's tree: each trailing 1 bit of i closes a level, and the first 0 bit
// saves the partial at its level. After fold 31, cur is the sum of all 32.
template <int L>
__device__ __forceinline__ void closeFold(int i, Acc& cur, Acc (&saved)[5]) {
    if (!((i >> L) & 1)) {
        saved[L] = cur;
        return;
    }
#pragma unroll
    for (int x = 0; x < GXT; x++)
#pragma unroll
        for (int y = 0; y < 2; y++)
#pragma unroll
            for (int e = 0; e < 2; e++) cur.v[x][y][e] = __fadd_rn(saved[L].v[x][y][e], cur.v[x][y][e]);
    closeFold<L + 1>(i, cur, saved);
}
template <>
__device__ __forceinline__ void closeFold<5>(int, Acc&, Acc (&)[5]) {}

__device__ __forceinline__ void zeroAcc(Acc& a) {
#pragma unroll
    for (int x = 0; x < GXT; x++)
#pragma unroll
        for (int y = 0; y < 2; y++) a.v[x][y][0] = a.v[x][y][1] = 0.f;
}

// writeOutputs is the rows GEMV's epilogue for the thread's 16 outputs.
__device__ __forceinline__ void writeOutputs(const Acc& cur, const float* __restrict__ bias, int m0, int M, int nWarp, int N,
                                             int lr, int q, float* __restrict__ dst, int accum) {
#pragma unroll
    for (int x = 0; x < GXT; x++) {
        const int m = m0 + x * 8 + lr;
        if (m >= M) continue;
#pragma unroll
        for (int y = 0; y < 2; y++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int n = nWarp + y * 8 + q * 2 + e;
                if (n >= N) continue;
                const float val = __fadd_rn(cur.v[x][y][e], (bias ? bias[n] : 0.f));
                const long o = (long)m * N + n;
                dst[o] = accum ? __fadd_rn(dst[o], val) : val;
            }
    }
}

extern "C" {

// gemm_q4k_g32_exact: rowQ4K's fold. Lane 4·sub + j owns sub-block pair j of blocks sub, sub + 8, ...
// grid: (ceil(M / 32), ceil(N / 64)) blocks x 128 threads, as for the two kernels below.
__global__ void gemm_q4k_g32_exact(
    const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS,
    const float* __restrict__ bias, int N, int nSB, int M, float* __restrict__ dst, int accum)
{
    const int m0 = blockIdx.x * GXM, n0 = blockIdx.y * GXN;
    if (m0 >= M || n0 >= N) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, q = lane & 3, lr = lane >> 2;
    const int nWarp = n0 + warp * 16, Kw = nSB * 64, nG = nSB * 8;
    extern __shared__ __align__(16) int sh[];
    int* Ash = sh;                                       // [GXM][16 activation words, 2 scales, 2 scaled sums]
    unsigned int* Wsh = (unsigned int*)(sh + GXM * GXASTR); // [GXN][8 code words]
    Acc cur, saved[5];
    for (int i = 0; i < 32; i++) {
        const int l = foldLane(i), j = l & 3;
        zeroAcc(cur);
        for (int b = l >> 2; b < nSB; b += 8) {
            const int ar = m0 + (tid >> 2), aw = (tid & 3) << 2;
            int4 na = make_int4(0, 0, 0, 0);
            if (ar < M) na = *reinterpret_cast<const int4*>(A + (long)ar * Kw + (b << 6) + (j << 4) + aw);
            float2 ns = make_float2(0.f, 0.f), nu = ns;
            if (tid < GXM && m0 + tid < M) {
                const float* as = aS + (long)(m0 + tid) * 2 * nG + (b << 3) + (j << 1);
                ns = *reinterpret_cast<const float2*>(as);
                nu = *reinterpret_cast<const float2*>(as + nG);
            }
            uint4 hdr[2];
#pragma unroll
            for (int y = 0; y < 2; y++) {
                const int n = nWarp + y * 8 + lr;
                hdr[y] = n < N ? *reinterpret_cast<const uint4*>(W + ((long)n * nSB + b) * 36) : make_uint4(0u, 0u, 0u, 0u);
            }
            const int wn = nWarp + (lane >> 1);
            uint4 nc = make_uint4(0u, 0u, 0u, 0u);
            if (wn < N) nc = *reinterpret_cast<const uint4*>(W + ((long)wn * nSB + b) * 36 + 4 + (j << 3) + ((lane & 1) << 2));
            __syncthreads();
            int* ad = Ash + (tid >> 2) * GXASTR + aw;
            *reinterpret_cast<int4*>(ad) = na;
            if (tid < GXM) {
                int* sd = Ash + tid * GXASTR + 16;
                *reinterpret_cast<float4*>(sd) = make_float4(ns.x, ns.y, nu.x, nu.y);
            }
            unsigned int* wd = Wsh + (warp * 16 + (lane >> 1)) * GXWSTR + ((lane & 1) << 2);
            *reinterpret_cast<uint4*>(wd) = nc;
            __syncthreads();
            float sc[2][2][2], mn[2][2][2]; // [sub-block 2j or 2j + 1][column tile][fragment column]
            unsigned int wf[2][2][2];       // [sub-block][column tile][half of its 32 weights]
#pragma unroll
            for (int y = 0; y < 2; y++) {
                const float d = __half2float(__ushort_as_half((unsigned short)(hdr[y].x & 0xffffu)));
                const float dmin = __half2float(__ushort_as_half((unsigned short)(hdr[y].x >> 16)));
                unsigned int sp, mp;
                q4kPairScales(j, hdr[y], &sp, &mp);
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    // Lane lr read column nWarp + 8y + lr's header; the fragment's columns are 2q and 2q + 1.
                    const float s = __fmul_rn(d, (float)(int)((sp >> (h << 3)) & 0xffu));
                    const float m = -__fmul_rn(dmin, (float)(int)((mp >> (h << 3)) & 0xffu));
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        sc[h][y][e] = __shfl_sync(0xffffffffu, s, (q << 3) + (e << 2));
                        mn[h][y][e] = __shfl_sync(0xffffffffu, m, (q << 3) + (e << 2));
                    }
                }
#pragma unroll
                for (int t = 0; t < 2; t++) {
                    const unsigned int w = Wsh[(warp * 16 + y * 8 + lr) * GXWSTR + (t << 2) + q];
                    wf[0][y][t] = w & 0x0F0F0F0Fu;
                    wf[1][y][t] = (w >> 4) & 0x0F0F0F0Fu;
                }
            }
#pragma unroll
            for (int x = 0; x < GXT; x++) {
                const int* row = Ash + (x * 8 + lr) * GXASTR;
                const float4 su = *reinterpret_cast<const float4*>(row + 16);
#pragma unroll
                for (int y = 0; y < 2; y++) {
                    int lo[2] = {0, 0}, hi[2] = {0, 0};
                    mma_gx_m8n8k16_s32(lo[0], lo[1], (unsigned int)row[q], wf[0][y][0]);
                    mma_gx_m8n8k16_s32(lo[0], lo[1], (unsigned int)row[4 + q], wf[0][y][1]);
                    mma_gx_m8n8k16_s32(hi[0], hi[1], (unsigned int)row[8 + q], wf[1][y][0]);
                    mma_gx_m8n8k16_s32(hi[0], hi[1], (unsigned int)row[12 + q], wf[1][y][1]);
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        float f = cur.v[x][y][e];
                        f = __fmaf_rn((float)lo[e], __fmul_rn(sc[0][y][e], su.x), f);
                        f = __fmaf_rn((float)hi[e], __fmul_rn(sc[1][y][e], su.y), f);
                        f = __fmaf_rn(mn[0][y][e], su.z, f);
                        f = __fmaf_rn(mn[1][y][e], su.w, f);
                        cur.v[x][y][e] = f;
                    }
                }
            }
        }
        closeFold<0>(i, cur, saved);
    }
    writeOutputs(cur, bias, m0, M, nWarp, N, lr, q, dst, accum);
}

// gemm_q5k_g32_exact: rowsQ5K's fold. Lane 8·sub + 2j + h owns half h of sub-block pair j of blocks sub, sub + 4, ...: 16 weights
// of each sub-block, and one minimum.
__global__ void gemm_q5k_g32_exact(
    const unsigned int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ aS,
    const float* __restrict__ bias, int N, int nSB, int M, float* __restrict__ dst, int accum)
{
    const int m0 = blockIdx.x * GXM, n0 = blockIdx.y * GXN;
    if (m0 >= M || n0 >= N) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, q = lane & 3, lr = lane >> 2;
    const int nWarp = n0 + warp * 16, Kw = nSB * 64, nG = nSB * 8;
    extern __shared__ __align__(16) int sh[];
    int* Ash = sh;                    // [GXM][4 words of sub-block 2j, 4 of 2j + 1, their scales, half h's scaled sum]
    int* Wsh = sh + GXM * GXASTR;     // [GXN][4 code words, 4 fifth-bit words, d·scale of each sub-block, -dmin·minimum]
    Acc cur, saved[5];
    for (int i = 0; i < 32; i++) {
        const int l = foldLane(i), j = (l & 7) >> 1, h = l & 1, bit = j << 1;
        zeroAcc(cur);
        for (int b = l >> 3; b < nSB; b += 4) {
            int4 na = make_int4(0, 0, 0, 0);
            if ((tid >> 1) < GXM && m0 + (tid >> 1) < M)
                na = *reinterpret_cast<const int4*>(A + (long)(m0 + (tid >> 1)) * Kw + (b << 6) + (j << 4) + ((tid & 1) << 3) + (h << 2));
            float4 ns = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tid < GXM && m0 + tid < M) {
                const float* as = aS + (long)(m0 + tid) * 2 * nG + (b << 3) + (j << 1);
                ns = make_float4(as[0], as[1], as[nG + h], 0.f);
            }
            const int wn = nWarp + (lane >> 1);
            uint4 nc = make_uint4(0u, 0u, 0u, 0u), hdr = nc;
            if (wn < N) {
                const unsigned int* blk = W + ((long)wn * nSB + b) * 44;
                nc = *reinterpret_cast<const uint4*>((lane & 1) ? blk + 4 + (h << 2) : blk + 12 + (j << 3) + (h << 2));
                if (!(lane & 1)) hdr = *reinterpret_cast<const uint4*>(blk);
            }
            const float d = __half2float(__ushort_as_half((unsigned short)(hdr.x & 0xffffu)));
            const float dmin = __half2float(__ushort_as_half((unsigned short)(hdr.x >> 16)));
            unsigned int sp, mp;
            q4kPairScales(j, hdr, &sp, &mp);
            const float4 nd = make_float4(__fmul_rn(d, (float)(int)(sp & 0xffu)), __fmul_rn(d, (float)(int)((sp >> 8) & 0xffu)),
                                          -__fmul_rn(dmin, (float)(int)((mp >> (h << 3)) & 0xffu)), 0.f);
            __syncthreads();
            if (tid < 2 * GXM) {
                int* ad = Ash + (tid >> 1) * GXASTR + ((tid & 1) << 2);
                *reinterpret_cast<int4*>(ad) = na;
            }
            if (tid < GXM) {
                int* sd = Ash + tid * GXASTR + 8;
                *reinterpret_cast<float4*>(sd) = ns;
            }
            int* wd = Wsh + (warp * 16 + (lane >> 1)) * GXWSTR;
            *reinterpret_cast<uint4*>(wd + ((lane & 1) << 2)) = nc;
            if (!(lane & 1)) *reinterpret_cast<float4*>(wd + 8) = nd;
            __syncthreads();
            unsigned int wf[2][2]; // [sub-block][column tile]
            float4 sc[2][2];       // [column tile][fragment column]
#pragma unroll
            for (int y = 0; y < 2; y++) {
                const int* wr = Wsh + (warp * 16 + y * 8 + lr) * GXWSTR;
                wf[0][y] = (unsigned int)q5kLo((unsigned int)wr[q], (unsigned int)wr[4 + q], bit);
                wf[1][y] = (unsigned int)q5kHi((unsigned int)wr[q], (unsigned int)wr[4 + q], bit + 1);
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int* cr = Wsh + (warp * 16 + y * 8 + q * 2 + e) * GXWSTR;
                    sc[y][e] = *reinterpret_cast<const float4*>(cr + 8);
                }
            }
#pragma unroll
            for (int x = 0; x < GXT; x++) {
                const int* row = Ash + (x * 8 + lr) * GXASTR;
                const float4 su = *reinterpret_cast<const float4*>(row + 8);
#pragma unroll
                for (int y = 0; y < 2; y++) {
                    int lo[2] = {0, 0}, hi[2] = {0, 0};
                    mma_gx_m8n8k16_s32(lo[0], lo[1], (unsigned int)row[q], wf[0][y]);
                    mma_gx_m8n8k16_s32(hi[0], hi[1], (unsigned int)row[4 + q], wf[1][y]);
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        float f = cur.v[x][y][e];
                        f = __fmaf_rn((float)lo[e], __fmul_rn(sc[y][e].x, su.x), f);
                        f = __fmaf_rn((float)hi[e], __fmul_rn(sc[y][e].y, su.y), f);
                        f = __fmaf_rn(sc[y][e].z, su.z, f);
                        cur.v[x][y][e] = f;
                    }
                }
            }
        }
        closeFold<0>(i, cur, saved);
    }
    writeOutputs(cur, bias, m0, M, nWarp, N, lr, q, dst, accum);
}

// gemm_q6k_g32_exact: rowsQ6K's fold over the planes (codes, high bits, scales, d) of the whole weight. Lane 8·sub + 4·hh + qq
// owns 8 weights of each of four sub-blocks in half hh of blocks sub, sub + 4, ... A term is an 8-weight sum, so lanes past the
// first two of an MMA's k = 16 fragment pass zeros.
__global__ void gemm_q6k_g32_exact(
    const unsigned int* __restrict__ Wu, const int* __restrict__ A, const float* __restrict__ aS,
    const float* __restrict__ bias, int N, int nSB, int M, float* __restrict__ dst, int accum)
{
    const int m0 = blockIdx.x * GXM, n0 = blockIdx.y * GXN;
    if (m0 >= M || n0 >= N) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, q = lane & 3, lr = lane >> 2;
    const int nWarp = n0 + warp * 16, Kw = nSB * 64, nG = nSB * 8;
    const unsigned char* W = reinterpret_cast<const unsigned char*>(Wu);
    const long T = (long)N * nSB;
    const unsigned char* qhp = W + 128 * T;
    const unsigned char* scp = W + 192 * T;
    const unsigned short* dp = reinterpret_cast<const unsigned short*>(W + 208 * T);
    extern __shared__ __align__(16) int sh[];
    int* Ash = sh;                 // [GXM][2 words of each of 4 sub-blocks, their 4 scales]
    int* Wsh = sh + GXM * GXASTR;  // [GXN][4 code words, 2 high-bit words, 2 scale words, d]
    Acc cur, saved[5];
    for (int i = 0; i < 32; i++) {
        const int l = foldLane(i), hh = (l >> 2) & 1, qq = l & 3, is = qq >> 1;
        zeroAcc(cur);
        for (int b = l >> 3; b < nSB; b += 4) {
            const int ar = m0 + (tid >> 2);
            int2 na = make_int2(0, 0);
            if (ar < M) na = *reinterpret_cast<const int2*>(A + (long)ar * Kw + (b << 6) + (hh << 5) + (qq << 1) + ((tid & 3) << 3));
            float4 ns = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tid < GXM && m0 + tid < M) ns = *reinterpret_cast<const float4*>(aS + (long)(m0 + tid) * 2 * nG + (b << 3) + (hh << 2));
            uint2 nw[2];
#pragma unroll
            for (int z = 0; z < 2; z++) {
                const int it = lane + z * 32, n = nWarp + (it >> 2), part = it & 3;
                const long nb = (long)n * nSB + b;
                const unsigned char* low = W + nb * 128 + (hh << 6) + (qq << 3) + (part << 5);
                const unsigned char* high = qhp + nb * 64 + (hh << 5) + (qq << 3);
                const unsigned char* scale = scp + nb * 16 + (hh << 3);
                const unsigned char* p = part < 2 ? low : part == 2 ? high : scale;
                nw[z] = n < N ? *reinterpret_cast<const uint2*>(p) : make_uint2(0u, 0u);
            }
            float nd = 0.f;
            if (lane < 16 && nWarp + lane < N) nd = __half2float(__ushort_as_half(dp[(long)(nWarp + lane) * nSB + b]));
            __syncthreads();
            int* ad = Ash + (tid >> 2) * GXASTR + ((tid & 3) << 1);
            *reinterpret_cast<int2*>(ad) = na;
            if (tid < GXM) {
                int* sd = Ash + tid * GXASTR + 8;
                *reinterpret_cast<float4*>(sd) = ns;
            }
#pragma unroll
            for (int z = 0; z < 2; z++) {
                const int it = lane + z * 32;
                int* wd = Wsh + (warp * 16 + (it >> 2)) * GXWSTR + ((it & 3) << 1);
                *reinterpret_cast<uint2*>(wd) = nw[z];
            }
            if (lane < 16) reinterpret_cast<float*>(Wsh)[(warp * 16 + lane) * GXWSTR + 8] = nd;
            __syncthreads();
            unsigned int wf[4][2]; // [sub-block][column tile]
            int sc[4][2][2];       // [sub-block][column tile][fragment column]
            float d[2][2];
#pragma unroll
            for (int y = 0; y < 2; y++) {
                unsigned int c0 = 0u, c1 = 0u, hb = 0u;
                const int* wr = Wsh + (warp * 16 + y * 8 + lr) * GXWSTR;
                if (q < 2) {
                    c0 = (unsigned int)wr[q];
                    c1 = (unsigned int)wr[2 + q];
                    hb = (unsigned int)wr[4 + q];
                }
                wf[0][y] = q < 2 ? __vsub4((c0 & 0x0F0F0F0Fu) | ((hb & 0x03030303u) << 4), 0x20202020u) : 0u;
                wf[1][y] = q < 2 ? __vsub4((c1 & 0x0F0F0F0Fu) | (((hb >> 2) & 0x03030303u) << 4), 0x20202020u) : 0u;
                wf[2][y] = q < 2 ? __vsub4(((c0 >> 4) & 0x0F0F0F0Fu) | (((hb >> 4) & 0x03030303u) << 4), 0x20202020u) : 0u;
                wf[3][y] = q < 2 ? __vsub4(((c1 >> 4) & 0x0F0F0F0Fu) | (((hb >> 6) & 0x03030303u) << 4), 0x20202020u) : 0u;
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int* cr = Wsh + (warp * 16 + y * 8 + q * 2 + e) * GXWSTR;
                    const uint2 sw = *reinterpret_cast<const uint2*>(cr + 6);
                    sc[0][y][e] = (int)(signed char)((sw.x >> (is << 3)) & 0xffu);
                    sc[1][y][e] = (int)(signed char)((sw.x >> ((is + 2) << 3)) & 0xffu);
                    sc[2][y][e] = (int)(signed char)((sw.y >> (is << 3)) & 0xffu);
                    sc[3][y][e] = (int)(signed char)((sw.y >> ((is + 2) << 3)) & 0xffu);
                    d[y][e] = *reinterpret_cast<const float*>(cr + 8);
                }
            }
#pragma unroll
            for (int x = 0; x < GXT; x++) {
                const int* row = Ash + (x * 8 + lr) * GXASTR;
                const float4 su = *reinterpret_cast<const float4*>(row + 8);
                const float sv[4] = {su.x, su.y, su.z, su.w};
#pragma unroll
                for (int g = 0; g < 4; g++) {
                    const unsigned int a = q < 2 ? (unsigned int)row[g * 2 + q] : 0u;
#pragma unroll
                    for (int y = 0; y < 2; y++) {
                        int p[2] = {0, 0};
                        mma_gx_m8n8k16_s32(p[0], p[1], a, wf[g][y]);
#pragma unroll
                        for (int e = 0; e < 2; e++)
                            cur.v[x][y][e] = __fmaf_rn((float)(sc[g][y][e] * p[e]), __fmul_rn(d[y][e], sv[g]), cur.v[x][y][e]);
                    }
                }
            }
        }
        closeFold<0>(i, cur, saved);
    }
    writeOutputs(cur, bias, m0, M, nWarp, N, lr, q, dst, accum);
}

// gemm_w8a8_g32_exact: rowW8g32's fold, a term for every word of 4 weights: lane l's are words l, l + 32, ...
//
// An MMA sums k = 16, four words. To keep the words apart, the 8 rows of its A fragment are 2 rows of M by those 4 words, each
// fragment row zero but for its own word: a thread at fragment row lr holds output row lr >> 2 of the pair and word lr & 3. The
// thread keeps 8 partials an output, lanes 4·g + (lr & 3) for g of 0..7, so a step of 32 words advances every lane once, in the
// rows body's order. warpSum's first three levels then join a thread's partials and its last two join 4 threads.
//
// The product accumulates onto GYMAGIC, 1.5 * 2^23 as a float's bits: for a sum under 2^22 (a word's is under 2^16) those bits
// plus the sum are the bits of 12582912 + sum, so one subtraction gives the exact (float)sum.
//
// TILE. GYM rows of M by GYN of N, GYWARPS warps, each GYX x GYY MMA tiles of 2 x 8. The next step's loads are issued before
// this step's arithmetic. grid: (ceil(M / GYM), ceil(N / GYN)) blocks.
//
// PRECONDITION: K is a multiple of 64 (16-byte loads of codes and of scales; a step past K stages zeros).
#define GYM 16      // M rows per block
#define GYN 32      // N columns per block
#define GYWARPS 4   // warps per block (128 threads)
#define GYX 4       // MMA tiles a warp covers along M, 2 rows each
#define GYY 2       // and along N, 8 columns each
#define GYSTR 36    // shared words a staged row takes: 32 of codes, 4 of scales (activations) or padding (weights)
#define GYWN (GYN / (GYY * 8)) // warps side by side along N
#define GYT (GYWARPS * 32)
#define GYA (GYM * 8 / GYT)    // 16-byte vectors of a step's activations a thread stages
#define GYW (GYN * 8 / GYT)    // and of its weights
#define GYMAGIC 0x4B400000
__global__ void gemm_w8a8_g32_exact(
    const int* __restrict__ W, const int* __restrict__ A, const float* __restrict__ wScale, const float* __restrict__ aS,
    const float* __restrict__ bias, int N, int Kdiv4, int M, float* __restrict__ dst, int accum)
{
    const int m0 = blockIdx.x * GYM, n0 = blockIdx.y * GYN;
    if (m0 >= M || n0 >= N) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, q = lane & 3, lr = lane >> 2;
    const int mWarp = (warp / GYWN) * GYX * 2 + (lr >> 2), nWarp = (warp % GYWN) * GYY * 8; // the thread's first row, the warp's first column
    extern __shared__ __align__(16) int sh[];
    int* Ash = sh;               // [GYM][32 activation words, their 4 scales]
    int* Wsh = sh + GYM * GYSTR; // [GYN][32 weight words, padding]
    float part[8][GYX][GYY][2];  // [g][M tile][N tile][the MMA fragment's two columns]
#pragma unroll
    for (int g = 0; g < 8; g++)
#pragma unroll
        for (int x = 0; x < GYX; x++)
#pragma unroll
            for (int y = 0; y < GYY; y++) part[g][x][y][0] = part[g][x][y][1] = 0.f;

    int4 na[GYA], nw[GYW];
    float4 ns;
    auto load = [&](int k0) {
#pragma unroll
        for (int z = 0; z < GYA; z++) {
            const int it = tid + z * GYT, m = m0 + (it >> 3), k = k0 + ((it & 7) << 2);
            na[z] = make_int4(0, 0, 0, 0);
            if (m < M && k < Kdiv4) na[z] = *reinterpret_cast<const int4*>(A + (long)m * Kdiv4 + k);
        }
#pragma unroll
        for (int z = 0; z < GYW; z++) {
            const int it = tid + z * GYT, n = n0 + (it >> 3), k = k0 + ((it & 7) << 2);
            nw[z] = make_int4(0, 0, 0, 0);
            if (n < N && k < Kdiv4) nw[z] = *reinterpret_cast<const int4*>(W + (long)n * Kdiv4 + k);
        }
        // A row's scales are Kdiv4 / 4 floats apart: its Kdiv4 / 8 scales, then as many scaled sums (quantG32).
        ns = make_float4(0.f, 0.f, 0.f, 0.f);
        if (tid < GYM && m0 + tid < M) {
            const float* p = aS + (long)(m0 + tid) * (Kdiv4 >> 2) + (k0 >> 3);
            const float2 lo = *reinterpret_cast<const float2*>(p);
            float2 hi = make_float2(0.f, 0.f);
            if (k0 + 16 < Kdiv4) hi = *reinterpret_cast<const float2*>(p + 2);
            ns = make_float4(lo.x, lo.y, hi.x, hi.y);
        }
    };
    load(0);
    for (int k0 = 0; k0 < Kdiv4; k0 += 32) {
        __syncthreads();
#pragma unroll
        for (int z = 0; z < GYA; z++) {
            const int it = tid + z * GYT;
            int* ad = Ash + (it >> 3) * GYSTR + ((it & 7) << 2);
            *reinterpret_cast<int4*>(ad) = na[z];
        }
#pragma unroll
        for (int z = 0; z < GYW; z++) {
            const int it = tid + z * GYT;
            int* wd = Wsh + (it >> 3) * GYSTR + ((it & 7) << 2);
            *reinterpret_cast<int4*>(wd) = nw[z];
        }
        if (tid < GYM) {
            int* sd = Ash + tid * GYSTR + 32;
            *reinterpret_cast<float4*>(sd) = ns;
        }
        __syncthreads();
        if (k0 + 32 < Kdiv4) load(k0 + 32);
        float sc[GYX][4];
#pragma unroll
        for (int x = 0; x < GYX; x++) {
            const int* row = Ash + (mWarp + x * 2) * GYSTR;
            const float4 s = *reinterpret_cast<const float4*>(row + 32);
            sc[x][0] = s.x;
            sc[x][1] = s.y;
            sc[x][2] = s.z;
            sc[x][3] = s.w;
        }
#pragma unroll
        for (int g = 0; g < 8; g++) {
            unsigned int wf[GYY];
#pragma unroll
            for (int y = 0; y < GYY; y++) wf[y] = (unsigned int)Wsh[(nWarp + y * 8 + lr) * GYSTR + g * 4 + q];
#pragma unroll
            for (int x = 0; x < GYX; x++) {
                const unsigned int af = q == (lr & 3) ? (unsigned int)Ash[(mWarp + x * 2) * GYSTR + g * 4 + q] : 0u;
#pragma unroll
                for (int y = 0; y < GYY; y++) {
                    int p[2] = {GYMAGIC, GYMAGIC};
                    mma_gx_m8n8k16_s32(p[0], p[1], af, wf[y]);
#pragma unroll
                    for (int e = 0; e < 2; e++)
                        part[g][x][y][e] = __fmaf_rn(__fsub_rn(__int_as_float(p[e]), 12582912.f), sc[x][g >> 1], part[g][x][y][e]);
                }
            }
        }
    }
#pragma unroll
    for (int x = 0; x < GYX; x++)
#pragma unroll
        for (int y = 0; y < GYY; y++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                float t[4];
#pragma unroll
                for (int g = 0; g < 4; g++) t[g] = __fadd_rn(part[g][x][y][e], part[g + 4][x][y][e]);
                float f = __fadd_rn(__fadd_rn(t[0], t[2]), __fadd_rn(t[1], t[3]));
                f = __fadd_rn(f, __shfl_down_sync(0xffffffffu, f, 8));
                f = __fadd_rn(f, __shfl_down_sync(0xffffffffu, f, 4));
                const int m = m0 + mWarp + x * 2, n = n0 + nWarp + y * 8 + q * 2 + e;
                if ((lr & 3) == 0 && m < M && n < N) {
                    const float val = __fmaf_rn(f, wScale[n], (bias ? bias[n] : 0.f));
                    const long o = (long)m * N + n;
                    dst[o] = accum ? __fadd_rn(dst[o], val) : val;
                }
            }
}

} // extern "C"
