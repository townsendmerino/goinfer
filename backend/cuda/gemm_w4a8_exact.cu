#include <cuda_fp16.h>

// gemm_w4a8_exact: tensor-core int4xint8 GEMM with group scales whose every output equals gemv_w4a8_rn's, and so decode's, bit for
// bit. gemm_w4a8_mma is the faster, re-associated form for prompts past the fast-prefill floor; this one serves the passes that must
// stay exact.
//
// THE FOLD. gemv_w4a8_rn's integer sums are exact, so its result is fixed by the order of its float operations: lane l folds the sums
// of weight words l, l + 32, l + 64, ... (8 elements each) with one fused multiply-add a word, then the 32 partials add as a binary
// tree, l with l + 16, then + 8, down to + 1. Here one thread holds 4 outputs and all 32 partials of each.
//
// THE WORD SUMS. m16n8k8 f16 with an f32 result sums 8 products, a word's own. The PTX ISA leaves the order of that sum open but
// promises at least single precision, and every value in it is an integer of magnitude 8,192 or less, so it is the integer sum in
// any order. A zero sum may take either sign: a partial starts at +0 and a rounded sum of +0 and a zero is +0, so the sign is lost.
//
// FRAGMENTS, with q = lane % 4 and lr = lane / 4:
//   A 16x8 f16 row-major : rows lr and lr + 8, the element pair q of the word.
//   B 8x8 f16 col-major  : column lr (a weight row n), the same pair.
//   C 16x8 f32           : rows lr and lr + 8, columns 2q and 2q + 1.
// Pair q is the word's nibbles q and q + 4 (permuteFast, kernels.go, puts elements 0..3 in its low nibbles and 4..7 in its high ones),
// so elements (q >> 1) and (q >> 1) + 2, plus 4 when q is odd.
//
// TILE. 16 rows of M by 32 columns of N, 4 warps, each 16 x 8. blockIdx.x runs over M, so blocks that read the same weights are
// neighbours.
//
// SHARED MEMORY, for a step of 32 weight words, written so that a lane reads whole vectors of nothing but its own fragments:
//   activations [32 lanes][X4ASTR] : word g holds word g's four codes, row lr's in bytes 0 and 2 and row lr + 8's in bytes 1 and 3.
//   weights     [32 columns / 8][32 lanes][X4WSTR] : word v holds the pairs of words 4v .. 4v + 3, word 4v + z's at nibbles z and z + 4.
//   scales      [32 columns][4] : the column's eight f16 group scales.
// The strides' padding puts the vectors a warp reads together in distinct banks.
//
// PRECONDITION: K is a multiple of 32. A step past K folds zeros, which leave the partials' bits as they are.
//
// Regenerate with:  ./build_ptx.sh gemm_w4a8_exact

#define X4M 16      // M rows per block
#define X4N 32      // N columns per block
#define X4WARPS 4
#define X4STEP 32   // weight words staged per shared-memory pass, one for each lane of the fold
#define X4ASTR 36   // shared words a lane's activations take
#define X4WSTR 12   // shared words a lane's weights take

#define X4LO8 0x00FF00FFu
#define X4LO4 0x0F0F0F0Fu

__device__ __forceinline__ void mma_m16n8k8_f32(float (&d)[4], unsigned int a0, unsigned int a1, unsigned int b) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(b), "f"(0.f), "f"(0.f), "f"(0.f), "f"(0.f));
}

__device__ __forceinline__ unsigned int addHalf2(unsigned int a, unsigned int b) {
    unsigned int d;
    asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

// codes2 is the f16 pair of the signed bytes 0 and 2 of w, nibs2 that of the nibbles 0 and 4 less 8. An f16 from 1,024 to 2,047 holds an
// integer in its low 10 bits, so merging the bits of 0x6600 with an unsigned code gives 1,536 plus the code, and one exact subtraction
// takes off the 1,536 and the code's bias (128, which the XOR adds to a signed byte, or 8).
__device__ __forceinline__ unsigned int codes2(unsigned int w) { return addHalf2((w & X4LO8) ^ 0x66806680u, 0xE680E680u); }
__device__ __forceinline__ unsigned int nibs2(unsigned int w) { return addHalf2((w & 0x000F000Fu) | 0x66006600u, 0xE608E608u); }

__device__ __forceinline__ unsigned int at4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// groupScales4 reads one weight row's four f16 scales from group g on, zero past the row's Kgroups. `aligned`: Kgroups is a multiple of
// 4, so the four sit in one aligned 8-byte vector.
__device__ __forceinline__ uint2 groupScales4(const __half* __restrict__ row, int g, int Kgroups, bool aligned) {
    if (aligned) return *reinterpret_cast<const uint2*>(row + g);
    const unsigned short* p = reinterpret_cast<const unsigned short*>(row) + g;
    unsigned int v[4];
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] = g + i < Kgroups ? (unsigned int)p[i] : 0u;
    return make_uint2(v[0] | (v[1] << 16), v[2] | (v[3] << 16));
}

// Partials is one thread's lane partials: [the fold's lane][rows lr and lr + 8, columns 2q and 2q + 1].
struct Partials {
    float v[X4STEP][4];
};

// WordFold folds weight words G .. 31 of a step. It is a recursion so that every index is a constant and the partials stay in registers;
// the compiler leaves a loop this large rolled, with the partials in local memory.
template <int G>
struct WordFold {
    static __device__ __forceinline__ void run(const int* al, const int* wl, const uint4 (&scales)[2], Partials& p, uint4& a, uint4& w, float (&s)[2]) {
        if ((G & 3) == 0) {
            a = *reinterpret_cast<const uint4*>(al + G);
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const unsigned int two = at4(scales[e], G >> 3);
                s[e] = __half2float(__ushort_as_half((unsigned short)((G & 4) ? two >> 16 : two & 0xffffu)));
            }
        }
        if ((G & 15) == 0) w = *reinterpret_cast<const uint4*>(wl + (G >> 2));
        const unsigned int codes = at4(a, G & 3);
        float d[4];
        mma_m16n8k8_f32(d, codes2(codes), codes2(codes >> 8), nibs2(at4(w, (G >> 2) & 3) >> (4 * (G & 3))));
#pragma unroll
        for (int o = 0; o < 4; o++) p.v[G][o] = __fmaf_rn(d[o], s[o & 1], p.v[G][o]);
        WordFold<G + 1>::run(al, wl, scales, p, a, w, s);
    }
};
template <>
struct WordFold<X4STEP> {
    static __device__ __forceinline__ void run(const int*, const int*, const uint4 (&)[2], Partials&, uint4&, uint4&, float (&)[2]) {}
};

extern "C" __global__ void gemm_w4a8_exact(
    const unsigned int* __restrict__ W, const int* __restrict__ A, const __half* __restrict__ gs,
    const float* __restrict__ aScale, const float* __restrict__ bias,
    int N, int Kwords, int Kgroups, int M, float* __restrict__ dst, int accum)
{
    const int m0 = blockIdx.x * X4M, n0 = blockIdx.y * X4N;
    if (m0 >= M || n0 >= N) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, q = lane & 3, lr = lane >> 2;
    const int aWords = 2 * Kwords;                 // activation words per row (4 codes each)
    const bool scalesAligned = (Kgroups & 3) == 0; // four scales then sit in one aligned 8-byte vector
    extern __shared__ __align__(16) int sh[];
    int* Ash = sh;
    int* Wsh = Ash + 32 * X4ASTR;
    int* Ssh = Wsh + X4N * 4 * X4WSTR;

    // Of each step a thread stages activation rows ar and ar + 8 at words 4 ac .. 4 ac + 3, weight rows wr and wr + 16 at words
    // 4 wc .. 4 wc + 3, and, in the block's first two warps, half of weight row sr's scales.
    const int ar = tid >> 4, ac = tid & 15, wr = tid >> 3, wc = tid & 7, sr = tid >> 1, sc = tid & 1;
    uint4 act[2], wgt[2];
    uint2 scl;
    auto fetch = [&](int k0) { // k0: the step's first weight word
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int m = m0 + ar + 8 * h, ka = 2 * k0 + (ac << 2);
            act[h] = make_uint4(0u, 0u, 0u, 0u);
            if (m < M && ka < aWords) act[h] = *reinterpret_cast<const uint4*>(A + (long)m * aWords + ka);
            const int n = n0 + wr + 16 * h, kw = k0 + (wc << 2);
            wgt[h] = make_uint4(0u, 0u, 0u, 0u);
            if (n < N && kw < Kwords) wgt[h] = *reinterpret_cast<const uint4*>(W + (long)n * Kwords + kw);
        }
        const int n = n0 + sr, g = (k0 >> 2) + (sc << 2);
        scl = make_uint2(0u, 0u);
        if (sr < X4N && n < N && g < Kgroups) scl = groupScales4(gs + (long)n * Kgroups, g, Kgroups, scalesAligned);
    };

    Partials p;
#pragma unroll
    for (int g = 0; g < X4STEP; g++) p.v[g][0] = p.v[g][1] = p.v[g][2] = p.v[g][3] = 0.f;

    fetch(0);
    for (int k0 = 0; k0 < Kwords; k0 += X4STEP) {
        __syncthreads();
        {
            // Two rows' two words become lanes q = 0..3's words g and g + 1: bytes (q >> 1) and (q >> 1) + 2 of the word's half q & 1.
            const uint4 r = act[0], t = act[1];
            int* d = Ash + ar * 4 * X4ASTR + (ac << 1);
            *reinterpret_cast<uint2*>(d) = make_uint2((r.x & X4LO8) | ((t.x & X4LO8) << 8), (r.z & X4LO8) | ((t.z & X4LO8) << 8));
            d += X4ASTR;
            *reinterpret_cast<uint2*>(d) = make_uint2((r.y & X4LO8) | ((t.y & X4LO8) << 8), (r.w & X4LO8) | ((t.w & X4LO8) << 8));
            d += X4ASTR;
            *reinterpret_cast<uint2*>(d) = make_uint2(((r.x >> 8) & X4LO8) | (t.x & ~X4LO8), ((r.z >> 8) & X4LO8) | (t.z & ~X4LO8));
            d += X4ASTR;
            *reinterpret_cast<uint2*>(d) = make_uint2(((r.y >> 8) & X4LO8) | (t.y & ~X4LO8), ((r.w >> 8) & X4LO8) | (t.w & ~X4LO8));
        }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            // Four words become lanes q = 0..3's word wc: a 4 x 4 transpose of the nibbles in each 16-bit half.
            const uint4 w = wgt[h];
            const unsigned int e0 = (w.x & X4LO4) | ((w.y & X4LO4) << 4), o0 = ((w.x >> 4) & X4LO4) | (w.y & ~X4LO4);
            const unsigned int e1 = (w.z & X4LO4) | ((w.w & X4LO4) << 4), o1 = ((w.z >> 4) & X4LO4) | (w.w & ~X4LO4);
            int* d = Wsh + (wr + 16 * h) * 4 * X4WSTR + wc;
            d[0] = (int)((e0 & X4LO8) | ((e1 & X4LO8) << 8));
            d[X4WSTR] = (int)((o0 & X4LO8) | ((o1 & X4LO8) << 8));
            d[2 * X4WSTR] = (int)(((e0 >> 8) & X4LO8) | (e1 & ~X4LO8));
            d[3 * X4WSTR] = (int)(((o0 >> 8) & X4LO8) | (o1 & ~X4LO8));
        }
        if (sr < X4N) {
            int* d = Ssh + tid * 2;
            *reinterpret_cast<uint2*>(d) = scl;
        }
        __syncthreads();
        if (k0 + X4STEP < Kwords) fetch(k0 + X4STEP);

        const uint4* sl = reinterpret_cast<const uint4*>(Ssh) + warp * 8 + q * 2;
        const uint4 scales[2] = {sl[0], sl[1]};
        const int* al = Ash + lane * X4ASTR;
        const int* wl = Wsh + tid * X4WSTR;
        uint4 a, w;
        float s[2];
        WordFold<0>::run(al, wl, scales, p, a, w, s);
    }

    // Epilogue: the lanes' tree, then the activation scale, bias and optional accumulate as gemv_w4a8_rn's.
#pragma unroll
    for (int o = 0; o < 4; o++) {
        float t[X4STEP / 2];
#pragma unroll
        for (int g = 0; g < 16; g++) t[g] = __fadd_rn(p.v[g][o], p.v[g + 16][o]);
#pragma unroll
        for (int g = 0; g < 8; g++) t[g] = __fadd_rn(t[g], t[g + 8]);
#pragma unroll
        for (int g = 0; g < 4; g++) t[g] = __fadd_rn(t[g], t[g + 4]);
        const float f = __fadd_rn(__fadd_rn(t[0], t[2]), __fadd_rn(t[1], t[3]));
        const int m = m0 + lr + ((o >> 1) << 3), n = n0 + warp * 8 + q * 2 + (o & 1);
        if (m < M && n < N) {
            const float val = __fmaf_rn(f, aScale[m], (bias ? bias[n] : 0.f));
            const long i = (long)m * N + n;
            dst[i] = accum ? __fadd_rn(dst[i], val) : val;
        }
    }
}
