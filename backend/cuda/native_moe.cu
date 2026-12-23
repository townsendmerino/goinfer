// native_moe: slot-indexed MoE expert GEMVs and dense GEMVs over GGUF native low-bit blocks (Q2_0, MXFP4, NVFP4,
// IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS), for Inkling 2's C′ slots under
// Options.NativeExperts and dense models under Options.NativeDense. f32 activations; each weight is ggml's
// dequantization formula for its type, and every product and sum is rounded explicitly (no contraction), so the only
// difference from the CPU reference (aikit linalg's native kinds) is the order of the f32 sums.
//
// Every format has two entries with one signature: gemv_<fmt>_moe writes dst[row] = s·acc and gemv_<fmt>_moe_wacc adds
// wgt[slot]·s·acc into it, where s = outScale[eid[slot]] (a tensor without a scale passes a table of ones) and acc is
// the row's dot with a over the routed expert, whose rows start at W + idx[slot]*rowsPerExpert*rowBytes.
//
// Work mapping: sixteen lanes take two adjacent rows, so each activation read serves both, and a lane takes one unit (8
// or 16 elements) of a block per step. Launch with blockDim.x == NATIVE_THREADS, gridDim.x == ceil(N /
// NATIVE_ROWS_PER_BLOCK) and SharedMemBytes == the format's table bytes (rounded up to 16), plus K*4 for the IQ formats,
// which stage the activation. tabs is the lookup-table blob laid out by the NTAB_* offsets, its values read from aikit's
// public dequantization by the caller.
#include <cuda_fp16.h>

#define NATIVE_ROWS_PER_BLOCK 32
#define NATIVE_THREADS (NATIVE_ROWS_PER_BLOCK * 8)
#define NATIVE_MR 4

// The table blob: byte offsets.
#define NTAB_IQ2S 0       // 1024 rows of 8 int8 magnitudes
#define NTAB_IQ2XXS 8192  // 256 rows of 8
#define NTAB_IQ2XS 10240  // 512 rows of 8
#define NTAB_IQ1S 14336   // 2048 rows of 8 int8 values
#define NTAB_KSIGNS 30720 // 128 sign bytes
#define NTAB_E2M1 30848   // 16 floats: the doubled e2m1 values
#define NTAB_UE4M3 30912  // 256 floats: NVFP4 sub-block scales, halved
#define NTAB_E8M0 31936   // 256 floats: MXFP4 block scales, halved
#define NTAB_Q20 32960    // 4 floats: the Q2_0 levels
#define NTAB_IQ3XXS 32976 // 256 rows of 4 int8 magnitudes
#define NTAB_IQ3S 34000   // 512 rows of 4 int8 magnitudes
#define NTAB_IQ4NL 36048  // 16 floats: IQ4_NL / IQ4_XS levels
#define NTAB_BYTES 36112

__device__ __forceinline__ float sum16(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float signflip(float w, unsigned int bit) {
    return __int_as_float(__float_as_int(w) ^ (int)(bit << 31));
}

__device__ __forceinline__ float ldh(const unsigned char* p) {
    return __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(p)));
}

__device__ __forceinline__ unsigned int ldu16(const unsigned char* p) {
    return *reinterpret_cast<const unsigned short*>(p);
}

// ldu32 loads four little-endian bytes from an unaligned pointer (IQ3_XXS 98 B / IQ3_S 110 B / IQ4_NL 18 B blocks).
__device__ __forceinline__ unsigned int ldu32(const unsigned char* p) {
    return (unsigned int)p[0] | ((unsigned int)p[1] << 8) | ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
}

// stage copies n16 16-byte words from global to shared, the whole block cooperating.
__device__ __forceinline__ void stage(void* dst, const void* src, int n16) {
    const uint4* s = reinterpret_cast<const uint4*>(src);
    uint4* d = reinterpret_cast<uint4*>(dst);
    for (int i = threadIdx.x; i < n16; i += blockDim.x) d[i] = s[i];
}

// signed_group: the f32 dot of one 8-element group db·g (sign bit e of signs negating element e) with x.
__device__ __forceinline__ float signed_group(unsigned long long g, unsigned int signs, float db, const float* x) {
    float acc = 0.f;
    #pragma unroll
    for (int e = 0; e < 8; e++) {
        float w = signflip(__fmul_rn(db, (float)(signed char)(g >> (8 * e))), (signs >> e) & 1);
        acc = __fadd_rn(acc, __fmul_rn(w, x[e]));
    }
    return acc;
}

// signed_group4x2: f32 dot of an 8-element group built from two 4-element int8 grid entries g0, g1 and sign bits.
__device__ __forceinline__ float signed_group4x2(unsigned int g0, unsigned int g1, unsigned int signs, float db, const float* x) {
    float acc = 0.f;
    #pragma unroll
    for (int e = 0; e < 4; e++) {
        float w = signflip(__fmul_rn(db, (float)(signed char)(g0 >> (8 * e))), (signs >> e) & 1);
        acc = __fadd_rn(acc, __fmul_rn(w, x[e]));
    }
    #pragma unroll
    for (int e = 0; e < 4; e++) {
        float w = signflip(__fmul_rn(db, (float)(signed char)(g1 >> (8 * e))), (signs >> (e + 4)) & 1);
        acc = __fadd_rn(acc, __fmul_rn(w, x[e + 4]));
    }
    return acc;
}

// iq_db is the IQ2 formats' group scale d·(0.5+s)·0.25, rounded as ggml rounds it.
__device__ __forceinline__ float iq_db(float d, unsigned int s) {
    return __fmul_rn(__fmul_rn(d, 0.5f + (float)s), 0.25f);
}

// A format is a struct with the block geometry (ELEMS per BYTES, UNITS per block), the tables it stages in shared memory
// (SMEM bytes), whether it stages the activation (SHARED_ACT), and:
//   xoff(sub): the first activation element of unit sub within its block;
//   dot(blk, sub, x): the two partial sums of unit sub against x, where x holds the unit's activation as LO floats from
//   xoff and, for a split unit (HI > 0), LO more at x+8 taken from xoff+HI.

// IQ2_S: 256 in 82 bytes: d, qs[32], signs[32], qh[8], scales[8]. Unit sub (0..15) is groups 2sub and 2sub+1.
struct FmtIQ2S {
    static const int ELEMS = 256, BYTES = 82, UNITS = 16, LO = 16, HI = 0, SMEM = 8192, UNROLL = 3, SHARED_ACT = 1;
    const unsigned long long* grid;
    __device__ void load(unsigned char* sm, const unsigned char* tabs) {
        stage(sm, tabs + NTAB_IQ2S, 512);
        grid = reinterpret_cast<const unsigned long long*>(sm);
    }
    __device__ static int xoff(int sub) { return sub << 4; }
    __device__ float2 dot(const unsigned char* blk, int sub, const float* x) const {
        int j = sub >> 1, p = sub & 1;
        float d = ldh(blk);
        unsigned int qs = ldu16(blk + 2 + 4 * j + 2 * p);
        unsigned int sg = ldu16(blk + 34 + 4 * j + 2 * p);
        unsigned int qh = blk[66 + j] >> (4 * p);
        unsigned int sc = (blk[74 + j] >> (4 * p)) & 15;
        float db = iq_db(d, sc);
        unsigned int g0 = (qs & 255) | ((qh & 3) << 8);
        unsigned int g1 = (qs >> 8) | (((qh >> 2) & 3) << 8);
        return make_float2(signed_group(grid[g0], sg & 255, db, x), signed_group(grid[g1], sg >> 8, db, x + 8));
    }
};

// IQ2_XXS: 256 in 66 bytes: d, then per 32-element sub-block four grid bytes and a u32 holding four 7-bit sign indices
// and a 4-bit scale (bits 28..31). Unit sub is groups 2p, 2p+1 of sub-block sub/2.
struct FmtIQ2XXS {
    static const int ELEMS = 256, BYTES = 66, UNITS = 16, LO = 16, HI = 0, SMEM = 2048 + 128, UNROLL = 2, SHARED_ACT = 1;
    const unsigned long long* grid;
    const unsigned char* ksigns;
    __device__ void load(unsigned char* sm, const unsigned char* tabs) {
        stage(sm, tabs + NTAB_IQ2XXS, 128);
        stage(sm + 2048, tabs + NTAB_KSIGNS, 8);
        grid = reinterpret_cast<const unsigned long long*>(sm);
        ksigns = sm + 2048;
    }
    __device__ static int xoff(int sub) { return sub << 4; }
    __device__ float2 dot(const unsigned char* blk, int sub, const float* x) const {
        int ib = sub >> 1, p = sub & 1, l0 = 2 * p;
        const unsigned char* q = blk + 2 + 8 * ib;
        float d = ldh(blk);
        unsigned int aux = ldu16(q + 4) | (ldu16(q + 6) << 16);
        float db = iq_db(d, aux >> 28);
        unsigned int gi = ldu16(q + 2 * p);
        return make_float2(signed_group(grid[gi & 255], ksigns[(aux >> (7 * l0)) & 127], db, x),
                           signed_group(grid[gi >> 8], ksigns[(aux >> (7 * (l0 + 1))) & 127], db, x + 8));
    }
};

// IQ2_XS: 256 in 74 bytes: d, 32 u16 (a 9-bit grid index, a 7-bit sign index), scales[8] (low nibble for the first
// 16 elements of a sub-block). Unit sub is groups 2p, 2p+1 of sub-block sub/2, which share one nibble.
struct FmtIQ2XS {
    static const int ELEMS = 256, BYTES = 74, UNITS = 16, LO = 16, HI = 0, SMEM = 4096 + 128, UNROLL = 3, SHARED_ACT = 1;
    const unsigned long long* grid;
    const unsigned char* ksigns;
    __device__ void load(unsigned char* sm, const unsigned char* tabs) {
        stage(sm, tabs + NTAB_IQ2XS, 256);
        stage(sm + 4096, tabs + NTAB_KSIGNS, 8);
        grid = reinterpret_cast<const unsigned long long*>(sm);
        ksigns = sm + 4096;
    }
    __device__ static int xoff(int sub) { return sub << 4; }
    __device__ float2 dot(const unsigned char* blk, int sub, const float* x) const {
        int ib = sub >> 1, p = sub & 1;
        float d = ldh(blk);
        float db = iq_db(d, (blk[66 + ib] >> (4 * p)) & 15);
        const unsigned char* q = blk + 2 + 8 * ib + 4 * p;
        unsigned int q0 = ldu16(q), q1 = ldu16(q + 2);
        return make_float2(signed_group(grid[q0 & 511], ksigns[q0 >> 9], db, x),
                           signed_group(grid[q1 & 511], ksigns[q1 >> 9], db, x + 8));
    }
};

// IQ1_S: 256 in 50 bytes: d, qs[32], then a u16 per sub-block: 3 high index bits per group, a 3-bit scale (bits 12..14)
// and the delta's sign (bit 15). value = d·(2s+1) · (grid + delta), the sum first.
struct FmtIQ1S {
    static const int ELEMS = 256, BYTES = 50, UNITS = 16, LO = 16, HI = 0, SMEM = 16384, UNROLL = 3, SHARED_ACT = 1;
    const unsigned long long* grid;
    __device__ void load(unsigned char* sm, const unsigned char* tabs) {
        stage(sm, tabs + NTAB_IQ1S, 1024);
        grid = reinterpret_cast<const unsigned long long*>(sm);
    }
    __device__ static int xoff(int sub) { return sub << 4; }
    __device__ static float group(unsigned long long g, float dl, float delta, const float* x) {
        float acc = 0.f;
        #pragma unroll
        for (int e = 0; e < 8; e++) {
            float w = __fmul_rn(dl, __fadd_rn((float)(signed char)(g >> (8 * e)), delta));
            acc = __fadd_rn(acc, __fmul_rn(w, x[e]));
        }
        return acc;
    }
    __device__ float2 dot(const unsigned char* blk, int sub, const float* x) const {
        int ib = sub >> 1, p = sub & 1, l0 = 2 * p;
        float d = ldh(blk);
        unsigned int qh = ldu16(blk + 34 + 2 * ib);
        float dl = __fmul_rn(d, (float)(((qh >> 11) & 14) | 1)); // 2·scale + 1
        float delta = (qh & 0x8000) ? -0.125f : 0.125f;
        unsigned int qs = ldu16(blk + 2 + 4 * ib + 2 * p);
        unsigned int i0 = (qs & 255) | (((qh >> (3 * l0)) & 7) << 8);
        unsigned int i1 = (qs >> 8) | (((qh >> (3 * l0 + 3)) & 7) << 8);
        return make_float2(group(grid[i0], dl, delta, x), group(grid[i1], dl, delta, x + 8));
    }
};

// IQ1_M: 256 in 56 bytes: qs[32], qh[16], scales[8] (4 u16s whose top nibbles assemble fp16 d; low 12 bits hold
// four 3-bit scales per two sub-blocks). Reuses IQ1_S's 2048-entry grid table.
struct FmtIQ1M {
    static const int ELEMS = 256, BYTES = 56, UNITS = 16, LO = 16, HI = 0, SMEM = 16384, UNROLL = 3, SHARED_ACT = 1;
    const unsigned long long* grid;
    __device__ void load(unsigned char* sm, const unsigned char* tabs) {
        stage(sm, tabs + NTAB_IQ1S, 1024);
        grid = reinterpret_cast<const unsigned long long*>(sm);
    }
    __device__ static int xoff(int sub) { return sub << 4; }
    __device__ float2 dot(const unsigned char* blk, int sub, const float* x) const {
        int ib = sub >> 1, p = sub & 1;
        unsigned int sc0 = ldu16(blk + 48);
        unsigned int sc1 = ldu16(blk + 50);
        unsigned int sc2 = ldu16(blk + 52);
        unsigned int sc3 = ldu16(blk + 54);
        unsigned short dBits = (unsigned short)((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        float d = __half2float(__ushort_as_half(dBits));
        unsigned int scw = (ib < 4) ? ((ib < 2) ? sc0 : sc1) : ((ib < 6) ? sc2 : sc3);
        unsigned int shift = (unsigned int)(6 * (ib & 1) + 3 * p);
        float dl = __fmul_rn(d, (float)(2u * ((scw >> shift) & 7u) + 1u));
        unsigned int qhb = (unsigned int)blk[32 + 2 * ib + p];
        unsigned int qs = ldu16(blk + 4 * ib + 2 * p);
        unsigned int i0 = (qs & 255u) | ((qhb & 7u) << 8);
        unsigned int i1 = (qs >> 8) | (((qhb >> 4) & 7u) << 8);
        float delta0 = (qhb & 0x08u) ? -0.125f : 0.125f;
        float delta1 = (qhb & 0x80u) ? -0.125f : 0.125f;
        return make_float2(FmtIQ1S::group(grid[i0], dl, delta0, x), FmtIQ1S::group(grid[i1], dl, delta1, x + 8));
    }
};

// IQ3_XXS: 256 in 98 bytes: d, qs[64] (8 bytes per 32-element sub-block: four pairs of 8-bit 4-elem grid indices),
// then 8 u32s holding four 7-bit ksigns indices and a 4-bit scale in bits 28..31.
struct FmtIQ3XXS {
    static const int ELEMS = 256, BYTES = 98, UNITS = 16, LO = 16, HI = 0, SMEM = 1024 + 128, UNROLL = 3, SHARED_ACT = 1;
    const unsigned int* grid;
    const unsigned char* ksigns;
    __device__ void load(unsigned char* sm, const unsigned char* tabs) {
        stage(sm, tabs + NTAB_IQ3XXS, 64);
        stage(sm + 1024, tabs + NTAB_KSIGNS, 8);
        grid = reinterpret_cast<const unsigned int*>(sm);
        ksigns = sm + 1024;
    }
    __device__ static int xoff(int sub) { return sub << 4; }
    __device__ float2 dot(const unsigned char* blk, int sub, const float* x) const {
        int ib = sub >> 1, p = sub & 1, l0 = 2 * p;
        float d = ldh(blk);
        unsigned int aux = ldu32(blk + 66 + 4 * ib);
        float db = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, (float)(aux >> 28))), 0.5f);
        unsigned int q4 = ldu32(blk + 2 + 8 * ib + 4 * p);
        unsigned int s0 = (unsigned int)ksigns[(aux >> (7 * l0)) & 127u];
        unsigned int s1 = (unsigned int)ksigns[(aux >> (7 * (l0 + 1))) & 127u];
        return make_float2(signed_group4x2(grid[q4 & 255u], grid[(q4 >> 8) & 255u], s0, db, x),
                           signed_group4x2(grid[(q4 >> 16) & 255u], grid[q4 >> 24], s1, db, x + 8));
    }
};

// IQ3_S: 256 in 110 bytes: d, qs[64], qh[8], signs[32], scales[4] (4-bit per 32-element sub-block: db = d*(1+2*sc)).
struct FmtIQ3S {
    static const int ELEMS = 256, BYTES = 110, UNITS = 16, LO = 16, HI = 0, SMEM = 2048, UNROLL = 3, SHARED_ACT = 1;
    const unsigned int* grid;
    __device__ void load(unsigned char* sm, const unsigned char* tabs) {
        stage(sm, tabs + NTAB_IQ3S, 128);
        grid = reinterpret_cast<const unsigned int*>(sm);
    }
    __device__ static int xoff(int sub) { return sub << 4; }
    __device__ float2 dot(const unsigned char* blk, int sub, const float* x) const {
        int ib = sub >> 1, p = sub & 1;
        float d = ldh(blk);
        unsigned int sc = ((unsigned int)blk[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15u;
        float db = __fmul_rn(d, (float)(1u + 2u * sc));
        unsigned int hb = (unsigned int)blk[66 + ib] >> (4 * p);
        unsigned int q4 = ldu32(blk + 2 + 8 * ib + 4 * p);
        unsigned int i0 = (q4 & 255u) | ((hb & 1u) << 8);
        unsigned int i1 = ((q4 >> 8) & 255u) | (((hb >> 1) & 1u) << 8);
        unsigned int i2 = ((q4 >> 16) & 255u) | (((hb >> 2) & 1u) << 8);
        unsigned int i3 = (q4 >> 24) | (((hb >> 3) & 1u) << 8);
        unsigned int sg = ldu16(blk + 74 + 4 * ib + 2 * p);
        return make_float2(signed_group4x2(grid[i0], grid[i1], sg & 255u, db, x),
                           signed_group4x2(grid[i2], grid[i3], sg >> 8, db, x + 8));
    }
};

// IQ4_NL: 32 in 18 bytes: d, qs[16] (byte j: element j low nibble, j+16 high nibble).
struct FmtIQ4NL {
    static const int ELEMS = 32, BYTES = 18, UNITS = 4, LO = 4, HI = 16, SMEM = 64, UNROLL = 3, SHARED_ACT = 0;
    const float* tab;
    __device__ void load(unsigned char* sm, const unsigned char* tabs) {
        stage(sm, tabs + NTAB_IQ4NL, 4);
        tab = reinterpret_cast<const float*>(sm);
    }
    __device__ static int xoff(int sub) { return sub << 2; }
    __device__ float2 dot(const unsigned char* blk, int sub, const float* x) const {
        float d = ldh(blk);
        unsigned int q4 = ldu32(blk + 2 + 4 * sub);
        float lo = 0.f, hi = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            unsigned int q = (q4 >> (8 * i)) & 255u;
            lo = __fadd_rn(lo, __fmul_rn(__fmul_rn(d, tab[q & 15u]), x[i]));
            hi = __fadd_rn(hi, __fmul_rn(__fmul_rn(d, tab[q >> 4]), x[i + 8]));
        }
        return make_float2(lo, hi);
    }
};

// IQ4_XS: 256 in 136 bytes: d, scales_h (u16), scales_l[4], qs[128] (8 sub-blocks of 32 elements, 16 bytes each).
struct FmtIQ4XS {
    static const int ELEMS = 256, BYTES = 136, UNITS = 16, LO = 8, HI = 16, SMEM = 64, UNROLL = 3, SHARED_ACT = 0;
    const float* tab;
    __device__ void load(unsigned char* sm, const unsigned char* tabs) {
        stage(sm, tabs + NTAB_IQ4NL, 4);
        tab = reinterpret_cast<const float*>(sm);
    }
    __device__ static int xoff(int sub) { return ((sub >> 1) << 5) | ((sub & 1) << 3); }
    __device__ float2 dot(const unsigned char* blk, int sub, const float* x) const {
        int ib = sub >> 1, p = sub & 1;
        float d = ldh(blk);
        unsigned int scH = ldu16(blk + 2);
        unsigned int scL = ((unsigned int)blk[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15u;
        unsigned int ls = scL | (((scH >> (2 * ib)) & 3u) << 4);
        float dl = __fmul_rn(d, (float)((int)ls - 32));
        const unsigned char* q = blk + 8 + 16 * ib + 8 * p;
        float lo = 0.f, hi = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            unsigned int qb = (unsigned int)q[i];
            lo = __fadd_rn(lo, __fmul_rn(__fmul_rn(dl, tab[qb & 15u]), x[i]));
            hi = __fadd_rn(hi, __fmul_rn(__fmul_rn(dl, tab[qb >> 4]), x[i + 8]));
        }
        return make_float2(lo, hi);
    }
};

// NVFP4: 64 in 36 bytes: four ue4m3 scales, then 8 bytes per 16-element sub-block (byte i: element i low, i+8 high).
// Unit sub (0..7) is bytes 4p..4p+3 of sub-block sub/2: elements 4p..4p+3 and 4p+8..4p+11 of it.
struct FmtNVFP4 {
    static const int ELEMS = 64, BYTES = 36, UNITS = 8, LO = 4, HI = 8, SMEM = 64 + 1024, UNROLL = 3, SHARED_ACT = 0;
    const float* e2m1;
    const float* ue4m3;
    __device__ void load(unsigned char* sm, const unsigned char* tabs) {
        stage(sm, tabs + NTAB_E2M1, 4);
        stage(sm + 64, tabs + NTAB_UE4M3, 64);
        e2m1 = reinterpret_cast<const float*>(sm);
        ue4m3 = reinterpret_cast<const float*>(sm + 64);
    }
    __device__ static int xoff(int sub) { return ((sub >> 1) << 4) | ((sub & 1) << 2); }
    __device__ float2 dot(const unsigned char* blk, int sub, const float* x) const {
        int sb = sub >> 1, p = sub & 1;
        float d = ue4m3[blk[sb]];
        unsigned int q4 = *reinterpret_cast<const unsigned int*>(blk + 4 + 8 * sb + 4 * p);
        float lo = 0.f, hi = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            unsigned int q = (q4 >> (8 * i)) & 255;
            lo = __fadd_rn(lo, __fmul_rn(__fmul_rn(e2m1[q & 15], d), x[i]));
            hi = __fadd_rn(hi, __fmul_rn(__fmul_rn(e2m1[q >> 4], d), x[i + 8]));
        }
        return make_float2(lo, hi);
    }
};

// MXFP4: 32 in 17 bytes: an e8m0 scale, then 16 bytes (byte j: element j low, j+16 high). Unit sub (0..3) is bytes
// 4sub..4sub+3: elements 4sub..4sub+3 and 4sub+16..4sub+19. Blocks are 17 bytes, so the bytes are read one at a time.
struct FmtMXFP4 {
    static const int ELEMS = 32, BYTES = 17, UNITS = 4, LO = 4, HI = 16, SMEM = 64 + 1024, UNROLL = 3, SHARED_ACT = 0;
    const float* e2m1;
    const float* e8m0;
    __device__ void load(unsigned char* sm, const unsigned char* tabs) {
        stage(sm, tabs + NTAB_E2M1, 4);
        stage(sm + 64, tabs + NTAB_E8M0, 64);
        e2m1 = reinterpret_cast<const float*>(sm);
        e8m0 = reinterpret_cast<const float*>(sm + 64);
    }
    __device__ static int xoff(int sub) { return sub << 2; }
    __device__ float2 dot(const unsigned char* blk, int sub, const float* x) const {
        float d = e8m0[blk[0]];
        float lo = 0.f, hi = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            unsigned int q = blk[1 + 4 * sub + i];
            lo = __fadd_rn(lo, __fmul_rn(__fmul_rn(e2m1[q & 15], d), x[i]));
            hi = __fadd_rn(hi, __fmul_rn(__fmul_rn(e2m1[q >> 4], d), x[i + 8]));
        }
        return make_float2(lo, hi);
    }
};

// Q2_0: 64 in 18 bytes: d, then 16 bytes of four 2-bit codes (low bits first). Unit sub (0..7) is bytes 2sub, 2sub+1:
// elements 8sub..8sub+7. value = level[code]·d.
struct FmtQ20 {
    static const int ELEMS = 64, BYTES = 18, UNITS = 8, LO = 8, HI = 0, SMEM = 16, UNROLL = 3, SHARED_ACT = 0;
    const float* lv;
    __device__ void load(unsigned char* sm, const unsigned char* tabs) {
        stage(sm, tabs + NTAB_Q20, 1);
        lv = reinterpret_cast<const float*>(sm);
    }
    __device__ static int xoff(int sub) { return sub << 3; }
    __device__ float2 dot(const unsigned char* blk, int sub, const float* x) const {
        float d = ldh(blk);
        unsigned int q = ldu16(blk + 2 + 2 * sub);
        float lo = 0.f, hi = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            lo = __fadd_rn(lo, __fmul_rn(__fmul_rn(lv[(q >> (2 * i)) & 3], d), x[i]));
            hi = __fadd_rn(hi, __fmul_rn(__fmul_rn(lv[(q >> (8 + 2 * i)) & 3], d), x[i + 4]));
        }
        return make_float2(lo, hi);
    }
};

// native_gemv: the shared body. Shared memory is the format's tables (F::SMEM bytes, rounded up to 16), then, when
// F::SHARED_ACT, the activation (K floats). Every activation read is a float4: each unit's offsets are multiples of 4.
template <class F, bool WACC>
__device__ __forceinline__ void native_gemv(const unsigned char* __restrict__ W, const float* __restrict__ a,
                                            const unsigned char* __restrict__ tabs, const float* __restrict__ outScale,
                                            const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
                                            const float* __restrict__ wgt, int slot, int rowsPerExpert, int N,
                                            int Kblocks, float* __restrict__ dst) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int tabBytes = (F::SMEM + 15) & ~15;
    F f;
    f.load(smem, tabs);
    const float* x = a;
    if (F::SHARED_ACT) {
        float* sa = reinterpret_cast<float*>(smem + tabBytes);
        stage(sa, a, (Kblocks * F::ELEMS) >> 2);
        x = sa;
    }
    __syncthreads();
    int row0 = blockIdx.x * NATIVE_ROWS_PER_BLOCK + 2 * (threadIdx.x >> 4);
    if (row0 >= N) return;
    bool two = row0 + 1 < N;
    int h = threadIdx.x & 15;
    long rowBytes = (long)Kblocks * F::BYTES;
    const unsigned char* wr0 = W + ((long)idx[slot] * rowsPerExpert + row0) * rowBytes;
    const unsigned char* wr1 = two ? wr0 + rowBytes : wr0;
    int nUnits = Kblocks * F::UNITS;
    float acc[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
    #pragma unroll (F::UNROLL)
    for (int u = h; u < nUnits; u += 16) {
        int b = u / F::UNITS, sub = u % F::UNITS;
        const float4* x4 = reinterpret_cast<const float4*>(x + b * F::ELEMS + F::xoff(sub));
        float xv[16];
        #pragma unroll
        for (int i = 0; i < F::LO / 4; i++) {
            float4 v = x4[i];
            xv[4 * i] = v.x, xv[4 * i + 1] = v.y, xv[4 * i + 2] = v.z, xv[4 * i + 3] = v.w;
        }
        if (F::HI) {
            const float4* h4 = x4 + F::HI / 4;
            #pragma unroll
            for (int i = 0; i < F::LO / 4; i++) {
                float4 v = h4[i];
                xv[8 + 4 * i] = v.x, xv[8 + 4 * i + 1] = v.y, xv[8 + 4 * i + 2] = v.z, xv[8 + 4 * i + 3] = v.w;
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            float2 v = f.dot((r ? wr1 : wr0) + (long)b * F::BYTES, sub, xv);
            acc[r][0] = __fadd_rn(acc[r][0], v.x);
            acc[r][1] = __fadd_rn(acc[r][1], v.y);
        }
    }
    float s = outScale[eid[slot]];
    if (WACC) s = __fmul_rn(wgt[slot], s);
    float acc0 = sum16(__fadd_rn(acc[0][0], acc[0][1]));
    float acc1 = sum16(__fadd_rn(acc[1][0], acc[1][1]));
    if (h == 0) {
        if (WACC) {
            dst[row0] = __fadd_rn(dst[row0], __fmul_rn(s, acc0));
            if (two) dst[row0 + 1] = __fadd_rn(dst[row0 + 1], __fmul_rn(s, acc1));
        } else {
            dst[row0] = __fmul_rn(acc0, s);
            if (two) dst[row0 + 1] = __fmul_rn(acc1, s);
        }
    }
}


// native_gemv_batch: batched twin of native_gemv over GridY == topK routed experts (slot = blockIdx.y).
// Reads a + slot*aStride and writes dst + slot*dstStride; when useWgt != 0, scales by wgt[slot]*outScale[eid[slot]]
// (exact bit-identical products for ink2_wsum to sum across slot = 0..topK-1).
template <class F>
__device__ __forceinline__ void native_gemv_batch(const unsigned char* __restrict__ W, const float* __restrict__ a,
                                                  const unsigned char* __restrict__ tabs, const float* __restrict__ outScale,
                                                  const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
                                                  const float* __restrict__ wgt, int rowsPerExpert, int N,
                                                  int Kblocks, int aStride, int dstStride, int useWgt,
                                                  unsigned int rankPack, float* __restrict__ dst) {
    int slot = (int)((rankPack >> (4 * blockIdx.y)) & 15u);
    const float* as = a + (long)slot * aStride;
    float* ds = dst + (long)slot * dstStride;
    extern __shared__ __align__(16) unsigned char smem[];
    const int tabBytes = (F::SMEM + 15) & ~15;
    F f;
    f.load(smem, tabs);
    const float* x = as;
    if (F::SHARED_ACT) {
        float* sa = reinterpret_cast<float*>(smem + tabBytes);
        stage(sa, as, (Kblocks * F::ELEMS) >> 2);
        x = sa;
    }
    __syncthreads();
    int row0 = blockIdx.x * NATIVE_ROWS_PER_BLOCK + 2 * (threadIdx.x >> 4);
    if (row0 >= N) return;
    bool two = row0 + 1 < N;
    int h = threadIdx.x & 15;
    long rowBytes = (long)Kblocks * F::BYTES;
    const unsigned char* wr0 = W + ((long)idx[slot] * rowsPerExpert + row0) * rowBytes;
    const unsigned char* wr1 = two ? wr0 + rowBytes : wr0;
    int nUnits = Kblocks * F::UNITS;
    float acc[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
    #pragma unroll (F::UNROLL)
    for (int u = h; u < nUnits; u += 16) {
        int b = u / F::UNITS, sub = u % F::UNITS;
        const float4* x4 = reinterpret_cast<const float4*>(x + b * F::ELEMS + F::xoff(sub));
        float xv[16];
        #pragma unroll
        for (int i = 0; i < F::LO / 4; i++) {
            float4 v = x4[i];
            xv[4 * i] = v.x, xv[4 * i + 1] = v.y, xv[4 * i + 2] = v.z, xv[4 * i + 3] = v.w;
        }
        if (F::HI) {
            const float4* h4 = x4 + F::HI / 4;
            #pragma unroll
            for (int i = 0; i < F::LO / 4; i++) {
                float4 v = h4[i];
                xv[8 + 4 * i] = v.x, xv[8 + 4 * i + 1] = v.y, xv[8 + 4 * i + 2] = v.z, xv[8 + 4 * i + 3] = v.w;
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            float2 v = f.dot((r ? wr1 : wr0) + (long)b * F::BYTES, sub, xv);
            acc[r][0] = __fadd_rn(acc[r][0], v.x);
            acc[r][1] = __fadd_rn(acc[r][1], v.y);
        }
    }
    float s = outScale[eid[slot]];
    if (useWgt) s = __fmul_rn(wgt[slot], s);
    float acc0 = sum16(__fadd_rn(acc[0][0], acc[0][1]));
    float acc1 = sum16(__fadd_rn(acc[1][0], acc[1][1]));
    if (h == 0) {
        ds[row0] = __fmul_rn(s, acc0);
        if (two) ds[row0 + 1] = __fmul_rn(s, acc1);
    }
}

// native_dense_gemv: dense (non-MoE-indexed) f32-activation GEMV reusing the same block formats and lookup tables.
// Reads a directly from global memory (L1/L2 cached) so SharedMemBytes is bounded by F::SMEM <= 16 KiB for any K.
// MODE: 0 = store (dst = acc * outScale), 1 = residual (dst += acc * outScale), 2 = bias (dst = acc * outScale + bias).
template <class F, int MODE>
__device__ __forceinline__ void native_dense_gemv(const unsigned char* __restrict__ W, const float* __restrict__ a,
                                                  const unsigned char* __restrict__ tabs, float* __restrict__ dst,
                                                  const float* __restrict__ bias, int K, int N, float outScale) {
    extern __shared__ __align__(16) unsigned char smem[];
    F f;
    f.load(smem, tabs);
    __syncthreads();
    int row0 = blockIdx.x * NATIVE_ROWS_PER_BLOCK + 2 * (threadIdx.x >> 4);
    if (row0 >= N) return;
    bool two = row0 + 1 < N;
    int h = threadIdx.x & 15;
    int Kblocks = K / F::ELEMS;
    long rowBytes = (long)Kblocks * F::BYTES;
    const unsigned char* wr0 = W + (long)row0 * rowBytes;
    const unsigned char* wr1 = two ? wr0 + rowBytes : wr0;
    int nUnits = Kblocks * F::UNITS;
    float acc[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
    #pragma unroll (F::UNROLL)
    for (int u = h; u < nUnits; u += 16) {
        int b = u / F::UNITS, sub = u % F::UNITS;
        const float4* x4 = reinterpret_cast<const float4*>(a + b * F::ELEMS + F::xoff(sub));
        float xv[16];
        #pragma unroll
        for (int i = 0; i < F::LO / 4; i++) {
            float4 v = x4[i];
            xv[4 * i] = v.x, xv[4 * i + 1] = v.y, xv[4 * i + 2] = v.z, xv[4 * i + 3] = v.w;
        }
        if (F::HI) {
            const float4* h4 = x4 + F::HI / 4;
            #pragma unroll
            for (int i = 0; i < F::LO / 4; i++) {
                float4 v = h4[i];
                xv[8 + 4 * i] = v.x, xv[8 + 4 * i + 1] = v.y, xv[8 + 4 * i + 2] = v.z, xv[8 + 4 * i + 3] = v.w;
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            float2 v = f.dot((r ? wr1 : wr0) + (long)b * F::BYTES, sub, xv);
            acc[r][0] = __fadd_rn(acc[r][0], v.x);
            acc[r][1] = __fadd_rn(acc[r][1], v.y);
        }
    }
    float acc0 = __fmul_rn(sum16(__fadd_rn(acc[0][0], acc[0][1])), outScale);
    float acc1 = __fmul_rn(sum16(__fadd_rn(acc[1][0], acc[1][1])), outScale);
    if (h == 0) {
        if (MODE == 0) {
            dst[row0] = acc0;
            if (two) dst[row0 + 1] = acc1;
        } else if (MODE == 1) {
            dst[row0] = __fadd_rn(dst[row0], acc0);
            if (two) dst[row0 + 1] = __fadd_rn(dst[row0 + 1], acc1);
        } else {
            dst[row0] = __fadd_rn(acc0, bias[row0]);
            if (two) dst[row0 + 1] = __fadd_rn(acc1, bias[row0 + 1]);
        }
    }
}

// native_gemv_rows: multi-pair expert-major native GEMV for one expert at slotIdx[0] (outScale[eid]) over nPairs
// rows tiled by NATIVE_MR along grid.y. Stages only the format's lookup tables in shared memory (<= 16 KiB) and
// matches native_gemv<F> bit-for-bit per pair.
template <class F>
__device__ __forceinline__ void native_gemv_rows(const unsigned char* __restrict__ W, const float* __restrict__ a,
                                                 const unsigned char* __restrict__ tabs, const float* __restrict__ outScale,
                                                 const unsigned int* __restrict__ slotIdx, int eid,
                                                 const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks,
                                                 int aStride, int dstStride, int useWgt,
                                                 const unsigned int* __restrict__ aIdx, const unsigned int* __restrict__ dIdx,
                                                 const unsigned int* __restrict__ wIdx, int nPairs, float* __restrict__ dst) {
    extern __shared__ __align__(16) unsigned char smem[];
    F f;
    f.load(smem, tabs);
    __syncthreads();
    int row0 = blockIdx.x * NATIVE_ROWS_PER_BLOCK + 2 * (threadIdx.x >> 4);
    if (row0 >= N) return;
    bool two = row0 + 1 < N;
    int h = threadIdx.x & 15;
    int p0 = blockIdx.y * NATIVE_MR;
    int np = nPairs - p0;
    if (np > NATIVE_MR) np = NATIVE_MR;
    if (np <= 0) return;
    long rowBytes = (long)Kblocks * F::BYTES;
    const unsigned char* wr0 = W + ((long)slotIdx[0] * rowsPerExpert + row0) * rowBytes;
    const unsigned char* wr1 = two ? wr0 + rowBytes : wr0;
    const float* ap[NATIVE_MR];
    #pragma unroll
    for (int j = 0; j < NATIVE_MR; j++) {
        ap[j] = (j < np) ? (a + (long)(aIdx ? aIdx[p0 + j] : (unsigned int)(p0 + j)) * aStride) : a;
    }
    float acc[2][NATIVE_MR][2];
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        #pragma unroll
        for (int j = 0; j < NATIVE_MR; j++) {
            acc[r][j][0] = 0.f;
            acc[r][j][1] = 0.f;
        }
    }
    int nUnits = Kblocks * F::UNITS;
    for (int u = h; u < nUnits; u += 16) {
        int b = u / F::UNITS, sub = u % F::UNITS;
        const unsigned char* b0 = wr0 + (long)b * F::BYTES;
        const unsigned char* b1 = wr1 + (long)b * F::BYTES;
        int xbase = b * F::ELEMS + F::xoff(sub);
        #pragma unroll
        for (int j = 0; j < NATIVE_MR; j++) {
            if (j < np) {
                const float4* x4 = reinterpret_cast<const float4*>(ap[j] + xbase);
                float xv[16];
                #pragma unroll
                for (int i = 0; i < F::LO / 4; i++) {
                    float4 v = x4[i];
                    xv[4 * i] = v.x, xv[4 * i + 1] = v.y, xv[4 * i + 2] = v.z, xv[4 * i + 3] = v.w;
                }
                if (F::HI) {
                    const float4* h4 = x4 + F::HI / 4;
                    #pragma unroll
                    for (int i = 0; i < F::LO / 4; i++) {
                        float4 v = h4[i];
                        xv[8 + 4 * i] = v.x, xv[8 + 4 * i + 1] = v.y, xv[8 + 4 * i + 2] = v.z, xv[8 + 4 * i + 3] = v.w;
                    }
                }
                #pragma unroll
                for (int r = 0; r < 2; r++) {
                    float2 v = f.dot((r ? b1 : b0), sub, xv);
                    acc[r][j][0] = __fadd_rn(acc[r][j][0], v.x);
                    acc[r][j][1] = __fadd_rn(acc[r][j][1], v.y);
                }
            }
        }
    }
    float baseScale = outScale[eid];
    #pragma unroll
    for (int j = 0; j < NATIVE_MR; j++) {
        if (j < np) {
            float s = baseScale;
            if (useWgt) {
                long wi = wIdx ? (long)wIdx[p0 + j] : (long)(p0 + j);
                s = __fmul_rn(wgt[wi], s);
            }
            float acc0 = sum16(__fadd_rn(acc[0][j][0], acc[0][j][1]));
            float acc1 = sum16(__fadd_rn(acc[1][j][0], acc[1][j][1]));
            if (h == 0) {
                long drow = dIdx ? (long)dIdx[p0 + j] : (long)(p0 + j);
                float* ds = dst + drow * dstStride;
                ds[row0] = __fmul_rn(s, acc0);
                if (two) ds[row0 + 1] = __fmul_rn(s, acc1);
            }
        }
    }
}

// Explicit __global__ declarations (no macro expansion) so TestPTX_matchesSourcesAndBindings parses every entry.
extern "C" {

__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq2s_moe(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtIQ2S, false>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq2s_moe_wacc(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtIQ2S, true>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq2s_moe_batch(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        unsigned int rankPack, float* __restrict__ dst) {
    native_gemv_batch<FmtIQ2S>(W, a, tabs, outScale, idx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, rankPack, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq2s_f32(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ2S, 0>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq2s_f32_resid(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ2S, 1>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq2s_f32_bias(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, const float* __restrict__ bias, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ2S, 2>(W, a, tabs, dst, bias, K, N, outScale);
}

__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq2xxs_moe(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtIQ2XXS, false>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq2xxs_moe_wacc(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtIQ2XXS, true>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq2xxs_moe_batch(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        unsigned int rankPack, float* __restrict__ dst) {
    native_gemv_batch<FmtIQ2XXS>(W, a, tabs, outScale, idx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, rankPack, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq2xxs_f32(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ2XXS, 0>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq2xxs_f32_resid(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ2XXS, 1>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq2xxs_f32_bias(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, const float* __restrict__ bias, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ2XXS, 2>(W, a, tabs, dst, bias, K, N, outScale);
}

__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq2xs_moe(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtIQ2XS, false>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq2xs_moe_wacc(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtIQ2XS, true>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq2xs_moe_batch(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        unsigned int rankPack, float* __restrict__ dst) {
    native_gemv_batch<FmtIQ2XS>(W, a, tabs, outScale, idx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, rankPack, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq2xs_f32(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ2XS, 0>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq2xs_f32_resid(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ2XS, 1>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq2xs_f32_bias(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, const float* __restrict__ bias, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ2XS, 2>(W, a, tabs, dst, bias, K, N, outScale);
}

__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq1s_moe(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtIQ1S, false>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq1s_moe_wacc(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtIQ1S, true>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq1s_moe_batch(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        unsigned int rankPack, float* __restrict__ dst) {
    native_gemv_batch<FmtIQ1S>(W, a, tabs, outScale, idx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, rankPack, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq1s_f32(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ1S, 0>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq1s_f32_resid(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ1S, 1>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq1s_f32_bias(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, const float* __restrict__ bias, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ1S, 2>(W, a, tabs, dst, bias, K, N, outScale);
}

__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq1m_moe(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtIQ1M, false>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq1m_moe_wacc(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtIQ1M, true>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq1m_moe_batch(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        unsigned int rankPack, float* __restrict__ dst) {
    native_gemv_batch<FmtIQ1M>(W, a, tabs, outScale, idx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, rankPack, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq1m_f32(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ1M, 0>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq1m_f32_resid(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ1M, 1>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq1m_f32_bias(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, const float* __restrict__ bias, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ1M, 2>(W, a, tabs, dst, bias, K, N, outScale);
}

__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq3xxs_moe(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtIQ3XXS, false>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq3xxs_moe_wacc(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtIQ3XXS, true>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq3xxs_moe_batch(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        unsigned int rankPack, float* __restrict__ dst) {
    native_gemv_batch<FmtIQ3XXS>(W, a, tabs, outScale, idx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, rankPack, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq3xxs_f32(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ3XXS, 0>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq3xxs_f32_resid(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ3XXS, 1>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq3xxs_f32_bias(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, const float* __restrict__ bias, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ3XXS, 2>(W, a, tabs, dst, bias, K, N, outScale);
}

__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq3s_moe(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtIQ3S, false>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq3s_moe_wacc(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtIQ3S, true>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq3s_moe_batch(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        unsigned int rankPack, float* __restrict__ dst) {
    native_gemv_batch<FmtIQ3S>(W, a, tabs, outScale, idx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, rankPack, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq3s_f32(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ3S, 0>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq3s_f32_resid(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ3S, 1>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq3s_f32_bias(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, const float* __restrict__ bias, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ3S, 2>(W, a, tabs, dst, bias, K, N, outScale);
}

__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq4nl_moe(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtIQ4NL, false>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq4nl_moe_wacc(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtIQ4NL, true>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq4nl_moe_batch(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        unsigned int rankPack, float* __restrict__ dst) {
    native_gemv_batch<FmtIQ4NL>(W, a, tabs, outScale, idx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, rankPack, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq4nl_f32(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ4NL, 0>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq4nl_f32_resid(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ4NL, 1>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq4nl_f32_bias(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, const float* __restrict__ bias, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ4NL, 2>(W, a, tabs, dst, bias, K, N, outScale);
}

__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq4xs_moe(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtIQ4XS, false>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq4xs_moe_wacc(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtIQ4XS, true>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq4xs_moe_batch(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        unsigned int rankPack, float* __restrict__ dst) {
    native_gemv_batch<FmtIQ4XS>(W, a, tabs, outScale, idx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, rankPack, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq4xs_f32(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ4XS, 0>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq4xs_f32_resid(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ4XS, 1>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq4xs_f32_bias(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, const float* __restrict__ bias, int K, int N, float outScale) {
    native_dense_gemv<FmtIQ4XS, 2>(W, a, tabs, dst, bias, K, N, outScale);
}

__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_nvfp4_moe(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtNVFP4, false>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_nvfp4_moe_wacc(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtNVFP4, true>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_nvfp4_moe_batch(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        unsigned int rankPack, float* __restrict__ dst) {
    native_gemv_batch<FmtNVFP4>(W, a, tabs, outScale, idx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, rankPack, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_nvfp4_f32(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtNVFP4, 0>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_nvfp4_f32_resid(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtNVFP4, 1>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_nvfp4_f32_bias(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, const float* __restrict__ bias, int K, int N, float outScale) {
    native_dense_gemv<FmtNVFP4, 2>(W, a, tabs, dst, bias, K, N, outScale);
}

__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_mxfp4_moe(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtMXFP4, false>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_mxfp4_moe_wacc(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtMXFP4, true>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_mxfp4_moe_batch(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        unsigned int rankPack, float* __restrict__ dst) {
    native_gemv_batch<FmtMXFP4>(W, a, tabs, outScale, idx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, rankPack, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_mxfp4_f32(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtMXFP4, 0>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_mxfp4_f32_resid(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtMXFP4, 1>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_mxfp4_f32_bias(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, const float* __restrict__ bias, int K, int N, float outScale) {
    native_dense_gemv<FmtMXFP4, 2>(W, a, tabs, dst, bias, K, N, outScale);
}

__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_q2_0_moe(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtQ20, false>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_q2_0_moe_wacc(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int slot, int rowsPerExpert, int N, int Kblocks, float* __restrict__ dst) {
    native_gemv<FmtQ20, true>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_q2_0_moe_batch(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ idx, const unsigned int* __restrict__ eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        unsigned int rankPack, float* __restrict__ dst) {
    native_gemv_batch<FmtQ20>(W, a, tabs, outScale, idx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, rankPack, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_q2_0_f32(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtQ20, 0>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_q2_0_f32_resid(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, int K, int N, float outScale) {
    native_dense_gemv<FmtQ20, 1>(W, a, tabs, dst, nullptr, K, N, outScale);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_q2_0_f32_bias(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        float* __restrict__ dst, const float* __restrict__ bias, int K, int N, float outScale) {
    native_dense_gemv<FmtQ20, 2>(W, a, tabs, dst, bias, K, N, outScale);
}

__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq2s_moe_rows(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ slotIdx, int eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        const unsigned int* __restrict__ aIdx, const unsigned int* __restrict__ dIdx,
        const unsigned int* __restrict__ wIdx, int nPairs, float* __restrict__ dst) {
    native_gemv_rows<FmtIQ2S>(W, a, tabs, outScale, slotIdx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, aIdx, dIdx, wIdx, nPairs, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq2xxs_moe_rows(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ slotIdx, int eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        const unsigned int* __restrict__ aIdx, const unsigned int* __restrict__ dIdx,
        const unsigned int* __restrict__ wIdx, int nPairs, float* __restrict__ dst) {
    native_gemv_rows<FmtIQ2XXS>(W, a, tabs, outScale, slotIdx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, aIdx, dIdx, wIdx, nPairs, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq2xs_moe_rows(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ slotIdx, int eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        const unsigned int* __restrict__ aIdx, const unsigned int* __restrict__ dIdx,
        const unsigned int* __restrict__ wIdx, int nPairs, float* __restrict__ dst) {
    native_gemv_rows<FmtIQ2XS>(W, a, tabs, outScale, slotIdx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, aIdx, dIdx, wIdx, nPairs, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq1s_moe_rows(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ slotIdx, int eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        const unsigned int* __restrict__ aIdx, const unsigned int* __restrict__ dIdx,
        const unsigned int* __restrict__ wIdx, int nPairs, float* __restrict__ dst) {
    native_gemv_rows<FmtIQ1S>(W, a, tabs, outScale, slotIdx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, aIdx, dIdx, wIdx, nPairs, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq1m_moe_rows(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ slotIdx, int eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        const unsigned int* __restrict__ aIdx, const unsigned int* __restrict__ dIdx,
        const unsigned int* __restrict__ wIdx, int nPairs, float* __restrict__ dst) {
    native_gemv_rows<FmtIQ1M>(W, a, tabs, outScale, slotIdx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, aIdx, dIdx, wIdx, nPairs, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq3xxs_moe_rows(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ slotIdx, int eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        const unsigned int* __restrict__ aIdx, const unsigned int* __restrict__ dIdx,
        const unsigned int* __restrict__ wIdx, int nPairs, float* __restrict__ dst) {
    native_gemv_rows<FmtIQ3XXS>(W, a, tabs, outScale, slotIdx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, aIdx, dIdx, wIdx, nPairs, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq3s_moe_rows(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ slotIdx, int eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        const unsigned int* __restrict__ aIdx, const unsigned int* __restrict__ dIdx,
        const unsigned int* __restrict__ wIdx, int nPairs, float* __restrict__ dst) {
    native_gemv_rows<FmtIQ3S>(W, a, tabs, outScale, slotIdx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, aIdx, dIdx, wIdx, nPairs, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq4nl_moe_rows(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ slotIdx, int eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        const unsigned int* __restrict__ aIdx, const unsigned int* __restrict__ dIdx,
        const unsigned int* __restrict__ wIdx, int nPairs, float* __restrict__ dst) {
    native_gemv_rows<FmtIQ4NL>(W, a, tabs, outScale, slotIdx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, aIdx, dIdx, wIdx, nPairs, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_iq4xs_moe_rows(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ slotIdx, int eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        const unsigned int* __restrict__ aIdx, const unsigned int* __restrict__ dIdx,
        const unsigned int* __restrict__ wIdx, int nPairs, float* __restrict__ dst) {
    native_gemv_rows<FmtIQ4XS>(W, a, tabs, outScale, slotIdx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, aIdx, dIdx, wIdx, nPairs, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_nvfp4_moe_rows(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ slotIdx, int eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        const unsigned int* __restrict__ aIdx, const unsigned int* __restrict__ dIdx,
        const unsigned int* __restrict__ wIdx, int nPairs, float* __restrict__ dst) {
    native_gemv_rows<FmtNVFP4>(W, a, tabs, outScale, slotIdx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, aIdx, dIdx, wIdx, nPairs, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_mxfp4_moe_rows(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ slotIdx, int eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        const unsigned int* __restrict__ aIdx, const unsigned int* __restrict__ dIdx,
        const unsigned int* __restrict__ wIdx, int nPairs, float* __restrict__ dst) {
    native_gemv_rows<FmtMXFP4>(W, a, tabs, outScale, slotIdx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, aIdx, dIdx, wIdx, nPairs, dst);
}
__global__ void __launch_bounds__(NATIVE_THREADS)
gemv_q2_0_moe_rows(const unsigned char* __restrict__ W, const float* __restrict__ a, const unsigned char* __restrict__ tabs,
        const float* __restrict__ outScale, const unsigned int* __restrict__ slotIdx, int eid,
        const float* __restrict__ wgt, int rowsPerExpert, int N, int Kblocks, int aStride, int dstStride, int useWgt,
        const unsigned int* __restrict__ aIdx, const unsigned int* __restrict__ dIdx,
        const unsigned int* __restrict__ wIdx, int nPairs, float* __restrict__ dst) {
    native_gemv_rows<FmtQ20>(W, a, tabs, outScale, slotIdx, eid, wgt, rowsPerExpert, N, Kblocks, aStride, dstStride, useWgt, aIdx, dIdx, wIdx, nPairs, dst);
}

} // extern "C"
