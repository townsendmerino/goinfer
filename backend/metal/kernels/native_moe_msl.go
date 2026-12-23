package kernels

// NativeMoEMSL holds the slot-indexed MoE expert GEMVs over GGUF native low-bit blocks (Q2_0, MXFP4, NVFP4, IQ1_S,
// IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS) under decoder.Options.NativeExperts, plus dense
// (non-MoE-indexed) f32-activation GEMVs (gemv_<stem>_f32, _resid, _bias with scalar outScale) for all twelve formats.
// Each MoE format provides gemv_<stem>_moe (dst = s * acc) and gemv_<stem>_moe_wacc (dst += wgt[slot] * s * acc), where
// s = outScale[eid[slot]] and rows start at W + (idx[slot] * rowsPerExpert + row) * rowBytes.
const NativeMoEMSL = `
#include <metal_stdlib>
using namespace metal;

constant uint NATIVE_ROWS_PER_BLOCK = 32u;

// Lookup-table byte offsets matching internal/runtime/nativetab.
constant uint NTAB_IQ2S   = 0u;
constant uint NTAB_IQ2XXS = 8192u;
constant uint NTAB_IQ2XS  = 10240u;
constant uint NTAB_IQ1S   = 14336u;
constant uint NTAB_KSIGNS = 30720u;
constant uint NTAB_E2M1   = 30848u;
constant uint NTAB_UE4M3  = 30912u;
constant uint NTAB_E8M0   = 31936u;
constant uint NTAB_Q20    = 32960u;
constant uint NTAB_IQ3XXS = 32976u;
constant uint NTAB_IQ3S   = 34000u;
constant uint NTAB_IQ4NL  = 36048u;

inline float native_sum16(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline float native_signflip(float w, uint bit) {
    return as_type<float>(as_type<uint>(w) ^ (bit << 31u));
}

inline uint native_ldu16(device const uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8u);
}

inline uint native_ldu32(device const uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

inline float native_ldh(device const uchar* p) {
    return float(as_type<half>(ushort(native_ldu16(p))));
}

inline void native_stage(threadgroup uchar* dst, device const uchar* src, uint n16, uint tid, uint tgs) {
    threadgroup uint4* d = reinterpret_cast<threadgroup uint4*>(dst);
    device const uint4* s = reinterpret_cast<device const uint4*>(src);
    for (uint i = tid; i < n16; i += tgs) d[i] = s[i];
}

inline float native_signed_group(ulong g, uint signs, float db, thread const float* x) {
    float acc = 0.0f;
    for (uint e = 0u; e < 8u; e++) {
        float w = native_signflip(db * float(char((g >> (8u * e)) & 0xFFu)), (signs >> e) & 1u);
        acc += w * x[e];
    }
    return acc;
}

inline float native_signed_group4x2(uint g0, uint g1, uint signs, float db, thread const float* x) {
    float acc = 0.0f;
    for (uint e = 0u; e < 4u; e++) {
        float w0 = native_signflip(db * float(char((g0 >> (8u * e)) & 0xFFu)), (signs >> e) & 1u);
        float w1 = native_signflip(db * float(char((g1 >> (8u * e)) & 0xFFu)), (signs >> (e + 4u)) & 1u);
        acc += w0 * x[e] + w1 * x[e + 4u];
    }
    return acc;
}

inline float native_iq_db(float d, uint s) {
    return (d * (0.5f + float(s))) * 0.25f;
}

struct FmtIQ2S {
    static constant uint ELEMS = 256u, BYTES = 82u, UNITS = 16u, LO = 16u, HI = 0u;
    threadgroup const ulong* grid;
    void load(threadgroup uchar* sm, device const uchar* tabs, uint tid, uint tgs) {
        native_stage(sm, tabs + NTAB_IQ2S, 512u, tid, tgs);
        grid = reinterpret_cast<threadgroup const ulong*>(sm);
    }
    static uint xoff(uint sub) { return sub << 4u; }
    float2 dot(device const uchar* blk, uint sub, thread const float* x) const {
        uint j = sub >> 1u, p = sub & 1u;
        float d = native_ldh(blk);
        uint qs = native_ldu16(blk + 2u + 4u * j + 2u * p);
        uint sg = native_ldu16(blk + 34u + 4u * j + 2u * p);
        uint qh = uint(blk[66u + j]) >> (4u * p);
        uint sc = (uint(blk[74u + j]) >> (4u * p)) & 15u;
        float db = native_iq_db(d, sc);
        uint g0 = (qs & 255u) | ((qh & 3u) << 8u);
        uint g1 = (qs >> 8u) | (((qh >> 2u) & 3u) << 8u);
        return float2(native_signed_group(grid[g0], sg & 255u, db, x),
                      native_signed_group(grid[g1], sg >> 8u, db, x + 8));
    }
};

struct FmtIQ2XXS {
    static constant uint ELEMS = 256u, BYTES = 66u, UNITS = 16u, LO = 16u, HI = 0u;
    threadgroup const ulong* grid;
    threadgroup const uchar* ksigns;
    void load(threadgroup uchar* sm, device const uchar* tabs, uint tid, uint tgs) {
        native_stage(sm, tabs + NTAB_IQ2XXS, 128u, tid, tgs);
        native_stage(sm + 2048u, tabs + NTAB_KSIGNS, 8u, tid, tgs);
        grid = reinterpret_cast<threadgroup const ulong*>(sm);
        ksigns = sm + 2048u;
    }
    static uint xoff(uint sub) { return sub << 4u; }
    float2 dot(device const uchar* blk, uint sub, thread const float* x) const {
        uint ib = sub >> 1u, p = sub & 1u, l0 = 2u * p;
        device const uchar* q = blk + 2u + 8u * ib;
        float d = native_ldh(blk);
        uint aux = native_ldu16(q + 4u) | (native_ldu16(q + 6u) << 16u);
        float db = native_iq_db(d, aux >> 28u);
        uint gi = native_ldu16(q + 2u * p);
        return float2(native_signed_group(grid[gi & 255u], uint(ksigns[(aux >> (7u * l0)) & 127u]), db, x),
                      native_signed_group(grid[gi >> 8u], uint(ksigns[(aux >> (7u * (l0 + 1u))) & 127u]), db, x + 8));
    }
};

struct FmtIQ2XS {
    static constant uint ELEMS = 256u, BYTES = 74u, UNITS = 16u, LO = 16u, HI = 0u;
    threadgroup const ulong* grid;
    threadgroup const uchar* ksigns;
    void load(threadgroup uchar* sm, device const uchar* tabs, uint tid, uint tgs) {
        native_stage(sm, tabs + NTAB_IQ2XS, 256u, tid, tgs);
        native_stage(sm + 4096u, tabs + NTAB_KSIGNS, 8u, tid, tgs);
        grid = reinterpret_cast<threadgroup const ulong*>(sm);
        ksigns = sm + 4096u;
    }
    static uint xoff(uint sub) { return sub << 4u; }
    float2 dot(device const uchar* blk, uint sub, thread const float* x) const {
        uint ib = sub >> 1u, p = sub & 1u;
        float d = native_ldh(blk);
        float db = native_iq_db(d, (uint(blk[66u + ib]) >> (4u * p)) & 15u);
        device const uchar* q = blk + 2u + 8u * ib + 4u * p;
        uint q0 = native_ldu16(q), q1 = native_ldu16(q + 2u);
        return float2(native_signed_group(grid[q0 & 511u], uint(ksigns[q0 >> 9u]), db, x),
                      native_signed_group(grid[q1 & 511u], uint(ksigns[q1 >> 9u]), db, x + 8));
    }
};

struct FmtIQ1S {
    static constant uint ELEMS = 256u, BYTES = 50u, UNITS = 16u, LO = 16u, HI = 0u;
    threadgroup const ulong* grid;
    void load(threadgroup uchar* sm, device const uchar* tabs, uint tid, uint tgs) {
        native_stage(sm, tabs + NTAB_IQ1S, 1024u, tid, tgs);
        grid = reinterpret_cast<threadgroup const ulong*>(sm);
    }
    static uint xoff(uint sub) { return sub << 4u; }
    static float group(ulong g, float dl, float delta, thread const float* x) {
        float acc = 0.0f;
        for (uint e = 0u; e < 8u; e++) {
            float w = dl * (float(char((g >> (8u * e)) & 0xFFu)) + delta);
            acc += w * x[e];
        }
        return acc;
    }
    float2 dot(device const uchar* blk, uint sub, thread const float* x) const {
        uint ib = sub >> 1u, p = sub & 1u, l0 = 2u * p;
        float d = native_ldh(blk);
        uint qh = native_ldu16(blk + 34u + 2u * ib);
        float dl = d * float(((qh >> 11u) & 14u) | 1u);
        float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        uint qs = native_ldu16(blk + 2u + 4u * ib + 2u * p);
        uint i0 = (qs & 255u) | (((qh >> (3u * l0)) & 7u) << 8u);
        uint i1 = (qs >> 8u) | (((qh >> (3u * l0 + 3u)) & 7u) << 8u);
        return float2(group(grid[i0], dl, delta, x), group(grid[i1], dl, delta, x + 8));
    }
};

struct FmtIQ1M {
    static constant uint ELEMS = 256u, BYTES = 56u, UNITS = 16u, LO = 16u, HI = 0u;
    threadgroup const ulong* grid;
    void load(threadgroup uchar* sm, device const uchar* tabs, uint tid, uint tgs) {
        native_stage(sm, tabs + NTAB_IQ1S, 1024u, tid, tgs);
        grid = reinterpret_cast<threadgroup const ulong*>(sm);
    }
    static uint xoff(uint sub) { return sub << 4u; }
    float2 dot(device const uchar* blk, uint sub, thread const float* x) const {
        uint ib = sub >> 1u, p = sub & 1u;
        uint sc0 = native_ldu16(blk + 48u);
        uint sc1 = native_ldu16(blk + 50u);
        uint sc2 = native_ldu16(blk + 52u);
        uint sc3 = native_ldu16(blk + 54u);
        ushort dBits = ushort((sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u) | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u));
        float d = float(as_type<half>(dBits));
        uint scw = (ib < 4u) ? ((ib < 2u) ? sc0 : sc1) : ((ib < 6u) ? sc2 : sc3);
        uint shift = 6u * (ib & 1u) + 3u * p;
        float dl = d * float(2u * ((scw >> shift) & 7u) + 1u);
        uint qhb = uint(blk[32u + 2u * ib + p]);
        uint qs = native_ldu16(blk + 4u * ib + 2u * p);
        uint i0 = (qs & 255u) | ((qhb & 7u) << 8u);
        uint i1 = (qs >> 8u) | (((qhb >> 4u) & 7u) << 8u);
        float delta0 = (qhb & 0x08u) ? -0.125f : 0.125f;
        float delta1 = (qhb & 0x80u) ? -0.125f : 0.125f;
        return float2(FmtIQ1S::group(grid[i0], dl, delta0, x), FmtIQ1S::group(grid[i1], dl, delta1, x + 8));
    }
};

struct FmtIQ3XXS {
    static constant uint ELEMS = 256u, BYTES = 98u, UNITS = 16u, LO = 16u, HI = 0u;
    threadgroup const uint* grid;
    threadgroup const uchar* ksigns;
    void load(threadgroup uchar* sm, device const uchar* tabs, uint tid, uint tgs) {
        native_stage(sm, tabs + NTAB_IQ3XXS, 64u, tid, tgs);
        native_stage(sm + 1024u, tabs + NTAB_KSIGNS, 8u, tid, tgs);
        grid = reinterpret_cast<threadgroup const uint*>(sm);
        ksigns = sm + 1024u;
    }
    static uint xoff(uint sub) { return sub << 4u; }
    float2 dot(device const uchar* blk, uint sub, thread const float* x) const {
        uint ib = sub >> 1u, p = sub & 1u, l0 = 2u * p;
        float d = native_ldh(blk);
        uint aux = native_ldu32(blk + 66u + 4u * ib);
        float db = (d * (0.5f + float(aux >> 28u))) * 0.5f;
        uint q4 = native_ldu32(blk + 2u + 8u * ib + 4u * p);
        uint s0 = uint(ksigns[(aux >> (7u * l0)) & 127u]);
        uint s1 = uint(ksigns[(aux >> (7u * (l0 + 1u))) & 127u]);
        return float2(native_signed_group4x2(grid[q4 & 255u], grid[(q4 >> 8u) & 255u], s0, db, x),
                      native_signed_group4x2(grid[(q4 >> 16u) & 255u], grid[q4 >> 24u], s1, db, x + 8));
    }
};

struct FmtIQ3S {
    static constant uint ELEMS = 256u, BYTES = 110u, UNITS = 16u, LO = 16u, HI = 0u;
    threadgroup const uint* grid;
    void load(threadgroup uchar* sm, device const uchar* tabs, uint tid, uint tgs) {
        native_stage(sm, tabs + NTAB_IQ3S, 128u, tid, tgs);
        grid = reinterpret_cast<threadgroup const uint*>(sm);
    }
    static uint xoff(uint sub) { return sub << 4u; }
    float2 dot(device const uchar* blk, uint sub, thread const float* x) const {
        uint ib = sub >> 1u, p = sub & 1u;
        float d = native_ldh(blk);
        uint sc = (uint(blk[106u + (ib >> 1u)]) >> (4u * (ib & 1u))) & 15u;
        float db = d * float(1u + 2u * sc);
        uint hb = uint(blk[66u + ib]) >> (4u * p);
        uint q4 = native_ldu32(blk + 2u + 8u * ib + 4u * p);
        uint i0 = (q4 & 255u) | ((hb & 1u) << 8u);
        uint i1 = ((q4 >> 8u) & 255u) | (((hb >> 1u) & 1u) << 8u);
        uint i2 = ((q4 >> 16u) & 255u) | (((hb >> 2u) & 1u) << 8u);
        uint i3 = (q4 >> 24u) | (((hb >> 3u) & 1u) << 8u);
        uint sg = native_ldu16(blk + 74u + 4u * ib + 2u * p);
        return float2(native_signed_group4x2(grid[i0], grid[i1], sg & 255u, db, x),
                      native_signed_group4x2(grid[i2], grid[i3], sg >> 8u, db, x + 8));
    }
};

struct FmtIQ4NL {
    static constant uint ELEMS = 32u, BYTES = 18u, UNITS = 4u, LO = 4u, HI = 16u;
    threadgroup const float* tab;
    void load(threadgroup uchar* sm, device const uchar* tabs, uint tid, uint tgs) {
        native_stage(sm, tabs + NTAB_IQ4NL, 4u, tid, tgs);
        tab = reinterpret_cast<threadgroup const float*>(sm);
    }
    static uint xoff(uint sub) { return sub << 2u; }
    float2 dot(device const uchar* blk, uint sub, thread const float* x) const {
        float d = native_ldh(blk);
        uint q4 = native_ldu32(blk + 2u + 4u * sub);
        float lo = 0.0f, hi = 0.0f;
        for (uint i = 0u; i < 4u; i++) {
            uint q = (q4 >> (8u * i)) & 255u;
            lo += (d * tab[q & 15u]) * x[i];
            hi += (d * tab[q >> 4u]) * x[i + 8u];
        }
        return float2(lo, hi);
    }
};

struct FmtIQ4XS {
    static constant uint ELEMS = 256u, BYTES = 136u, UNITS = 16u, LO = 8u, HI = 16u;
    threadgroup const float* tab;
    void load(threadgroup uchar* sm, device const uchar* tabs, uint tid, uint tgs) {
        native_stage(sm, tabs + NTAB_IQ4NL, 4u, tid, tgs);
        tab = reinterpret_cast<threadgroup const float*>(sm);
    }
    static uint xoff(uint sub) { return ((sub >> 1u) << 5u) | ((sub & 1u) << 3u); }
    float2 dot(device const uchar* blk, uint sub, thread const float* x) const {
        uint ib = sub >> 1u, p = sub & 1u;
        float d = native_ldh(blk);
        uint scH = native_ldu16(blk + 2u);
        uint scL = (uint(blk[4u + (ib >> 1u)]) >> (4u * (ib & 1u))) & 15u;
        uint ls = scL | (((scH >> (2u * ib)) & 3u) << 4u);
        float dl = d * float(int(ls) - 32);
        device const uchar* q = blk + 8u + 16u * ib + 8u * p;
        float lo = 0.0f, hi = 0.0f;
        for (uint i = 0u; i < 8u; i++) {
            uint qb = uint(q[i]);
            lo += (dl * tab[qb & 15u]) * x[i];
            hi += (dl * tab[qb >> 4u]) * x[i + 8u];
        }
        return float2(lo, hi);
    }
};

struct FmtNVFP4 {
    static constant uint ELEMS = 64u, BYTES = 36u, UNITS = 8u, LO = 4u, HI = 8u;
    threadgroup const float* e2m1;
    threadgroup const float* ue4m3;
    void load(threadgroup uchar* sm, device const uchar* tabs, uint tid, uint tgs) {
        native_stage(sm, tabs + NTAB_E2M1, 4u, tid, tgs);
        native_stage(sm + 64u, tabs + NTAB_UE4M3, 64u, tid, tgs);
        e2m1 = reinterpret_cast<threadgroup const float*>(sm);
        ue4m3 = reinterpret_cast<threadgroup const float*>(sm + 64u);
    }
    static uint xoff(uint sub) { return ((sub >> 1u) << 4u) | ((sub & 1u) << 2u); }
    float2 dot(device const uchar* blk, uint sub, thread const float* x) const {
        uint sb = sub >> 1u, p = sub & 1u;
        float d = ue4m3[blk[sb]];
        uint q4 = native_ldu32(blk + 4u + 8u * sb + 4u * p);
        float lo = 0.0f, hi = 0.0f;
        for (uint i = 0u; i < 4u; i++) {
            uint q = (q4 >> (8u * i)) & 255u;
            lo += (e2m1[q & 15u] * d) * x[i];
            hi += (e2m1[q >> 4u] * d) * x[i + 8u];
        }
        return float2(lo, hi);
    }
};

struct FmtMXFP4 {
    static constant uint ELEMS = 32u, BYTES = 17u, UNITS = 4u, LO = 4u, HI = 16u;
    threadgroup const float* e2m1;
    threadgroup const float* e8m0;
    void load(threadgroup uchar* sm, device const uchar* tabs, uint tid, uint tgs) {
        native_stage(sm, tabs + NTAB_E2M1, 4u, tid, tgs);
        native_stage(sm + 64u, tabs + NTAB_E8M0, 64u, tid, tgs);
        e2m1 = reinterpret_cast<threadgroup const float*>(sm);
        e8m0 = reinterpret_cast<threadgroup const float*>(sm + 64u);
    }
    static uint xoff(uint sub) { return sub << 2u; }
    float2 dot(device const uchar* blk, uint sub, thread const float* x) const {
        float d = e8m0[blk[0]];
        float lo = 0.0f, hi = 0.0f;
        for (uint i = 0u; i < 4u; i++) {
            uint q = uint(blk[1u + 4u * sub + i]);
            lo += (e2m1[q & 15u] * d) * x[i];
            hi += (e2m1[q >> 4u] * d) * x[i + 8u];
        }
        return float2(lo, hi);
    }
};

struct FmtQ20 {
    static constant uint ELEMS = 64u, BYTES = 18u, UNITS = 8u, LO = 8u, HI = 0u;
    threadgroup const float* lv;
    void load(threadgroup uchar* sm, device const uchar* tabs, uint tid, uint tgs) {
        native_stage(sm, tabs + NTAB_Q20, 1u, tid, tgs);
        lv = reinterpret_cast<threadgroup const float*>(sm);
    }
    static uint xoff(uint sub) { return sub << 3u; }
    float2 dot(device const uchar* blk, uint sub, thread const float* x) const {
        float d = native_ldh(blk);
        uint q = native_ldu16(blk + 2u + 2u * sub);
        float lo = 0.0f, hi = 0.0f;
        for (uint i = 0u; i < 4u; i++) {
            lo += (lv[(q >> (2u * i)) & 3u] * d) * x[i];
            hi += (lv[(q >> (8u + 2u * i)) & 3u] * d) * x[i + 4u];
        }
        return float2(lo, hi);
    }
};

template <typename F, bool WACC>
inline void native_gemv(device const uchar* W, device const float* a, device const uchar* tabs,
                        device const float* outScale, device const uint* idx, device const uint* eid,
                        device const float* wgt, uint slot, uint rowsPerExpert, uint N, uint Kblocks,
                        device float* dst, threadgroup uchar* smem, uint tg, uint tid, uint tgs) {
    F f;
    f.load(smem, tabs, tid, tgs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row0 = tg * NATIVE_ROWS_PER_BLOCK + 2u * (tid >> 4u);
    if (row0 >= N) return;
    bool two = row0 + 1u < N;
    uint h = tid & 15u;
    ulong rowBytes = ulong(Kblocks) * ulong(F::BYTES);
    device const uchar* wr0 = W + (ulong(idx[slot]) * ulong(rowsPerExpert) + ulong(row0)) * rowBytes;
    device const uchar* wr1 = two ? (wr0 + rowBytes) : wr0;
    uint nUnits = Kblocks * F::UNITS;
    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    for (uint u = h; u < nUnits; u += 16u) {
        uint b = u / F::UNITS, sub = u % F::UNITS;
        uint base = b * F::ELEMS + F::xoff(sub);
        float xv[16];
        for (uint i = 0u; i < F::LO; i++) xv[i] = a[base + i];
        if (F::HI > 0u) {
            for (uint i = 0u; i < F::LO; i++) xv[8u + i] = a[base + F::HI + i];
        }
        float2 v0 = f.dot(wr0 + ulong(b) * ulong(F::BYTES), sub, xv);
        acc00 += v0.x;
        acc01 += v0.y;
        float2 v1 = f.dot(wr1 + ulong(b) * ulong(F::BYTES), sub, xv);
        acc10 += v1.x;
        acc11 += v1.y;
    }
    float s = outScale[eid[slot]];
    if (WACC) s *= wgt[slot];
    float acc0 = native_sum16(acc00 + acc01);
    float acc1 = native_sum16(acc10 + acc11);
    if (h == 0u) {
        if (WACC) {
            dst[row0] += s * acc0;
            if (two) dst[row0 + 1u] += s * acc1;
        } else {
            dst[row0] = acc0 * s;
            if (two) dst[row0 + 1u] = acc1 * s;
        }
    }
}

#define NATIVE_MOE_ENTRY(STEM, FMT) \
kernel void gemv_##STEM##_moe(device const uchar* W[[buffer(0)]], device const float* a[[buffer(1)]], \
    device const uchar* tabs[[buffer(2)]], device const float* outScale[[buffer(3)]], \
    device const uint* idx[[buffer(4)]], device const uint* eid[[buffer(5)]], \
    device const float* wgt[[buffer(6)]], constant uint& slot[[buffer(7)]], \
    constant uint& rowsPerExpert[[buffer(8)]], constant uint& N[[buffer(9)]], \
    constant uint& Kblocks[[buffer(10)]], device float* dst[[buffer(11)]], \
    threadgroup uchar* smem[[threadgroup(0)]], \
    uint tg[[threadgroup_position_in_grid]], uint tid[[thread_index_in_threadgroup]], \
    uint tgs[[threads_per_threadgroup]]) { \
    native_gemv<FMT, false>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst, smem, tg, tid, tgs); \
} \
kernel void gemv_##STEM##_moe_wacc(device const uchar* W[[buffer(0)]], device const float* a[[buffer(1)]], \
    device const uchar* tabs[[buffer(2)]], device const float* outScale[[buffer(3)]], \
    device const uint* idx[[buffer(4)]], device const uint* eid[[buffer(5)]], \
    device const float* wgt[[buffer(6)]], constant uint& slot[[buffer(7)]], \
    constant uint& rowsPerExpert[[buffer(8)]], constant uint& N[[buffer(9)]], \
    constant uint& Kblocks[[buffer(10)]], device float* dst[[buffer(11)]], \
    threadgroup uchar* smem[[threadgroup(0)]], \
    uint tg[[threadgroup_position_in_grid]], uint tid[[thread_index_in_threadgroup]], \
    uint tgs[[threads_per_threadgroup]]) { \
    native_gemv<FMT, true>(W, a, tabs, outScale, idx, eid, wgt, slot, rowsPerExpert, N, Kblocks, dst, smem, tg, tid, tgs); \
}

NATIVE_MOE_ENTRY(iq2s, FmtIQ2S)
NATIVE_MOE_ENTRY(iq2xxs, FmtIQ2XXS)
NATIVE_MOE_ENTRY(iq2xs, FmtIQ2XS)
NATIVE_MOE_ENTRY(iq1s, FmtIQ1S)
NATIVE_MOE_ENTRY(iq1m, FmtIQ1M)
NATIVE_MOE_ENTRY(iq3xxs, FmtIQ3XXS)
NATIVE_MOE_ENTRY(iq3s, FmtIQ3S)
NATIVE_MOE_ENTRY(iq4nl, FmtIQ4NL)
NATIVE_MOE_ENTRY(iq4xs, FmtIQ4XS)
NATIVE_MOE_ENTRY(nvfp4, FmtNVFP4)
NATIVE_MOE_ENTRY(mxfp4, FmtMXFP4)
NATIVE_MOE_ENTRY(q2_0, FmtQ20)

// Dense (non-MoE-indexed) f32-activation GEMV reusing the same block formats and lookup tables.
// MODE: 0 = store (dst = acc * outScale), 1 = residual (dst += acc * outScale), 2 = bias (dst = acc * outScale + bias).
template <typename F, uint MODE>
inline void native_dense_gemv(device const uchar* W, device const float* a, device const uchar* tabs,
                              device float* dst, device const float* bias, uint K, uint N, float outScale,
                              threadgroup uchar* smem, uint tg, uint tid, uint tgs) {
    F f;
    f.load(smem, tabs, tid, tgs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row0 = tg * NATIVE_ROWS_PER_BLOCK + 2u * (tid >> 4u);
    if (row0 >= N) return;
    bool two = row0 + 1u < N;
    uint h = tid & 15u;
    uint Kblocks = K / F::ELEMS;
    ulong rowBytes = ulong(Kblocks) * ulong(F::BYTES);
    device const uchar* wr0 = W + ulong(row0) * rowBytes;
    device const uchar* wr1 = two ? (wr0 + rowBytes) : wr0;
    uint nUnits = Kblocks * F::UNITS;
    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    for (uint u = h; u < nUnits; u += 16u) {
        uint b = u / F::UNITS, sub = u % F::UNITS;
        uint base = b * F::ELEMS + F::xoff(sub);
        float xv[16];
        for (uint i = 0u; i < F::LO; i++) xv[i] = a[base + i];
        if (F::HI > 0u) {
            for (uint i = 0u; i < F::LO; i++) xv[8u + i] = a[base + F::HI + i];
        }
        float2 v0 = f.dot(wr0 + ulong(b) * ulong(F::BYTES), sub, xv);
        acc00 += v0.x;
        acc01 += v0.y;
        float2 v1 = f.dot(wr1 + ulong(b) * ulong(F::BYTES), sub, xv);
        acc10 += v1.x;
        acc11 += v1.y;
    }
    float acc0 = native_sum16(acc00 + acc01) * outScale;
    float acc1 = native_sum16(acc10 + acc11) * outScale;
    if (h == 0u) {
        if constexpr (MODE == 0u) {
            dst[row0] = acc0;
            if (two) dst[row0 + 1u] = acc1;
        } else if constexpr (MODE == 1u) {
            dst[row0] += acc0;
            if (two) dst[row0 + 1u] += acc1;
        } else {
            dst[row0] = acc0 + bias[row0];
            if (two) dst[row0 + 1u] = acc1 + bias[row0 + 1u];
        }
    }
}

#define NATIVE_DENSE_ENTRY(STEM, FMT) \
kernel void gemv_##STEM##_f32(device const uchar* W[[buffer(0)]], device const float* a[[buffer(1)]], \
    device const uchar* tabs[[buffer(2)]], device float* dst[[buffer(3)]], \
    constant uint& K[[buffer(4)]], constant uint& N[[buffer(5)]], constant float& outScale[[buffer(6)]], \
    threadgroup uchar* smem[[threadgroup(0)]], \
    uint tg[[threadgroup_position_in_grid]], uint tid[[thread_index_in_threadgroup]], \
    uint tgs[[threads_per_threadgroup]]) { \
    native_dense_gemv<FMT, 0u>(W, a, tabs, dst, nullptr, K, N, outScale, smem, tg, tid, tgs); \
} \
kernel void gemv_##STEM##_f32_resid(device const uchar* W[[buffer(0)]], device const float* a[[buffer(1)]], \
    device const uchar* tabs[[buffer(2)]], device float* dst[[buffer(3)]], \
    constant uint& K[[buffer(4)]], constant uint& N[[buffer(5)]], constant float& outScale[[buffer(6)]], \
    threadgroup uchar* smem[[threadgroup(0)]], \
    uint tg[[threadgroup_position_in_grid]], uint tid[[thread_index_in_threadgroup]], \
    uint tgs[[threads_per_threadgroup]]) { \
    native_dense_gemv<FMT, 1u>(W, a, tabs, dst, nullptr, K, N, outScale, smem, tg, tid, tgs); \
} \
kernel void gemv_##STEM##_f32_bias(device const uchar* W[[buffer(0)]], device const float* a[[buffer(1)]], \
    device const uchar* tabs[[buffer(2)]], device float* dst[[buffer(3)]], \
    constant uint& K[[buffer(4)]], constant uint& N[[buffer(5)]], constant float& outScale[[buffer(6)]], \
    device const float* bias[[buffer(7)]], threadgroup uchar* smem[[threadgroup(0)]], \
    uint tg[[threadgroup_position_in_grid]], uint tid[[thread_index_in_threadgroup]], \
    uint tgs[[threads_per_threadgroup]]) { \
    native_dense_gemv<FMT, 2u>(W, a, tabs, dst, bias, K, N, outScale, smem, tg, tid, tgs); \
}

NATIVE_DENSE_ENTRY(nvfp4, FmtNVFP4)
NATIVE_DENSE_ENTRY(mxfp4, FmtMXFP4)
NATIVE_DENSE_ENTRY(q2_0, FmtQ20)
NATIVE_DENSE_ENTRY(iq1s, FmtIQ1S)
NATIVE_DENSE_ENTRY(iq2xxs, FmtIQ2XXS)
NATIVE_DENSE_ENTRY(iq2xs, FmtIQ2XS)
NATIVE_DENSE_ENTRY(iq2s, FmtIQ2S)
NATIVE_DENSE_ENTRY(iq1m, FmtIQ1M)
NATIVE_DENSE_ENTRY(iq3xxs, FmtIQ3XXS)
NATIVE_DENSE_ENTRY(iq3s, FmtIQ3S)
NATIVE_DENSE_ENTRY(iq4nl, FmtIQ4NL)
NATIVE_DENSE_ENTRY(iq4xs, FmtIQ4XS)
`
