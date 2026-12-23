// A bound LoRA adapter's delta over a pass's rows, out[m, off+o] += scale * sum_r B[o, r] * (sum_k A[r, k] * X[m, k]), as two
// matrix products: lora_down_f16 writes T = scale * X * A^T, lora_up_f16 adds T * B^T into the projection's own columns of out. X is
// the f16 activation the base projection read and T is f32. A row's result does not depend on the rows computed beside it.
//
// Both kernels work in tiles of 16 rows by 16 columns and read their operands from device memory in 8x8 blocks: X and T hold M8
// rows (M rounded up to 8), T is R8 wide (the rank R rounded up), A ends in zero rows up to R8, and B, whose rows stay R wide, ends
// in zeros for the last blocks' reads (loraPadded). A block that runs past B's row reads the next row's values against T's columns
// from R on, which are zero.
struct lora_tile { uint m0, n0; bool m1, n1; };
inline lora_tile lora_tile_at(uint i, uint M8, uint N) {
    const uint tn = (N + 15u)/16u;
    lora_tile t;
    t.m0 = (i/tn)*16u; t.n0 = (i % tn)*16u;
    t.m1 = t.m0 + 8u < M8; t.n1 = t.n0 + 8u < N; // whether the tile's second blocks exist
    return t;
}

// lora_down_f16: one threadgroup of 8 simdgroups owns a tile. Each simdgroup sums every eighth 8-wide block of K, and the group's
// threads then add the 8 partial tiles. Grid = ceil(M8/16) * ceil(R8/16) * 256 threads.
kernel void lora_down_f16(device const half* X[[buffer(0)]], device const half* A[[buffer(1)]], device float* T[[buffer(2)]],
    constant uint& M[[buffer(3)]], constant uint& R[[buffer(4)]], constant uint& K[[buffer(5)]], constant float& scale[[buffer(6)]],
    uint tg[[threadgroup_position_in_grid]], uint sg[[simdgroup_index_in_threadgroup]], uint tid[[thread_index_in_threadgroup]]) {
    threadgroup float part[8*256];
    const uint M8 = (M + 7u)/8u*8u, R8 = (R + 7u)/8u*8u;
    const lora_tile t = lora_tile_at(tg, M8, R8);
    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float,8,8>(0.0f), a01 = a00, a10 = a00, a11 = a00;
    simdgroup_half8x8 x0, x1, w0, w1;
    for (uint k = sg*8u; k < K; k += 64u) {
        simdgroup_load(x0, X + t.m0*K + k, K);
        simdgroup_load(w0, A + t.n0*K + k, K, ulong2(0), true);
        simdgroup_multiply_accumulate(a00, x0, w0, a00);
        if (t.n1) { simdgroup_load(w1, A + (t.n0 + 8u)*K + k, K, ulong2(0), true); simdgroup_multiply_accumulate(a01, x0, w1, a01); }
        if (t.m1) {
            simdgroup_load(x1, X + (t.m0 + 8u)*K + k, K);
            simdgroup_multiply_accumulate(a10, x1, w0, a10);
            if (t.n1) simdgroup_multiply_accumulate(a11, x1, w1, a11);
        }
    }
    threadgroup float* p = part + sg*256u;
    simdgroup_store(a00, p, 16); simdgroup_store(a01, p + 8, 16);
    simdgroup_store(a10, p + 128, 16); simdgroup_store(a11, p + 136, 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint m = t.m0 + (tid >> 4u), r = t.n0 + (tid & 15u);
    if (m >= M8 || r >= R8) return;
    float v = 0.0f;
    for (uint i = 0; i < 8u; i++) v += part[i*256u + tid];
    T[m*R8 + r] = v*scale;
}

// lora_up_f16: one simdgroup owns a tile. ldo is out's row width; rows past M are left as they are. Grid = ceil(M8/16) *
// ceil(Out/16) * 32 threads.
kernel void lora_up_f16(device const float* T[[buffer(0)]], device const half* B[[buffer(1)]], device half* out[[buffer(2)]],
    constant uint& M[[buffer(3)]], constant uint& R[[buffer(4)]], constant uint& Out[[buffer(5)]], constant uint& ldo[[buffer(6)]],
    constant uint& off[[buffer(7)]], uint tid[[thread_position_in_grid]]) {
    const uint M8 = (M + 7u)/8u*8u, R8 = (R + 7u)/8u*8u;
    const lora_tile t = lora_tile_at(tid >> 5u, M8, Out);
    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float,8,8>(0.0f), a01 = a00, a10 = a00, a11 = a00;
    simdgroup_float8x8 x0, x1;
    simdgroup_half8x8 w0, w1;
    for (uint k = 0; k < R8; k += 8u) {
        simdgroup_load(x0, T + t.m0*R8 + k, R8);
        simdgroup_load(w0, B + t.n0*R + k, R, ulong2(0), true);
        simdgroup_multiply_accumulate(a00, x0, w0, a00);
        if (t.n1) { simdgroup_load(w1, B + (t.n0 + 8u)*R + k, R, ulong2(0), true); simdgroup_multiply_accumulate(a01, x0, w1, a01); }
        if (t.m1) {
            simdgroup_load(x1, T + (t.m0 + 8u)*R8 + k, R8);
            simdgroup_multiply_accumulate(a10, x1, w0, a10);
            if (t.n1) simdgroup_multiply_accumulate(a11, x1, w1, a11);
        }
    }
    const ushort2 fr = frag_at(ushort(tid & 31u));
    gemm_epilogue_ld(a00, t.m0, t.n0, M, Out, ldo, off, out, T, 2u, fr);
    if (t.n1) gemm_epilogue_ld(a01, t.m0, t.n0 + 8u, M, Out, ldo, off, out, T, 2u, fr);
    if (t.m1) gemm_epilogue_ld(a10, t.m0 + 8u, t.n0, M, Out, ldo, off, out, T, 2u, fr);
    if (t.m1 && t.n1) gemm_epilogue_ld(a11, t.m0 + 8u, t.n0 + 8u, M, Out, ldo, off, out, T, 2u, fr);
}
