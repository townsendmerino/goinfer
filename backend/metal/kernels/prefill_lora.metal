// A bound LoRA adapter's delta over a pass's rows, out[m, off+o] += scale * sum_r B[o, r] * (sum_k A[r, k] * X[m, k]), as two
// dispatches: lora_down_f16 writes T = X * A^T, lora_up_f16 adds scale * T * B^T into the projection's own columns of out. X is the
// f16 activation the base projection read, T is f32, and a row's result does not depend on the rows computed beside it.
//
// lora_down_f16: one simdgroup owns one row and up to four ranks. Grid = M * ceil(R/4) * 32 threads. K is a multiple of 32
// (resident.prefillUnaligned).
kernel void lora_down_f16(device const half4* X[[buffer(0)]], device const half4* A[[buffer(1)]], device float* T[[buffer(2)]],
    constant uint& K[[buffer(3)]], constant uint& R[[buffer(4)]], uint tid[[thread_position_in_grid]]) {
    const uint sg = tid >> 5u, lane = tid & 31u, kv = K/4u, rq = (R + 3u)/4u;
    const uint m = sg/rq, r0 = (sg % rq)*4u, nr = min(R - r0, 4u);
    device const half4* x = X + m*kv;
    device const half4* a = A + r0*kv;
    float4 s = float4(0.0f);
    for (uint j = lane; j < kv; j += 32u) {
        const float4 xj = float4(x[j]);
        for (uint i = 0; i < nr; i++) s[i] += dot(xj, float4(a[i*kv + j]));
    }
    s = simd_sum(s);
    if (lane < nr) T[m*R + r0 + lane] = s[lane];
}

// lora_up_f16: one thread owns one output of one row. Grid = M * Out threads; ldo is out's row width.
kernel void lora_up_f16(device const float* T[[buffer(0)]], device const half* B[[buffer(1)]], device half* out[[buffer(2)]],
    constant uint& R[[buffer(3)]], constant uint& Out[[buffer(4)]], constant float& scale[[buffer(5)]],
    constant uint& ldo[[buffer(6)]], constant uint& off[[buffer(7)]], uint tid[[thread_position_in_grid]]) {
    const uint m = tid/Out, o = tid % Out;
    device const float* t = T + m*R;
    device const half* b = B + o*R;
    float acc = 0.0f;
    uint r = 0;
    for (; r + 4u <= R; r += 4u) {
        acc += dot(float4(*(device const packed_float4*)(t + r)), float4(half4(*(device const packed_half4*)(b + r))));
    }
    for (; r < R; r++) acc += t[r]*float(b[r]);
    device half* y = out + m*ldo + off + o;
    *y = half(float(*y) + scale*acc);
}
