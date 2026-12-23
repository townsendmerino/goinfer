// gemv_w4f16_* — opt-in W4F16 decode GEMV kernels in the f16-activation regime (no int8
// activation quantization). Fidelity-gated opt-in lane (default W4A8 stays unchanged). Covers
// plain dense layers' QKV, o-proj, fused gate+up+activation (written as half), and down-proj
// (gemv_w4f16_qmv_resid); legacy SA kernels stay for fallback and unit tests.
//
// nib2half: the exponent-bias dequant trick named in the brief. A raw 4-bit nibble packed into a
// half's mantissa bits [9:6] with a FIXED exponent field (biased 15 = 2^0) gives the half value
// 1.0 + nibble/16 (nibble<<6 never overflows the 10-bit mantissa: max 15<<6=960<1024) — no
// int-to-float convert instruction. Subtracting 1.5h centers it ((nibble-8)/16) and *16 recovers
// nibble-8 exactly (small integers are exact in half). Verified against a scalar reference for
// all 16 nibble values before this kernel is dispatched anywhere — see gemv_w4f16_test.go.
inline half nib2half(uint nibble) {
    half v = as_type<half>(ushort(0x3C00u | (nibble << 6)));
    return (v - half(1.5h)) * half(16.0h);
}
// UNP8HV: the half-arithmetic analogue of UNP8V above. Each nibble's dequant is promoted to
// float and the 8-term dot for one uint word is accumulated in float — not left in half — so a
// 32-element group's within-group sum does not inherit half's ~3-decimal-digit precision; only
// the per-group SCALE multiply (sr[g], already half in the existing buffer layout, unchanged)
// stays at its existing precision, matching gemv_w4a8_sa's own scale handling exactly.
#define UNP8HV(xw, a4) ( \
    float(nib2half((xw)&0xFu))      *float((a4)[0].x) + float(nib2half(((xw)>>4)&0xFu)) *float((a4)[0].y) \
  + float(nib2half(((xw)>>8)&0xFu)) *float((a4)[0].z) + float(nib2half(((xw)>>12)&0xFu))*float((a4)[0].w) \
  + float(nib2half(((xw)>>16)&0xFu))*float((a4)[1].x) + float(nib2half(((xw)>>20)&0xFu))*float((a4)[1].y) \
  + float(nib2half(((xw)>>24)&0xFu))*float((a4)[1].z) + float(nib2half(((xw)>>28)&0xFu))*float((a4)[1].w) )
// SA_F16_BODY: gemv_w4a8_sa's SA_BODY with the activation staged as half (from a norm producer
// with NO quantization step, e.g. rmsnorm_f16_act) instead of int8, and no separate activation
// scale — the f16 activation values are already the true values; only the per-group WEIGHT
// scale (sr[g]) still applies, exactly as it does in the int8 kernels.
#define SA_F16_BODY \
    for (uint i=tid;i<K;i+=tgs) As[i]=ax[i]; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    uint G = K>>5u; \
    uint row = tgid*(tgs>>5u) + sgid; \
    device const uint4* wr = wq + (uint)row*G; \
    device const half*  sr = sct + (uint)row*G; \
    float acc = 0.0f; \
    for (uint g=lane; g<G; g+=32u) { \
        uint4 w = wr[g]; threadgroup const half4* a4 = reinterpret_cast<threadgroup const half4*>(As + g*32u); \
        float gi = UNP8HV(w.x,a4) + UNP8HV(w.y,a4+2) + UNP8HV(w.z,a4+4) + UNP8HV(w.w,a4+6); \
        acc += gi * float(sr[g]); \
    } \
    acc = simd_sum(acc);
// gemv_w4f16_sa: base, overwrite-out epilogue (gate|up, no bias — Qwen2.5's shape).
kernel void gemv_w4f16_sa(device const uint4* wq[[buffer(0)]], device const half* sct[[buffer(1)]],
    device const half* ax[[buffer(2)]], device float* out[[buffer(3)]],
    constant uint& K[[buffer(4)]], threadgroup half* As [[threadgroup(0)]], uint tgid[[threadgroup_position_in_grid]],
    uint tid[[thread_index_in_threadgroup]], uint tgs[[threads_per_threadgroup]],
    uint sgid[[simdgroup_index_in_threadgroup]], uint lane[[thread_index_in_simdgroup]]) {
    SA_F16_BODY
    if (lane==0) out[row] = acc;
}
// gemv_w4f16_sa_bias: additive per-row bias, overwrite-out (QKV's shape).
kernel void gemv_w4f16_sa_bias(device const uint4* wq[[buffer(0)]], device const half* sct[[buffer(1)]],
    device const half* ax[[buffer(2)]], device const float* bias[[buffer(3)]], device float* out[[buffer(4)]],
    constant uint& K[[buffer(5)]], threadgroup half* As [[threadgroup(0)]], uint tgid[[threadgroup_position_in_grid]],
    uint tid[[thread_index_in_threadgroup]], uint tgs[[threads_per_threadgroup]],
    uint sgid[[simdgroup_index_in_threadgroup]], uint lane[[thread_index_in_simdgroup]]) {
    SA_F16_BODY
    if (lane==0) out[row] = acc + bias[row];
}
// gemv_w4f16_sa_resid: accumulate into out (o-proj + residual's shape — out IS x at the call site).
kernel void gemv_w4f16_sa_resid(device const uint4* wq[[buffer(0)]], device const half* sct[[buffer(1)]],
    device const half* ax[[buffer(2)]], device float* out[[buffer(3)]],
    constant uint& K[[buffer(4)]], threadgroup half* As [[threadgroup(0)]], uint tgid[[threadgroup_position_in_grid]],
    uint tid[[thread_index_in_threadgroup]], uint tgs[[threads_per_threadgroup]],
    uint sgid[[simdgroup_index_in_threadgroup]], uint lane[[thread_index_in_simdgroup]]) {
    SA_F16_BODY
    if (lane==0) out[row] += acc;
}

// Zero-SRAM half2 (0x64006400u) dual-row group dot: unpacks two rows of 32 int4 nibbles
// (nibble - 8 exact via OR 0x64006400u minus 1032.0h) and accumulates in float2 FMA while
// reading half4 activations directly through L1 cache (no threadgroup SRAM or barrier).
inline void w4f16_dot32_pair(uint4 wv0, uint4 wv1, device const half4* xp,
    float sc0, float sc1, thread float& acc0, thread float& acc1) {
    const uint wa[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
    const uint wb[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
    float2 q0 = float2(0.0f), q1 = float2(0.0f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 v0 = float4(xp[j * 2]);
        const float4 v1 = float4(xp[j * 2 + 1]);
        const float2 x04 = float2(v0.x, v1.x), x15 = float2(v0.y, v1.y);
        const float2 x26 = float2(v0.z, v1.z), x37 = float2(v0.w, v1.w);
        {
            const uint u = wa[j];
            const half2 n04 = as_type<half2>((u & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
            const half2 n15 = as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
            const half2 n26 = as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
            const half2 n37 = as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
            q0 = fma(float2(n04), x04, fma(float2(n15), x15, fma(float2(n26), x26, fma(float2(n37), x37, q0))));
        }
        {
            const uint u = wb[j];
            const half2 n04 = as_type<half2>((u & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
            const half2 n15 = as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
            const half2 n26 = as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
            const half2 n37 = as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
            q1 = fma(float2(n04), x04, fma(float2(n15), x15, fma(float2(n26), x26, fma(float2(n37), x37, q1))));
        }
    }
    acc0 = fma(sc0, q0.x + q0.y, acc0);
    acc1 = fma(sc1, q1.x + q1.y, acc1);
}

// Quarter-SIMD (8 lanes/row, 2 rows/quarter, 8 rows/simdgroup) zero-SRAM W4F16 QMV core.
// Handles any N >= 1 and any K divisible by 32. Grid: ceil(N / (8 * nSG)) * tg, tg in {64, 128}.
#define W4F16_QMV_2RQ_BODY \
    const uint q_id = lane >> 3u; \
    const uint q_lane = lane & 7u; \
    const uint r0 = (tgid * (tgs >> 5u) + sgid) * 8u + q_id * 2u; \
    if (r0 >= N) return; \
    const bool ok1 = (r0 + 1u < N); \
    const uint r1 = ok1 ? (r0 + 1u) : r0; \
    const uint G = K >> 5u; \
    device const uint4* wr0 = wq + (ulong)r0 * G; \
    device const uint4* wr1 = wq + (ulong)r1 * G; \
    device const half*  sr0 = sct + (ulong)r0 * G; \
    device const half*  sr1 = sct + (ulong)r1 * G; \
    device const half4* ax4 = reinterpret_cast<device const half4*>(ax); \
    float acc0 = 0.0f, acc1 = 0.0f; \
    for (uint g = q_lane; g < G; g += 8u) { \
        w4f16_dot32_pair(wr0[g], wr1[g], ax4 + g * 8u, float(sr0[g]), float(sr1[g]), acc0, acc1); \
    } \
    acc0 += simd_shuffle_down(acc0, 4); acc0 += simd_shuffle_down(acc0, 2); acc0 += simd_shuffle_down(acc0, 1); \
    acc1 += simd_shuffle_down(acc1, 4); acc1 += simd_shuffle_down(acc1, 2); acc1 += simd_shuffle_down(acc1, 1);

kernel void gemv_w4f16_qmv(device const uint4* wq[[buffer(0)]], device const half* sct[[buffer(1)]],
    device const half* ax[[buffer(2)]], device float* out[[buffer(3)]],
    constant uint& K[[buffer(4)]], constant uint& N[[buffer(5)]],
    uint tgid[[threadgroup_position_in_grid]], uint tgs[[threads_per_threadgroup]],
    uint sgid[[simdgroup_index_in_threadgroup]], uint lane[[thread_index_in_simdgroup]]) {
    W4F16_QMV_2RQ_BODY
    if (q_lane == 0u) {
        out[r0] = acc0;
        if (ok1) out[r0 + 1u] = acc1;
    }
}

kernel void gemv_w4f16_qmv_bias(device const uint4* wq[[buffer(0)]], device const half* sct[[buffer(1)]],
    device const half* ax[[buffer(2)]], device const float* bias[[buffer(3)]], device float* out[[buffer(4)]],
    constant uint& K[[buffer(5)]], constant uint& N[[buffer(6)]],
    uint tgid[[threadgroup_position_in_grid]], uint tgs[[threads_per_threadgroup]],
    uint sgid[[simdgroup_index_in_threadgroup]], uint lane[[thread_index_in_simdgroup]]) {
    W4F16_QMV_2RQ_BODY
    if (q_lane == 0u) {
        out[r0] = acc0 + bias[r0];
        if (ok1) out[r0 + 1u] = acc1 + bias[r0 + 1u];
    }
}

// gemv_w4f16_qmv_bias_exact: gemv_w4f16_qmv_bias for exact whole-threadgroup row counts
// (rows % (8 * nSG) == 0), requiring no N uniform buffer.
kernel void gemv_w4f16_qmv_bias_exact(device const uint4* wq[[buffer(0)]], device const half* sct[[buffer(1)]],
    device const half* ax[[buffer(2)]], device const float* bias[[buffer(3)]], device float* out[[buffer(4)]],
    constant uint& K[[buffer(5)]],
    uint tgid[[threadgroup_position_in_grid]], uint tgs[[threads_per_threadgroup]],
    uint sgid[[simdgroup_index_in_threadgroup]], uint lane[[thread_index_in_simdgroup]]) {
    const uint q_id = lane >> 3u;
    const uint q_lane = lane & 7u;
    const uint r0 = (tgid * (tgs >> 5u) + sgid) * 8u + q_id * 2u;
    const uint r1 = r0 + 1u;
    const uint G = K >> 5u;
    device const uint4* wr0 = wq + (ulong)r0 * G;
    device const uint4* wr1 = wq + (ulong)r1 * G;
    device const half*  sr0 = sct + (ulong)r0 * G;
    device const half*  sr1 = sct + (ulong)r1 * G;
    device const half4* ax4 = reinterpret_cast<device const half4*>(ax);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint g = q_lane; g < G; g += 8u) {
        w4f16_dot32_pair(wr0[g], wr1[g], ax4 + g * 8u, float(sr0[g]), float(sr1[g]), acc0, acc1);
    }
    acc0 += simd_shuffle_down(acc0, 4); acc0 += simd_shuffle_down(acc0, 2); acc0 += simd_shuffle_down(acc0, 1);
    acc1 += simd_shuffle_down(acc1, 4); acc1 += simd_shuffle_down(acc1, 2); acc1 += simd_shuffle_down(acc1, 1);
    if (q_lane == 0u) {
        out[r0] = acc0 + bias[r0];
        out[r1] = acc1 + bias[r1];
    }
}

kernel void gemv_w4f16_qmv_resid(device const uint4* wq[[buffer(0)]], device const half* sct[[buffer(1)]],
    device const half* ax[[buffer(2)]], device float* out[[buffer(3)]],
    constant uint& K[[buffer(4)]], constant uint& N[[buffer(5)]],
    uint tgid[[threadgroup_position_in_grid]], uint tgs[[threads_per_threadgroup]],
    uint sgid[[simdgroup_index_in_threadgroup]], uint lane[[thread_index_in_simdgroup]]) {
    W4F16_QMV_2RQ_BODY
    if (q_lane == 0u) {
        out[r0] += acc0;
        if (ok1) out[r0 + 1u] += acc1;
    }
}

// Self-contained gated activation matching decode_mlp.metal's glu_act_pinned (ACT_GELU_TANH=0,
// ACT_SILU=1, ACT_GELU=3) so this file does not depend on decode_mlp.metal's join order.
inline float w4f16_glu_act(float x, uint act) {
    if (act == 1u) return x / (1.0f + precise::exp(-x));
    if (act == 3u) {
        float ax = fabs(x * 0.7071067811865475f);
        float t = 1.0f / (1.0f + 0.3275911f * ax);
        float p = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
        float r = 1.0f - p * exp(-ax * ax);
        return 0.5f * x * (1.0f + (x < 0.0f ? -r : r));
    }
    float a = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + precise::tanh(clamp(a, -15.0f, 15.0f)));
}

// Fused gate_proj + up_proj + gated activation -> half[I] in one zero-SRAM dispatch.
// guW / guS hold [gate(0..I-1) | up(I..2*I-1)]. Quarter-SIMD (8 lanes) computes one output
// index out_r reading ax once for both gate and up; 4 outputs/SG, 16 outputs/TG at tg=128.
kernel void gemv_w4f16_qmv_swiglu(device const uint4* guW[[buffer(0)]], device const half* guS[[buffer(1)]],
    device const half* ax[[buffer(2)]], device half* out[[buffer(3)]],
    constant uint& K[[buffer(4)]], constant uint& I[[buffer(5)]], constant uint& act[[buffer(6)]],
    uint tgid[[threadgroup_position_in_grid]], uint tgs[[threads_per_threadgroup]],
    uint sgid[[simdgroup_index_in_threadgroup]], uint lane[[thread_index_in_simdgroup]]) {
    const uint q_id = lane >> 3u;
    const uint q_lane = lane & 7u;
    const uint out_r = (tgid * (tgs >> 5u) + sgid) * 4u + q_id;
    if (out_r >= I) return;
    const uint G = K >> 5u;
    device const uint4* wg = guW + (ulong)out_r * G;
    device const uint4* wu = guW + (ulong)(I + out_r) * G;
    device const half*  sg = guS + (ulong)out_r * G;
    device const half*  su = guS + (ulong)(I + out_r) * G;
    device const half4* ax4 = reinterpret_cast<device const half4*>(ax);
    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint g = q_lane; g < G; g += 8u) {
        w4f16_dot32_pair(wg[g], wu[g], ax4 + g * 8u, float(sg[g]), float(su[g]), acc_g, acc_u);
    }
    acc_g += simd_shuffle_down(acc_g, 4); acc_g += simd_shuffle_down(acc_g, 2); acc_g += simd_shuffle_down(acc_g, 1);
    acc_u += simd_shuffle_down(acc_u, 4); acc_u += simd_shuffle_down(acc_u, 2); acc_u += simd_shuffle_down(acc_u, 1);
    if (q_lane == 0u) {
        out[out_r] = half(clamp(w4f16_glu_act(acc_g, act) * acc_u, -65504.0f, 65504.0f));
    }
}


// The batched step's forms of gemv_w4f16_qmv_{bias,resid,swiglu}: M activation rows against one read of the weights. Bindings are
// the one-row kernel's, with activation row m at ax + m*K and output row m at out + m*N (swiglu: m*I). Each row's accumulation is
// w4f16_dot32_pair's, term for term and in its order, so a row's output is the one-row kernel's bits: change the two together.
template<uint M> inline void w4f16_dot32_pair_rows(uint4 wv0, uint4 wv1, device const half4* xp, uint stride4,
    float sc0, float sc1, thread float* acc0, thread float* acc1) {
    const uint wa[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
    const uint wb[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
    float2 q0[M], q1[M];
    #pragma unroll
    for (uint m = 0; m < M; ++m) { q0[m] = float2(0.0f); q1[m] = float2(0.0f); }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint u = wa[j], w = wb[j];
        const float2 a04 = float2(as_type<half2>((u & 0x000F000Fu) | 0x64006400u) - half2(1032.0h));
        const float2 a15 = float2(as_type<half2>(((u >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h));
        const float2 a26 = float2(as_type<half2>(((u >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h));
        const float2 a37 = float2(as_type<half2>(((u >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h));
        const float2 b04 = float2(as_type<half2>((w & 0x000F000Fu) | 0x64006400u) - half2(1032.0h));
        const float2 b15 = float2(as_type<half2>(((w >> 4u)  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h));
        const float2 b26 = float2(as_type<half2>(((w >> 8u)  & 0x000F000Fu) | 0x64006400u) - half2(1032.0h));
        const float2 b37 = float2(as_type<half2>(((w >> 12u) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h));
        #pragma unroll
        for (uint m = 0; m < M; ++m) {
            const float4 v0 = float4(xp[m * stride4 + j * 2]);
            const float4 v1 = float4(xp[m * stride4 + j * 2 + 1]);
            const float2 x04 = float2(v0.x, v1.x), x15 = float2(v0.y, v1.y);
            const float2 x26 = float2(v0.z, v1.z), x37 = float2(v0.w, v1.w);
            q0[m] = fma(a04, x04, fma(a15, x15, fma(a26, x26, fma(a37, x37, q0[m]))));
            q1[m] = fma(b04, x04, fma(b15, x15, fma(b26, x26, fma(b37, x37, q1[m]))));
        }
    }
    #pragma unroll
    for (uint m = 0; m < M; ++m) {
        acc0[m] = fma(sc0, q0[m].x + q0[m].y, acc0[m]);
        acc1[m] = fma(sc1, q1[m].x + q1[m].y, acc1[m]);
    }
}
// The two weight rows ra and rb against all M activation rows, reduced: lane 0 of the quarter-simdgroup holds the sums.
template<uint M> inline void w4f16_pair_rows(device const uint4* wq, device const half* sct, device const half* ax,
    uint ra, uint rb, uint K, uint q_lane, thread float* acc0, thread float* acc1) {
    const uint G = K >> 5u;
    device const uint4* wa = wq + (ulong)ra * G;
    device const uint4* wb = wq + (ulong)rb * G;
    device const half*  sa = sct + (ulong)ra * G;
    device const half*  sb = sct + (ulong)rb * G;
    device const half4* ax4 = reinterpret_cast<device const half4*>(ax);
    #pragma unroll
    for (uint m = 0; m < M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
    for (uint g = q_lane; g < G; g += 8u) {
        w4f16_dot32_pair_rows<M>(wa[g], wb[g], ax4 + g * 8u, K >> 2u, float(sa[g]), float(sb[g]), acc0, acc1);
    }
    #pragma unroll
    for (uint m = 0; m < M; ++m) {
        acc0[m] += simd_shuffle_down(acc0[m], 4); acc0[m] += simd_shuffle_down(acc0[m], 2); acc0[m] += simd_shuffle_down(acc0[m], 1);
        acc1[m] += simd_shuffle_down(acc1[m], 4); acc1[m] += simd_shuffle_down(acc1[m], 2); acc1[m] += simd_shuffle_down(acc1[m], 1);
    }
}

template<uint M> kernel void gemv_w4f16_qmv_bias_rows(device const uint4* wq[[buffer(0)]], device const half* sct[[buffer(1)]],
    device const half* ax[[buffer(2)]], device const float* bias[[buffer(3)]], device float* out[[buffer(4)]],
    constant uint& K[[buffer(5)]], constant uint& N[[buffer(6)]],
    uint tgid[[threadgroup_position_in_grid]], uint tgs[[threads_per_threadgroup]],
    uint sgid[[simdgroup_index_in_threadgroup]], uint lane[[thread_index_in_simdgroup]]) {
    const uint r0 = (tgid * (tgs >> 5u) + sgid) * 8u + (lane >> 3u) * 2u;
    if (r0 >= N) return;
    const bool ok1 = (r0 + 1u < N);
    float acc0[M], acc1[M];
    w4f16_pair_rows<M>(wq, sct, ax, r0, ok1 ? r0 + 1u : r0, K, lane & 7u, acc0, acc1);
    if ((lane & 7u) != 0u) return;
    #pragma unroll
    for (uint m = 0; m < M; ++m) {
        out[m * N + r0] = acc0[m] + bias[r0];
        if (ok1) out[m * N + r0 + 1u] = acc1[m] + bias[r0 + 1u];
    }
}

template<uint M> kernel void gemv_w4f16_qmv_resid_rows(device const uint4* wq[[buffer(0)]], device const half* sct[[buffer(1)]],
    device const half* ax[[buffer(2)]], device float* out[[buffer(3)]],
    constant uint& K[[buffer(4)]], constant uint& N[[buffer(5)]],
    uint tgid[[threadgroup_position_in_grid]], uint tgs[[threads_per_threadgroup]],
    uint sgid[[simdgroup_index_in_threadgroup]], uint lane[[thread_index_in_simdgroup]]) {
    const uint r0 = (tgid * (tgs >> 5u) + sgid) * 8u + (lane >> 3u) * 2u;
    if (r0 >= N) return;
    const bool ok1 = (r0 + 1u < N);
    float acc0[M], acc1[M];
    w4f16_pair_rows<M>(wq, sct, ax, r0, ok1 ? r0 + 1u : r0, K, lane & 7u, acc0, acc1);
    if ((lane & 7u) != 0u) return;
    #pragma unroll
    for (uint m = 0; m < M; ++m) {
        out[m * N + r0] += acc0[m];
        if (ok1) out[m * N + r0 + 1u] += acc1[m];
    }
}

template<uint M> kernel void gemv_w4f16_qmv_swiglu_rows(device const uint4* guW[[buffer(0)]], device const half* guS[[buffer(1)]],
    device const half* ax[[buffer(2)]], device half* out[[buffer(3)]],
    constant uint& K[[buffer(4)]], constant uint& I[[buffer(5)]], constant uint& act[[buffer(6)]],
    uint tgid[[threadgroup_position_in_grid]], uint tgs[[threads_per_threadgroup]],
    uint sgid[[simdgroup_index_in_threadgroup]], uint lane[[thread_index_in_simdgroup]]) {
    const uint out_r = (tgid * (tgs >> 5u) + sgid) * 4u + (lane >> 3u);
    if (out_r >= I) return;
    float acc_g[M], acc_u[M];
    w4f16_pair_rows<M>(guW, guS, ax, out_r, I + out_r, K, lane & 7u, acc_g, acc_u);
    if ((lane & 7u) != 0u) return;
    #pragma unroll
    for (uint m = 0; m < M; ++m) out[m * I + out_r] = half(clamp(w4f16_glu_act(acc_g[m], act) * acc_u[m], -65504.0f, 65504.0f));
}

#define W4F16_ROWS_INST(M) \
template [[host_name("gemv_w4f16_qmv_bias_rows" #M)]] kernel decltype(gemv_w4f16_qmv_bias_rows<M>) gemv_w4f16_qmv_bias_rows<M>; \
template [[host_name("gemv_w4f16_qmv_resid_rows" #M)]] kernel decltype(gemv_w4f16_qmv_resid_rows<M>) gemv_w4f16_qmv_resid_rows<M>; \
template [[host_name("gemv_w4f16_qmv_swiglu_rows" #M)]] kernel decltype(gemv_w4f16_qmv_swiglu_rows<M>) gemv_w4f16_qmv_swiglu_rows<M>;
W4F16_ROWS_INST(2)
W4F16_ROWS_INST(3)
W4F16_ROWS_INST(4)
