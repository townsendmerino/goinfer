// gemv_w4f16_* — R1: a decode GEMV in the f16-FMA regime MLX and
// llama.cpp use, instead of gemv_w4a8_sa's int8-activation W4A8 regime. NOT bit-identical to the
// shipped path (no int8 activation quantization at all — arguably HIGHER fidelity, not lower;
// still a fidelity-gated lane per the 2026-09-18 owner decision, §4). First slice only: the plain
// dense (non-MoE, non-paged, non-sandwich, non-DeltaNet) QKV/o-proj/gate-up path — the down-proj
// (gemv_w4a8_resid, the "coal" family, a different kernel shape entirely) stays W4A8 for now.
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
        out[out_r] = half(w4f16_glu_act(acc_g, act) * acc_u);
    }
}

