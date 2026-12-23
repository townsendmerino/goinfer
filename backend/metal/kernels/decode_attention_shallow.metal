
// attention_shallow is decode attention below attnFADepthFloor keys, at head dim 32*V (V = 2 and 4): one threadgroup of 32
// simdgroups per query head. Each simdgroup walks every 32nd key, its 32 lanes holding V dimensions each, so a key's row is one
// coalesced read, and keeps a running softmax: the largest score so far (m), the weight sum (l) and the weighted V sum (o), both
// relative to m. The 32 partials are then merged after one 32x32 transpose through threadgroup memory. m starts at -FLT_MAX, not
// -INFINITY, because the library compiles with fast math: a simdgroup with no key then merges with weight exp(-FLT_MAX - m) = 0.
//
// It is not bit-identical to `attention`, whose scores and sums reduce in another order. The group shape is fixed
// (ShallowAttnThreads threads, SIMD width 32), and it has no window, sink or int8 K/V: the host's canUseAttnShallowAt keeps such
// layers off it. mc3_attention_shallow_rows (batch_rows.go) is derived from this text.
template <uint V>
kernel void attention_shallow(device const float* q[[buffer(0)]], device const half* kc[[buffer(1)]],
    device const half* vc[[buffer(2)]], device float* out[[buffer(3)]], constant uint& nH[[buffer(4)]],
    constant uint& nKV[[buffer(5)]], constant uint& nKeys[[buffer(6)]], constant float& scale[[buffer(7)]],
    device const uint* kt[[buffer(8)]],
    uint qh[[threadgroup_position_in_grid]], uint sg[[simdgroup_index_in_threadgroup]], uint lane[[thread_index_in_simdgroup]]) {
    const uint hd = 32u*V;
    const uint kvDim = nKV*hd, kvh = qh / (nH/nKV);
    device const float* qr = q + qh*hd + lane*V;
    device const half* kb = kc + kvh*hd + lane*V;
    device const half* vb = vc + kvh*hd + lane*V;
    threadgroup float outs[1024];
    threadgroup float ms[32];
    threadgroup float ls[32];

    float qv[V], o[V];
    for (uint j = 0u; j < V; j++) { qv[j] = qr[j]*scale; o[j] = 0.0f; }
    float m = -FLT_MAX, l = 0.0f;
    for (uint s = sg; s < nKeys; s += 32u) {
        uint row = kv_row(kt, s) * kvDim;
        float a = 0.0f;
        for (uint j = 0u; j < V; j++) a += qv[j]*float(kb[row + j]);
        float score = attn_score(simd_sum(a));
        float mNew = max(m, score), keep = exp(m - mNew), p = exp(score - mNew);
        m = mNew;
        l = l*keep + p;
        for (uint j = 0u; j < V; j++) o[j] = o[j]*keep + p*float(vb[row + j]);
    }

    if (lane == 0u) { ms[sg] = m; ls[sg] = l; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mg = ms[lane], w = exp(mg - simd_max(mg)), total = simd_sum(ls[lane]*w); // lane i weighs simdgroup i's partial
    for (uint j = 0u; j < V; j++) {
        outs[lane*32u + sg] = o[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[j] = simd_sum(outs[sg*32u + lane] * w) / total; // simdgroup sg now holds dimensions sg*V .. sg*V + V-1
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u) for (uint j = 0u; j < V; j++) out[qh*hd + sg*V + j] = o[j];
}
typedef decltype(attention_shallow<4>) attention_shallow_t;
template [[host_name("attention_shallow_hd64")]] kernel attention_shallow_t attention_shallow<2>;
template [[host_name("attention_shallow_hd128")]] kernel attention_shallow_t attention_shallow<4>;
