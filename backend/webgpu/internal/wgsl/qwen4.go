package wgsl

// Qwen4-MoE (qwen4_moe / qwen4_moe_text) WGSL compute shaders:
// 4-stream gated residual hyper-connections, configurable sigmoid/SiLU Gated-DeltaNet output
// norm, QSA partial NeoX RoPE + KV store, QSA indexer query norm+RoPE, key block compression,
// group scoring, tiled online-softmax block-sparse GQA attention (f32 KV), and PLE signed-sqrt
// gating + dilated causal depthwise convolution. All rotary angles arrive precomputed in f64
// from the host (cosBuf/sinBuf), so no shader calls WGSL sin/cos.

const Qwen4RepStreamsWGSL = `
struct P { hcCount: u32, h: u32, _a: u32, _b: u32 };
@group(0) @binding(0) var<storage, read>       src:   array<f32>;
@group(0) @binding(1) var<storage, read_write> hyper: array<f32>;
@group(0) @binding(2) var<uniform>             p:     P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.hcCount * p.h) { return; }
    hyper[i] = src[i % p.h];
}
`

// Qwen4GroupedRMSNormWGSL runs grouped (1+w) RMSNorm over groups contiguous rows of length groupSize.
// Dispatch (groups, 1, 1) with workgroup_size(128). Safe in-place (dst == src) when bound separately or copied.
const Qwen4GroupedRMSNormWGSL = `
struct P { groups: u32, groupSize: u32, eps: f32, _a: u32 };
@group(0) @binding(0) var<storage, read>       src: array<f32>;
@group(0) @binding(1) var<storage, read>       w:   array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform>             p:   P;
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let g = wid.x;
    if (g >= p.groups) { return; }
    let tid = lid.x;
    let off = g * p.groupSize;
    var ss: f32 = 0.0;
    for (var i: u32 = tid; i < p.groupSize; i = i + 128u) {
        let v = src[off + i];
        ss = ss + v * v;
    }
    red[tid] = ss;
    workgroupBarrier();
    var o: u32 = 64u;
    loop {
        if (o == 0u) { break; }
        if (tid < o) { red[tid] = red[tid] + red[tid + o]; }
        workgroupBarrier();
        o = o >> 1u;
    }
    let inv = 1.0 / sqrt(red[0] / f32(p.groupSize) + p.eps);
    workgroupBarrier();
    for (var i: u32 = tid; i < p.groupSize; i = i + 128u) {
        dst[off + i] = (src[off + i] * inv) * (1.0 + w[off + i]);
    }
}
`

const Qwen4HCSiLUScaleWGSL = `
struct P { n: u32, invHC: f32, _a: u32, _b: u32 };
@group(0) @binding(0) var<storage, read_write> down: array<f32>;
@group(0) @binding(1) var<uniform>             p:    P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) { return; }
    let v = down[i] * p.invHC;
    down[i] = v / (1.0 + exp(-v));
}
`

const Qwen4HCMixCombineWGSL = `
struct P { hcCount: u32, h: u32, invHC: f32, _a: u32 };
@group(0) @binding(0) var<storage, read>       up:      array<f32>;
@group(0) @binding(1) var<storage, read>       normBuf: array<f32>;
@group(0) @binding(2) var<storage, read_write> mixed:   array<f32>;
@group(0) @binding(3) var<uniform>             p:       P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= p.h) { return; }
    var acc: f32 = 0.0;
    for (var s: u32 = 0u; s < p.hcCount; s = s + 1u) {
        let idx = s * p.h + j;
        let g = 1.0 / (1.0 + exp(-up[idx]));
        acc = acc + g * normBuf[idx];
    }
    mixed[j] = acc * p.invHC;
}
`

const Qwen4HCInjectGateWGSL = `
struct P { hcCount: u32, invHC: f32, _a: u32, _b: u32 };
@group(0) @binding(0) var<storage, read_write> inj: array<f32>;
@group(0) @binding(1) var<uniform>             p:   P;
@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
    if (s >= p.hcCount) { return; }
    let v = inj[s] * p.invHC;
    inj[s] = 2.0 / (1.0 + exp(-v));
}
`

const Qwen4InjectResidualWGSL = `
struct P { hcCount: u32, h: u32, _a: u32, _b: u32 };
@group(0) @binding(0) var<storage, read_write> hyper:  array<f32>;
@group(0) @binding(1) var<storage, read>       subOut: array<f32>;
@group(0) @binding(2) var<storage, read>       inj:    array<f32>;
@group(0) @binding(3) var<uniform>             p:      P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.hcCount * p.h) { return; }
    let s = i / p.h;
    let j = i - s * p.h;
    hyper[i] = hyper[i] + subOut[j] * inj[s];
}
`

// Qwen4DeltaGNormWGSL runs Gated DeltaNet output RMSNorm (standard w, not 1+w) with configurable
// output gate activation (useSigmoid != 0 -> sigmoid(z), else silu(z)).
const Qwen4DeltaGNormWGSL = `
struct P { nv: u32, hv: u32, eps: f32, useSigmoid: u32 };
@group(0) @binding(0) var<storage, read>       core:  array<f32>;
@group(0) @binding(1) var<storage, read>       z:     array<f32>;
@group(0) @binding(2) var<storage, read>       normW: array<f32>;
@group(0) @binding(3) var<storage, read_write> out:   array<f32>;
@group(0) @binding(4) var<uniform>             p:     P;
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wid.x;
    if (h >= p.nv) { return; }
    let tid = lid.x;
    let base = h * p.hv;
    var ss: f32 = 0.0;
    for (var i: u32 = tid; i < p.hv; i = i + 128u) {
        let c = core[base + i];
        ss = ss + c * c;
    }
    red[tid] = ss;
    workgroupBarrier();
    var o: u32 = 64u;
    loop {
        if (o == 0u) { break; }
        if (tid < o) { red[tid] = red[tid] + red[tid + o]; }
        workgroupBarrier();
        o = o >> 1u;
    }
    let inv = 1.0 / sqrt(red[0] / f32(p.hv) + p.eps);
    workgroupBarrier();
    for (var i: u32 = tid; i < p.hv; i = i + 128u) {
        let g = (core[base + i] * inv) * normW[i];
        let zv = z[base + i];
        var act: f32 = zv / (1.0 + exp(-zv));
        if (p.useSigmoid != 0u) { act = 1.0 / (1.0 + exp(-zv)); }
        out[base + i] = g * act;
    }
}
`

// Qwen4QSARoPEKVStoreWGSL applies partial NeoX RoPE in place to q[nH*hd] and k[nKV*hd] using
// host-precomputed cosBuf/sinBuf, and appends k and v to f32 kCache/vCache at row pos.
// Dispatch (nH + nKV, 1, 1) with workgroup_size(128).
const Qwen4QSARoPEKVStoreWGSL = `
struct P { nH: u32, nKV: u32, hd: u32, halfDim: u32, pos: u32, _a: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var<storage, read_write> q:      array<f32>;
@group(0) @binding(1) var<storage, read_write> k:      array<f32>;
@group(0) @binding(2) var<storage, read>       v:      array<f32>;
@group(0) @binding(3) var<storage, read_write> kCache: array<f32>;
@group(0) @binding(4) var<storage, read_write> vCache: array<f32>;
@group(0) @binding(5) var<storage, read>       cosBuf: array<f32>;
@group(0) @binding(6) var<storage, read>       sinBuf: array<f32>;
@group(0) @binding(7) var<uniform>             p:      P;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let b = wid.x;
    let tid = lid.x;
    if (b < p.nH) {
        let base = b * p.hd;
        for (var d: u32 = tid; d < p.halfDim; d = d + 128u) {
            let c = cosBuf[d];
            let s = sinBuf[d];
            let x0 = q[base + d];
            let x1 = q[base + d + p.halfDim];
            q[base + d] = x0 * c - x1 * s;
            q[base + d + p.halfDim] = x1 * c + x0 * s;
        }
    } else if (b < p.nH + p.nKV) {
        let kh = b - p.nH;
        let base = kh * p.hd;
        for (var d: u32 = tid; d < p.halfDim; d = d + 128u) {
            let c = cosBuf[d];
            let s = sinBuf[d];
            let x0 = k[base + d];
            let x1 = k[base + d + p.halfDim];
            k[base + d] = x0 * c - x1 * s;
            k[base + d + p.halfDim] = x1 * c + x0 * s;
        }
        workgroupBarrier();
        let kvDim = p.nKV * p.hd;
        let dstOff = p.pos * kvDim + base;
        for (var d: u32 = tid; d < p.hd; d = d + 128u) {
            kCache[dstOff + d] = k[base + d];
            vCache[dstOff + d] = v[base + d];
        }
    }
}
`

// Qwen4QSAIQNormRoPEWGSL runs per-head (1+w) RMSNorm on iq[idxNH*idxHD] followed by partial NeoX RoPE.
// Dispatch (idxNH, 1, 1) with workgroup_size(128).
const Qwen4QSAIQNormRoPEWGSL = `
struct P { idxNH: u32, idxHD: u32, halfDim: u32, eps: f32 };
@group(0) @binding(0) var<storage, read_write> iq:     array<f32>;
@group(0) @binding(1) var<storage, read>       qNormW: array<f32>;
@group(0) @binding(2) var<storage, read>       cosBuf: array<f32>;
@group(0) @binding(3) var<storage, read>       sinBuf: array<f32>;
@group(0) @binding(4) var<uniform>             p:      P;
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wid.x;
    if (h >= p.idxNH) { return; }
    let tid = lid.x;
    let base = h * p.idxHD;
    var ss: f32 = 0.0;
    for (var i: u32 = tid; i < p.idxHD; i = i + 128u) {
        let v = iq[base + i];
        ss = ss + v * v;
    }
    red[tid] = ss;
    workgroupBarrier();
    var o: u32 = 64u;
    loop {
        if (o == 0u) { break; }
        if (tid < o) { red[tid] = red[tid] + red[tid + o]; }
        workgroupBarrier();
        o = o >> 1u;
    }
    let inv = 1.0 / sqrt(red[0] / f32(p.idxHD) + p.eps);
    workgroupBarrier();
    for (var i: u32 = tid; i < p.idxHD; i = i + 128u) {
        iq[base + i] = (iq[base + i] * inv) * (1.0 + qNormW[i]);
    }
    storageBarrier();
    for (var d: u32 = tid; d < p.halfDim; d = d + 128u) {
        let c = cosBuf[d];
        let s = sinBuf[d];
        let x0 = iq[base + d];
        let x1 = iq[base + d + p.halfDim];
        iq[base + d] = x0 * c - x1 * s;
        iq[base + d + p.halfDim] = x1 * c + x0 * s;
    }
}
`

// Qwen4QSAIKCompressWGSL appends ikRaw (at offset ikOff in idxQK) to idxTail[tailIdx*idxHD];
// when doCompress != 0, mean-pools cr rows, applies (1+w) RMSNorm and partial NeoX RoPE, and writes
// idxCompKeys[blockIdxOut*idxHD]. Dispatch (1, 1, 1) with workgroup_size(128). Supports idxHD <= 256.
const Qwen4QSAIKCompressWGSL = `
struct P {
    idxHD: u32, halfDim: u32, cr: u32, tailIdx: u32,
    doCompress: u32, blockIdxOut: u32, ikOff: u32, eps: f32,
};
@group(0) @binding(0) var<storage, read>       idxQK:       array<f32>;
@group(0) @binding(1) var<storage, read_write> idxTail:     array<f32>;
@group(0) @binding(2) var<storage, read_write> idxCompKeys: array<f32>;
@group(0) @binding(3) var<storage, read>       kNormW:      array<f32>;
@group(0) @binding(4) var<storage, read>       cosBlock:    array<f32>;
@group(0) @binding(5) var<storage, read>       sinBlock:    array<f32>;
@group(0) @binding(6) var<uniform>             p:           P;
var<workgroup> red:  array<f32, 128>;
var<workgroup> comp: array<f32, 256>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    for (var j: u32 = tid; j < p.idxHD; j = j + 128u) {
        idxTail[p.tailIdx * p.idxHD + j] = idxQK[p.ikOff + j];
    }
    if (p.doCompress == 0u) { return; }
    storageBarrier();
    let invCR = 1.0 / f32(p.cr);
    var ss: f32 = 0.0;
    for (var j: u32 = tid; j < p.idxHD; j = j + 128u) {
        var acc: f32 = 0.0;
        for (var t: u32 = 0u; t < p.cr; t = t + 1u) {
            acc = acc + idxTail[t * p.idxHD + j];
        }
        let v = acc * invCR;
        comp[j] = v;
        ss = ss + v * v;
    }
    red[tid] = ss;
    workgroupBarrier();
    var o: u32 = 64u;
    loop {
        if (o == 0u) { break; }
        if (tid < o) { red[tid] = red[tid] + red[tid + o]; }
        workgroupBarrier();
        o = o >> 1u;
    }
    let inv = 1.0 / sqrt(red[0] / f32(p.idxHD) + p.eps);
    workgroupBarrier();
    for (var j: u32 = tid; j < p.idxHD; j = j + 128u) {
        comp[j] = (comp[j] * inv) * (1.0 + kNormW[j]);
    }
    workgroupBarrier();
    let dstOff = p.blockIdxOut * p.idxHD;
    for (var j: u32 = tid; j < p.idxHD; j = j + 128u) {
        if (j < p.halfDim) {
            let c = cosBlock[j];
            let s = sinBlock[j];
            let x0 = comp[j];
            let x1 = comp[j + p.halfDim];
            idxCompKeys[dstOff + j] = x0 * c - x1 * s;
            idxCompKeys[dstOff + j + p.halfDim] = x1 * c + x0 * s;
        } else if (j >= 2u * p.halfDim) {
            idxCompKeys[dstOff + j] = comp[j];
        }
    }
}
`

const Qwen4QSAScoreGroupsWGSL = `
struct P { nGroups: u32, idxNH: u32, idxHD: u32, invSqrtIdx: f32 };
@group(0) @binding(0) var<storage, read>       iq:          array<f32>;
@group(0) @binding(1) var<storage, read>       idxCompKeys: array<f32>;
@group(0) @binding(2) var<storage, read_write> scores:      array<f32>;
@group(0) @binding(3) var<uniform>             p:           P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.x;
    if (g >= p.nGroups) { return; }
    let ckOff = g * p.idxHD;
    var sum: f32 = 0.0;
    for (var h: u32 = 0u; h < p.idxNH; h = h + 1u) {
        let qOff = h * p.idxHD;
        var dot: f32 = 0.0;
        for (var j: u32 = 0u; j < p.idxHD; j = j + 1u) {
            dot = dot + iq[qOff + j] * idxCompKeys[ckOff + j];
        }
        if (dot > 0.0) { sum = sum + dot; }
    }
    scores[g] = sum * p.invSqrtIdx;
}
`

// Qwen4QSAAttendSparseWGSL runs tiled online-softmax GQA attention over nSel positions
// (selPos[0..nSel-1] when useSel != 0, else 0..nSel-1) in f32 kCache/vCache with fused sigmoid(gate).
// Dispatch (nH, 1, 1) with workgroup_size(128). Supports hd <= 512.
const Qwen4QSAAttendSparseWGSL = `
struct P {
    nH: u32, nKV: u32, hd: u32, nSel: u32,
    useSel: u32, scale: f32, _a: u32, _b: u32,
};
@group(0) @binding(0) var<storage, read>       q:      array<f32>;
@group(0) @binding(1) var<storage, read>       kc:     array<f32>;
@group(0) @binding(2) var<storage, read>       vc:     array<f32>;
@group(0) @binding(3) var<storage, read>       selPos: array<u32>;
@group(0) @binding(4) var<storage, read>       gate:   array<f32>;
@group(0) @binding(5) var<storage, read_write> out:    array<f32>;
@group(0) @binding(6) var<uniform>             p:      P;
var<workgroup> qSh: array<f32, 512>;
var<workgroup> sc:  array<f32, 128>;
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let qh = wid.x;
    if (qh >= p.nH) { return; }
    let tid = lid.x;
    let kvh = qh / (p.nH / p.nKV);
    let kvDim = p.nKV * p.hd;
    let qOff = qh * p.hd;
    for (var d: u32 = tid; d < p.hd; d = d + 128u) { qSh[d] = q[qOff + d]; }
    workgroupBarrier();

    let d0 = tid;
    let d1 = tid + 128u;
    let d2 = tid + 256u;
    let d3 = tid + 384u;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    var m_prev: f32 = -3.402823466e38;
    var l_prev: f32 = 0.0;

    for (var tileBase: u32 = 0u; tileBase < p.nSel; tileBase = tileBase + 128u) {
        let tileEnd = min(tileBase + 128u, p.nSel);
        let tileLen = tileEnd - tileBase;
        var myScore: f32 = -3.402823466e38;
        if (tid < tileLen) {
            let s = tileBase + tid;
            var pos = s;
            if (p.useSel != 0u) { pos = selPos[s]; }
            let kOff = pos * kvDim + kvh * p.hd;
            var dot: f32 = 0.0;
            for (var d: u32 = 0u; d < p.hd; d = d + 1u) { dot = dot + qSh[d] * kc[kOff + d]; }
            myScore = dot * p.scale;
            sc[tid] = myScore;
        }
        red[tid] = myScore;
        workgroupBarrier();
        var st: u32 = 64u;
        loop {
            if (st == 0u) { break; }
            if (tid < st) { red[tid] = max(red[tid], red[tid + st]); }
            workgroupBarrier();
            st = st >> 1u;
        }
        var m_new: f32 = red[0];
        var alpha: f32 = 0.0;
        if (tileBase != 0u) {
            m_new = max(m_prev, red[0]);
            alpha = exp(m_prev - m_new);
        }
        workgroupBarrier();
        var myP: f32 = 0.0;
        if (tid < tileLen) {
            myP = exp(sc[tid] - m_new);
            sc[tid] = myP;
        }
        red[tid] = myP;
        workgroupBarrier();
        st = 64u;
        loop {
            if (st == 0u) { break; }
            if (tid < st) { red[tid] = red[tid] + red[tid + st]; }
            workgroupBarrier();
            st = st >> 1u;
        }
        l_prev = l_prev * alpha + red[0];
        m_prev = m_new;
        workgroupBarrier();
        acc0 = acc0 * alpha;
        acc1 = acc1 * alpha;
        acc2 = acc2 * alpha;
        acc3 = acc3 * alpha;
        for (var k: u32 = 0u; k < tileLen; k = k + 1u) {
            let s = tileBase + k;
            var pos = s;
            if (p.useSel != 0u) { pos = selPos[s]; }
            let vOff = pos * kvDim + kvh * p.hd;
            let w = sc[k];
            if (d0 < p.hd) { acc0 = acc0 + w * vc[vOff + d0]; }
            if (d1 < p.hd) { acc1 = acc1 + w * vc[vOff + d1]; }
            if (d2 < p.hd) { acc2 = acc2 + w * vc[vOff + d2]; }
            if (d3 < p.hd) { acc3 = acc3 + w * vc[vOff + d3]; }
        }
        workgroupBarrier();
    }
    let invL = 1.0 / l_prev;
    if (d0 < p.hd) { out[qOff + d0] = (acc0 * invL) / (1.0 + exp(-gate[qOff + d0])); }
    if (d1 < p.hd) { out[qOff + d1] = (acc1 * invL) / (1.0 + exp(-gate[qOff + d1])); }
    if (d2 < p.hd) { out[qOff + d2] = (acc2 * invL) / (1.0 + exp(-gate[qOff + d2])); }
    if (d3 < p.hd) { out[qOff + d3] = (acc3 * invL) / (1.0 + exp(-gate[qOff + d3])); }
}
`

const Qwen4PLEGateWGSL = `
struct P { hcCount: u32, h: u32, invSqrtH: f32, _a: u32 };
@group(0) @binding(0) var<storage, read>       pleKey:   array<f32>;
@group(0) @binding(1) var<storage, read>       pleQuery: array<f32>;
@group(0) @binding(2) var<storage, read>       pleVal:   array<f32>;
@group(0) @binding(3) var<storage, read_write> pleGated: array<f32>;
@group(0) @binding(4) var<uniform>             p:        P;
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let st = wid.x;
    if (st >= p.hcCount) { return; }
    let tid = lid.x;
    let off = st * p.h;
    var dot: f32 = 0.0;
    for (var j: u32 = tid; j < p.h; j = j + 128u) {
        dot = dot + pleKey[off + j] * pleQuery[off + j];
    }
    red[tid] = dot;
    workgroupBarrier();
    var o: u32 = 64u;
    loop {
        if (o == 0u) { break; }
        if (tid < o) { red[tid] = red[tid] + red[tid + o]; }
        workgroupBarrier();
        o = o >> 1u;
    }
    let g = red[0] * p.invSqrtH;
    var signedSqrt: f32 = 0.0;
    if (g != 0.0) {
        let absG = max(abs(g), 1e-6);
        signedSqrt = sqrt(absG);
        if (g < 0.0) { signedSqrt = -signedSqrt; }
    }
    let sg = 1.0 / (1.0 + exp(-signedSqrt));
    workgroupBarrier();
    for (var j: u32 = tid; j < p.h; j = j + 128u) {
        pleGated[off + j] = sg * pleVal[j];
    }
}
`

const Qwen4PLEDilatedConvAddWGSL = `
struct P {
    hcDim: u32, kSize: u32, dil: u32, histLen: u32,
    convPos: u32, _a: u32, _b: u32, _c: u32,
};
@group(0) @binding(0) var<storage, read_write> hyper:    array<f32>;
@group(0) @binding(1) var<storage, read>       pleGated: array<f32>;
@group(0) @binding(2) var<storage, read>       pleGNorm: array<f32>;
@group(0) @binding(3) var<storage, read>       convW:    array<f32>;
@group(0) @binding(4) var<storage, read_write> convBuf:  array<f32>;
@group(0) @binding(5) var<uniform>             p:        P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= p.hcDim) { return; }
    let wOff = c * p.kSize;
    let gnc = pleGNorm[c];
    var acc: f32 = convW[wOff + p.kSize - 1u] * gnc;
    for (var k: u32 = 0u; k < p.kSize - 1u; k = k + 1u) {
        let lag = (p.kSize - 1u - k) * p.dil;
        if (p.convPos >= lag) {
            let ringIdx = (p.convPos - lag) % p.histLen;
            acc = acc + convW[wOff + k] * convBuf[ringIdx * p.hcDim + c];
        }
    }
    let act = acc / (1.0 + exp(-acc));
    hyper[c] = hyper[c] + pleGated[c] + act;
    if (p.histLen > 0u) {
        let slot = p.convPos % p.histLen;
        convBuf[slot * p.hcDim + c] = gnc;
    }
}
`
