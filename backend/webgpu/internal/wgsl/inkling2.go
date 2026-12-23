package wgsl

import "strings"

// Inkling 2 (inkling2, inkling2_loop) WGSL compute shaders:
// unit-RMS normalization, attention-residual depth mixing, cross-pass message controllers,
// offset RMSNorm+quantize, per-head L2 clipping with optional log position scaling, static and
// dynamic causal depthwise short convolutions, KV stores and tiled online-softmax relative-bias
// attention with per-token sinks (f32, f16, and i8 KV variants), sigmoid output gating,
// SITU softcapped SwiGLU activation with int8 quantization, and f32 router GEMV.

// Ink2UnitRMSWGSL normalizes each row of src ([nRows, d]) by its RMS without a gain weight and writes
// dst[dstOff + row*d .. +d). Dispatch (nRows, 1, 1) with workgroup_size(128).
const Ink2UnitRMSWGSL = `
struct P { d: u32, dstOff: u32, eps: f32, _a: u32 };
@group(0) @binding(0) var<storage, read>       src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform>             p:   P;
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x;
    let tid = lid.x;
    let srcBase = row * p.d;
    var ss: f32 = 0.0;
    for (var i: u32 = tid; i < p.d; i = i + 128u) {
        let v = src[srcBase + i];
        ss = ss + v * v;
    }
    red[tid] = ss;
    workgroupBarrier();
    var st: u32 = 64u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) { red[tid] = red[tid] + red[tid + st]; }
        workgroupBarrier();
        st = st >> 1u;
    }
    let inv = 1.0 / sqrt(red[0] / f32(p.d) + p.eps);
    workgroupBarrier();
    let dstBase = p.dstOff + row * p.d;
    for (var i: u32 = tid; i < p.d; i = i + 128u) {
        dst[dstBase + i] = src[srcBase + i] * inv;
    }
}
`

// Ink2UnitRMSInPlaceWGSL normalizes each row of buf ([nRows, d]) in place without a gain weight.
// Dispatch (nRows, 1, 1) with workgroup_size(128).
const Ink2UnitRMSInPlaceWGSL = `
struct P { d: u32, eps: f32, _a: u32, _b: u32 };
@group(0) @binding(0) var<storage, read_write> buf: array<f32>;
@group(0) @binding(1) var<uniform>             p:   P;
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x;
    let tid = lid.x;
    let base = row * p.d;
    var ss: f32 = 0.0;
    for (var i: u32 = tid; i < p.d; i = i + 128u) {
        let v = buf[base + i];
        ss = ss + v * v;
    }
    red[tid] = ss;
    workgroupBarrier();
    var st: u32 = 64u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) { red[tid] = red[tid] + red[tid + st]; }
        workgroupBarrier();
        st = st >> 1u;
    }
    let inv = 1.0 / sqrt(red[0] / f32(p.d) + p.eps);
    workgroupBarrier();
    for (var i: u32 = tid; i < p.d; i = i + 128u) {
        buf[base + i] = buf[base + i] * inv;
    }
}
`

// Ink2Rep3WGSL replicates src[0..h) three times into dst[0..3*h).
const Ink2Rep3WGSL = `
struct P { h: u32, _a: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var<storage, read>       src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform>             p:   P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.h) { return; }
    let v = src[i];
    dst[i] = v;
    dst[p.h + i] = v;
    dst[2u * p.h + i] = v;
}
`

// Ink2Add2WGSL computes dst[i] = a[i] + b[i] for i < n.
const Ink2Add2WGSL = `
struct P { n: u32, _a: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var<storage, read_write> dst: array<f32>;
@group(0) @binding(1) var<storage, read>       a:   array<f32>;
@group(0) @binding(2) var<storage, read>       b:   array<f32>;
@group(0) @binding(3) var<uniform>             p:   P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) { return; }
    dst[i] = a[i] + b[i];
}
`

// Ink2SigmoidGateWGSL scales ctx[i] in place by sigmoid(gate[i]).
const Ink2SigmoidGateWGSL = `
struct P { n: u32, _a: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var<storage, read_write> ctx:  array<f32>;
@group(0) @binding(1) var<storage, read>       gate: array<f32>;
@group(0) @binding(2) var<uniform>             p:    P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) { return; }
    ctx[i] = ctx[i] / (1.0 + exp(-gate[i]));
}
`

// Ink2DepthMixWGSL computes softmax-weighted depth mixing over nStates unit-RMS-normalized states
// ([nStates, h]) for each query row q in queries ([nq, h]). Supports nStates <= 128.
// Dispatch (nq, 1, 1) with workgroup_size(128).
const Ink2DepthMixWGSL = `
struct P { h: u32, nStates: u32, scale: f32, rep3: u32 };
@group(0) @binding(0) var<storage, read>       queries: array<f32>;
@group(0) @binding(1) var<storage, read>       states:  array<f32>;
@group(0) @binding(2) var<storage, read_write> out:     array<f32>;
@group(0) @binding(3) var<uniform>             p:       P;
var<workgroup> red: array<f32, 128>;
var<workgroup> w:   array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let q = wid.x;
    let tid = lid.x;
    let qBase = q * p.h;
    for (var j: u32 = 0u; j < p.nStates; j = j + 1u) {
        let sBase = j * p.h;
        var d: f32 = 0.0;
        for (var i: u32 = tid; i < p.h; i = i + 128u) {
            d = d + queries[qBase + i] * states[sBase + i];
        }
        red[tid] = d;
        workgroupBarrier();
        var st: u32 = 64u;
        loop {
            if (st == 0u) { break; }
            if (tid < st) { red[tid] = red[tid] + red[tid + st]; }
            workgroupBarrier();
            st = st >> 1u;
        }
        if (tid == 0u) { w[j] = red[0] * p.scale; }
        workgroupBarrier();
    }
    if (tid == 0u) {
        var mx: f32 = w[0];
        for (var j: u32 = 1u; j < p.nStates; j = j + 1u) { mx = max(mx, w[j]); }
        var sum: f32 = 0.0;
        for (var j: u32 = 0u; j < p.nStates; j = j + 1u) {
            let e = exp(w[j] - mx);
            w[j] = e;
            sum = sum + e;
        }
        red[0] = 1.0 / sum;
    }
    workgroupBarrier();
    let invSum = red[0];
    for (var i: u32 = tid; i < p.h; i = i + 128u) {
        var acc: f32 = 0.0;
        for (var j: u32 = 0u; j < p.nStates; j = j + 1u) {
            acc = acc + w[j] * states[j * p.h + i];
        }
        let val = acc * invSum;
        out[qBase + i] = val;
        if (p.rep3 != 0u && q == 0u) {
            out[p.h + i] = val;
            out[2u * p.h + i] = val;
        }
    }
}
`

// Ink2ControlWGSL mixes cross-pass message m[mOff..+h) into x[xOff..+h) in place via low-rank tanh
// gain and forget gates. Supports rank <= 256. Dispatch (1, 1, 1) with workgroup_size(128).
const Ink2ControlWGSL = `
struct P { h: u32, rank: u32, xOff: u32, mOff: u32 };
@group(0) @binding(0) var<storage, read_write> x:      array<f32>;
@group(0) @binding(1) var<storage, read>       m:      array<f32>;
@group(0) @binding(2) var<storage, read>       down:   array<f32>;
@group(0) @binding(3) var<storage, read>       gain:   array<f32>;
@group(0) @binding(4) var<storage, read>       forget: array<f32>;
@group(0) @binding(5) var<uniform>             p:      P;
var<workgroup> redX: array<f32, 128>;
var<workgroup> redM: array<f32, 128>;
var<workgroup> g:    array<f32, 256>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var sx: f32 = 0.0;
    var sm: f32 = 0.0;
    for (var i: u32 = tid; i < p.h; i = i + 128u) {
        let xv = x[p.xOff + i];
        let mv = m[p.mOff + i];
        sx = sx + xv * xv;
        sm = sm + mv * mv;
    }
    redX[tid] = sx;
    redM[tid] = sm;
    workgroupBarrier();
    var st: u32 = 64u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) {
            redX[tid] = redX[tid] + redX[tid + st];
            redM[tid] = redM[tid] + redM[tid + st];
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    let invX = 1.0 / sqrt(redX[0] / f32(p.h) + 1e-6);
    let invM = 1.0 / sqrt(redM[0] / f32(p.h) + 1e-6);
    workgroupBarrier();
    for (var r: u32 = 0u; r < p.rank; r = r + 1u) {
        let dBase = r * (2u * p.h);
        var acc: f32 = 0.0;
        for (var i: u32 = tid; i < p.h; i = i + 128u) {
            acc = acc + down[dBase + i] * (x[p.xOff + i] * invX)
                      + down[dBase + p.h + i] * (m[p.mOff + i] * invM);
        }
        redX[tid] = acc;
        workgroupBarrier();
        st = 64u;
        loop {
            if (st == 0u) { break; }
            if (tid < st) { redX[tid] = redX[tid] + redX[tid + st]; }
            workgroupBarrier();
            st = st >> 1u;
        }
        if (tid == 0u) { g[r] = redX[0]; }
        workgroupBarrier();
    }
    for (var i: u32 = tid; i < p.h; i = i + 128u) {
        let gBase = i * p.rank;
        var gn: f32 = 0.0;
        var fg: f32 = 0.0;
        for (var r: u32 = 0u; r < p.rank; r = r + 1u) {
            let gv = g[r];
            gn = gn + gain[gBase + r] * gv;
            fg = fg + forget[gBase + r] * gv;
        }
        let f = tanh(clamp(fg, -15.0, 15.0));
        let a = tanh(clamp(gn, -15.0, 15.0));
        x[p.xOff + i] = (1.0 - f) * x[p.xOff + i] + a * m[p.mOff + i];
    }
}
`

// Ink2RmsQuantOffWGSL fuses RMSNorm (reading from src[srcOff..+h)) with int8 activation quantization
// into qout[0..np/4) and scales[0]. Dispatch (1, 1, 1) with workgroup_size(64).
const Ink2RmsQuantOffWGSL = `
struct P { h: u32, srcOff: u32, eps: f32, np: u32 };
@group(0) @binding(0) var<storage, read>       src:    array<f32>;
@group(0) @binding(1) var<storage, read>       weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> qout:   array<u32>;
@group(0) @binding(3) var<storage, read_write> scales: array<f32>;
@group(0) @binding(4) var<uniform>             p:      P;
var<workgroup> sh: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x;
    var ss: f32 = 0.0;
    for (var i: u32 = t; i < p.h; i = i + 64u) {
        let v = src[p.srcOff + i];
        ss = ss + v * v;
    }
    sh[t] = ss;
    workgroupBarrier();
    var stride: u32 = 32u;
    loop {
        if (stride == 0u) { break; }
        if (t < stride) { sh[t] = sh[t] + sh[t + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let inv = 1.0 / sqrt(sh[0] / f32(p.h) + p.eps);
    workgroupBarrier();
    var mx: f32 = 0.0;
    for (var i: u32 = t; i < p.h; i = i + 64u) {
        mx = max(mx, abs(src[p.srcOff + i] * inv * weight[i]));
    }
    sh[t] = mx;
    workgroupBarrier();
    stride = 32u;
    loop {
        if (stride == 0u) { break; }
        if (t < stride) { sh[t] = max(sh[t], sh[t + stride]); }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    var s: f32 = sh[0] / 127.0;
    if (s == 0.0) { s = 1.0; }
    if (t == 0u) { scales[0] = s; }
    let invs = 1.0 / s;
    let nw = p.np / 4u;
    for (var wi: u32 = t; wi < nw; wi = wi + 64u) {
        var word: u32 = 0u;
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            let k = wi * 4u + j;
            var q: i32 = 0;
            if (k < p.h) {
                q = i32(round(src[p.srcOff + k] * inv * weight[k] * invs));
                if (q > 127) { q = 127; } else if (q < -127) { q = -127; }
            }
            word = word | ((u32(q) & 0xffu) << (8u * j));
        }
        qout[wi] = word;
    }
}
`

// Ink2ClipScaleWGSL optionally scales each row of x ([nRows, d]) by scale, clips its L2 norm to thr,
// and optionally multiplies by the full-layer position log scale 1 + logAlpha * ln(max(1, (pos+1)/logFloor)).
// Dispatch (nRows, 1, 1) with workgroup_size(64).
const Ink2ClipScaleWGSL = `
struct P {
    d: u32, hasScale: u32, applyTau: u32, pos: u32,
    thr: f32, logFloor: f32, logAlpha: f32, _a: u32,
};
@group(0) @binding(0) var<storage, read_write> x:     array<f32>;
@group(0) @binding(1) var<storage, read>       scale: array<f32>;
@group(0) @binding(2) var<uniform>             p:     P;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x;
    let tid = lid.x;
    let base = row * p.d;
    var ss: f32 = 0.0;
    for (var i: u32 = tid; i < p.d; i = i + 64u) {
        var v = x[base + i];
        if (p.hasScale != 0u) { v = v * scale[base + i]; }
        x[base + i] = v;
        ss = ss + v * v;
    }
    red[tid] = ss;
    workgroupBarrier();
    var st: u32 = 32u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) { red[tid] = red[tid] + red[tid + st]; }
        workgroupBarrier();
        st = st >> 1u;
    }
    let f = p.thr / (sqrt(red[0]) + 1e-6);
    var mul: f32 = select(1.0, f, f < 1.0);
    if (p.applyTau != 0u) {
        let r = f32(p.pos + 1u) / p.logFloor;
        if (r >= 1.0) { mul = mul * (1.0 + p.logAlpha * log(r)); }
    }
    workgroupBarrier();
    if (mul != 1.0) {
        for (var i: u32 = tid; i < p.d; i = i + 64u) {
            x[base + i] = x[base + i] * mul;
        }
    }
}
`

// Ink2ConvStepWGSL applies one causal depthwise short-convolution step (static taps + optional per-head
// dynamic taps + residual, scaled by invDiv) in place on x[0..ch) and shifts the rolling window at
// win[winOff..winOff + (k-1)*ch). Dispatch ((ch+63)/64, 1, 1) with workgroup_size(64).
const Ink2ConvStepWGSL = `
struct P {
    ch: u32, k: u32, hw: u32, hasDyn: u32,
    winOff: u32, invDiv: f32, _a: u32, _b: u32,
};
@group(0) @binding(0) var<storage, read_write> x:    array<f32>;
@group(0) @binding(1) var<storage, read>       taps: array<f32>;
@group(0) @binding(2) var<storage, read>       dyn:  array<f32>;
@group(0) @binding(3) var<storage, read_write> win:  array<f32>;
@group(0) @binding(4) var<uniform>             p:    P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= p.ch) { return; }
    let in_c = x[c];
    var s: f32 = taps[c * p.k + (p.k - 1u)] * in_c;
    var hBase: u32 = 0u;
    if (p.hasDyn != 0u) {
        hBase = (c / p.hw) * p.k;
        s = s + dyn[hBase] * in_c;
    }
    for (var lag: u32 = 1u; lag < p.k; lag = lag + 1u) {
        let pv = win[p.winOff + (p.k - 1u - lag) * p.ch + c];
        s = s + taps[c * p.k + (p.k - 1u - lag)] * pv;
        if (p.hasDyn != 0u) { s = s + dyn[hBase + lag] * pv; }
    }
    if (p.k > 1u) {
        for (var r: u32 = 0u; r + 1u < p.k - 1u; r = r + 1u) {
            win[p.winOff + r * p.ch + c] = win[p.winOff + (r + 1u) * p.ch + c];
        }
        win[p.winOff + (p.k - 2u) * p.ch + c] = in_c;
    }
    x[c] = (s + in_c) * p.invDiv;
}
`

// Ink2KVStoreF32WGSL writes k[0..kvDim) and v[0..kvDim) into row pos of f32 kCache/vCache.
const Ink2KVStoreF32WGSL = `
struct P { kvDim: u32, pos: u32, _a: u32, _b: u32 };
@group(0) @binding(0) var<storage, read>       k:  array<f32>;
@group(0) @binding(1) var<storage, read>       v:  array<f32>;
@group(0) @binding(2) var<storage, read_write> kc: array<f32>;
@group(0) @binding(3) var<storage, read_write> vc: array<f32>;
@group(0) @binding(4) var<uniform>             p:  P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.kvDim) { return; }
    let off = p.pos * p.kvDim + i;
    kc[off] = k[i];
    vc[off] = v[i];
}
`

// Ink2KVStoreF16WGSL writes k and v into row pos of packed-f16 kCache/vCache (2 f16 per u32), rounded to nearest (PackHalfWGSL).
const Ink2KVStoreF16WGSL = PackHalfWGSL + `
struct P { kvDim: u32, pos: u32, _a: u32, _b: u32 };
@group(0) @binding(0) var<storage, read>       k:  array<f32>;
@group(0) @binding(1) var<storage, read>       v:  array<f32>;
@group(0) @binding(2) var<storage, read_write> kc: array<u32>;
@group(0) @binding(3) var<storage, read_write> vc: array<u32>;
@group(0) @binding(4) var<uniform>             p:  P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (2u * idx >= p.kvDim) { return; }
    let e0 = 2u * idx;
    let wOff = (p.pos * p.kvDim) / 2u + idx;
    kc[wOff] = packHalf(vec2<f32>(k[e0], k[e0 + 1u]));
    vc[wOff] = packHalf(vec2<f32>(v[e0], v[e0 + 1u]));
}
`

// Ink2KVStoreI8WGSL quantizes k and v per KV head to int8 (4 bytes per u32) and stores both data
// and scales (K scales at [0..kvScaleStride), V scales at [kvScaleStride..2*kvScaleStride)).
// Dispatch ((nKV+63)/64, 1, 1) with workgroup_size(64). Requires hd % 4 == 0.
const Ink2KVStoreI8WGSL = `
struct P { nKV: u32, hd: u32, pos: u32, kvScaleStride: u32 };
@group(0) @binding(0) var<storage, read>       k:       array<f32>;
@group(0) @binding(1) var<storage, read>       v:       array<f32>;
@group(0) @binding(2) var<storage, read_write> kc:      array<u32>;
@group(0) @binding(3) var<storage, read_write> vc:      array<u32>;
@group(0) @binding(4) var<storage, read_write> kvScale: array<f32>;
@group(0) @binding(5) var<uniform>             p:       P;
fn qb(x: f32, inv: f32) -> u32 { return u32(i32(clamp(round(x * inv), -127.0, 127.0))) & 0xffu; }
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = gid.x;
    if (h >= p.nKV) { return; }
    let off = h * p.hd;
    var kmax: f32 = 0.0;
    var vmax: f32 = 0.0;
    for (var d: u32 = 0u; d < p.hd; d = d + 1u) {
        kmax = max(kmax, abs(k[off + d]));
        vmax = max(vmax, abs(v[off + d]));
    }
    var ksc: f32 = kmax / 127.0;
    if (ksc == 0.0) { ksc = 1.0; }
    var vsc: f32 = vmax / 127.0;
    if (vsc == 0.0) { vsc = 1.0; }
    let sIdx = p.pos * p.nKV + h;
    kvScale[sIdx] = ksc;
    kvScale[p.kvScaleStride + sIdx] = vsc;
    let kinv = 1.0 / ksc;
    let vinv = 1.0 / vsc;
    let wBase = (p.pos * p.nKV * p.hd + off) / 4u;
    for (var d: u32 = 0u; d < p.hd; d = d + 4u) {
        let wi = wBase + d / 4u;
        kc[wi] = qb(k[off+d], kinv) | (qb(k[off+d+1u], kinv) << 8u)
               | (qb(k[off+d+2u], kinv) << 16u) | (qb(k[off+d+3u], kinv) << 24u);
        vc[wi] = qb(v[off+d], vinv) | (qb(v[off+d+1u], vinv) << 8u)
               | (qb(v[off+d+2u], vinv) << 16u) | (qb(v[off+d+3u], vinv) << 24u);
    }
}
`

const ink2AttendTemplateWGSL = `
struct P {
    nH: u32, nKV: u32, hd: u32, dRel: u32,
    extent: u32, window: u32, nKeys: u32, scale: f32,
    kvScaleStride: u32, _a: u32, _b: u32, _c: u32,
};
@group(0) @binding(0) var<storage, read>       q:       array<f32>;
@group(0) @binding(1) var<storage, read>       kc:      array<KV_TYPE>;
@group(0) @binding(2) var<storage, read>       vc:      array<KV_TYPE>;
KV_SCALE_BINDING
@group(0) @binding(B_REL)     var<storage, read>       rel:     array<f32>;
@group(0) @binding(B_RELBIAS) var<storage, read>       relBias: array<f32>;
@group(0) @binding(B_SINKS)   var<storage, read>       sinks:   array<f32>;
@group(0) @binding(B_OUT)     var<storage, read_write> out:     array<f32>;
@group(0) @binding(B_UNI)     var<uniform>             p:       P;
var<workgroup> qSh: array<f32, 512>;
var<workgroup> sc:  array<f32, 128>;
var<workgroup> red: array<f32, 128>;
KV_HELPERS
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let qh = wid.x;
    if (qh >= p.nH) { return; }
    let tid = lid.x;
    let kvh = qh / (p.nH / p.nKV);
    let kvDim = p.nKV * p.hd;
    let qOff = qh * p.hd;
    let rOff = qh * p.dRel;
    for (var d: u32 = tid; d < p.hd; d = d + 128u) { qSh[d] = q[qOff + d]; }
    workgroupBarrier();

    let pos = p.nKeys - 1u;
    let winStart = select(0u, p.nKeys - p.window, p.window > 0u && p.nKeys > p.window);
    let d0 = tid;
    let d1 = tid + 128u;
    let d2 = tid + 256u;
    let d3 = tid + 384u;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    var m_prev: f32 = sinks[qh];
    var l_prev: f32 = 1.0;

    for (var tileBase: u32 = winStart; tileBase < p.nKeys; tileBase = tileBase + 128u) {
        let tileEnd = min(tileBase + 128u, p.nKeys);
        let tileLen = tileEnd - tileBase;
        var myScore: f32 = -3.402823466e38;
        if (tid < tileLen) {
            let s = tileBase + tid;
            let kOff = s * kvDim + kvh * p.hd;
            var dot: f32 = 0.0;
            for (var d: u32 = 0u; d < p.hd; d = d + 1u) {
                dot = dot + qSh[d] * kv_load_k(kOff + d);
            }
            myScore = (dot * kv_k_scale(s, kvh)) * p.scale;
            let dist = pos - s;
            if (dist < p.extent) {
                let rbOff = dist * p.dRel;
                var b: f32 = 0.0;
                for (var r: u32 = 0u; r < p.dRel; r = r + 1u) {
                    b = b + rel[rOff + r] * relBias[rbOff + r];
                }
                myScore = myScore + b;
            }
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
        let m_new = max(m_prev, red[0]);
        let alpha = exp(m_prev - m_new);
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
            let vOff = s * kvDim + kvh * p.hd;
            let w = sc[k] * kv_v_scale(s, kvh);
            if (d0 < p.hd) { acc0 = acc0 + w * kv_load_v(vOff + d0); }
            if (d1 < p.hd) { acc1 = acc1 + w * kv_load_v(vOff + d1); }
            if (d2 < p.hd) { acc2 = acc2 + w * kv_load_v(vOff + d2); }
            if (d3 < p.hd) { acc3 = acc3 + w * kv_load_v(vOff + d3); }
        }
        workgroupBarrier();
    }
    let invL = 1.0 / l_prev;
    if (d0 < p.hd) { out[qOff + d0] = acc0 * invL; }
    if (d1 < p.hd) { out[qOff + d1] = acc1 * invL; }
    if (d2 < p.hd) { out[qOff + d2] = acc2 * invL; }
    if (d3 < p.hd) { out[qOff + d3] = acc3 * invL; }
}
`

func buildInk2AttendWGSL(kvType, scaleBinding, bRel, bRelBias, bSinks, bOut, bUni, helpers string) string {
	r := strings.NewReplacer(
		"KV_TYPE", kvType,
		"KV_SCALE_BINDING", scaleBinding,
		"B_RELBIAS", bRelBias,
		"B_REL", bRel,
		"B_SINKS", bSinks,
		"B_OUT", bOut,
		"B_UNI", bUni,
		"KV_HELPERS", helpers,
	)
	return r.Replace(ink2AttendTemplateWGSL)
}

// Ink2AttendF32WGSL, Ink2AttendF16WGSL, and Ink2AttendI8WGSL implement tiled online-softmax NoPE
// attention with hidden-conditioned relative position bias and per-token softmax sinks over f32,
// f16-packed, and int8-packed KV caches. Each stays within WebGPU's 8-storage-buffer limit.
var (
	Ink2AttendF32WGSL = buildInk2AttendWGSL(
		"f32", "", "3", "4", "5", "6", "7",
		`fn kv_load_k(idx: u32) -> f32 { return kc[idx]; }
fn kv_load_v(idx: u32) -> f32 { return vc[idx]; }
fn kv_k_scale(s: u32, kvh: u32) -> f32 { return 1.0; }
fn kv_v_scale(s: u32, kvh: u32) -> f32 { return 1.0; }`,
	)
	Ink2AttendF16WGSL = buildInk2AttendWGSL(
		"u32", "", "3", "4", "5", "6", "7",
		`fn kv_load_k(idx: u32) -> f32 {
    let pair = unpack2x16float(kc[idx >> 1u]);
    return select(pair.x, pair.y, (idx & 1u) == 1u);
}
fn kv_load_v(idx: u32) -> f32 {
    let pair = unpack2x16float(vc[idx >> 1u]);
    return select(pair.x, pair.y, (idx & 1u) == 1u);
}
fn kv_k_scale(s: u32, kvh: u32) -> f32 { return 1.0; }
fn kv_v_scale(s: u32, kvh: u32) -> f32 { return 1.0; }`,
	)
	Ink2AttendI8WGSL = buildInk2AttendWGSL(
		"u32",
		"@group(0) @binding(3) var<storage, read>       kvScale: array<f32>;",
		"4", "5", "6", "7", "8",
		`fn kv_unpack_i8(w: u32, e: u32) -> f32 {
    let b = (e & 3u) * 8u;
    return f32(i32(w << (24u - b)) >> 24u);
}
fn kv_load_k(idx: u32) -> f32 { return kv_unpack_i8(kc[idx >> 2u], idx); }
fn kv_load_v(idx: u32) -> f32 { return kv_unpack_i8(vc[idx >> 2u], idx); }
fn kv_k_scale(s: u32, kvh: u32) -> f32 { return kvScale[s * p.nKV + kvh]; }
fn kv_v_scale(s: u32, kvh: u32) -> f32 { return kvScale[p.kvScaleStride + s * p.nKV + kvh]; }`,
	)
)

// Ink2SituQuantWGSL computes the SITU expert activation
// betaG*tanh(g/betaG)*sigmoid(g) * betaU*tanh(u/betaU) and packs the result to int8 in qout[0..np/4)
// with per-vector absmax scale in scales[0]. Elements in [n, np) are zero-padded.
// Dispatch (1, 1, 1) with workgroup_size(64).
const Ink2SituQuantWGSL = `
struct P { n: u32, np: u32, betaG: f32, betaU: f32 };
@group(0) @binding(0) var<storage, read>       gate:   array<f32>;
@group(0) @binding(1) var<storage, read>       up:     array<f32>;
@group(0) @binding(2) var<storage, read_write> qout:   array<u32>;
@group(0) @binding(3) var<storage, read_write> scales: array<f32>;
@group(0) @binding(4) var<uniform>             p:      P;
var<workgroup> sh: array<f32, 64>;
fn situ_act(g: f32, u: f32, betaG: f32, betaU: f32) -> f32 {
    let a = betaG * tanh(clamp(g / betaG, -15.0, 15.0)) / (1.0 + exp(-g));
    return a * betaU * tanh(clamp(u / betaU, -15.0, 15.0));
}
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x;
    var mx: f32 = 0.0;
    for (var i: u32 = t; i < p.n; i = i + 64u) {
        mx = max(mx, abs(situ_act(gate[i], up[i], p.betaG, p.betaU)));
    }
    sh[t] = mx;
    workgroupBarrier();
    var stride: u32 = 32u;
    loop {
        if (stride == 0u) { break; }
        if (t < stride) { sh[t] = max(sh[t], sh[t + stride]); }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    var s: f32 = sh[0] / 127.0;
    if (s == 0.0) { s = 1.0; }
    if (t == 0u) { scales[0] = s; }
    let invs = 1.0 / s;
    let nw = p.np / 4u;
    for (var wi: u32 = t; wi < nw; wi = wi + 64u) {
        var word: u32 = 0u;
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            let k = wi * 4u + j;
            var q: i32 = 0;
            if (k < p.n) {
                q = i32(round(situ_act(gate[k], up[k], p.betaG, p.betaU) * invs));
                if (q > 127) { q = 127; } else if (q < -127) { q = -127; }
            }
            word = word | ((u32(q) & 0xffu) << (8u * j));
        }
        qout[wi] = word;
    }
}
`

// Ink2RouterF32WGSL computes out[e] = dot(w[e*h..(e+1)*h), x[0..h)) in f32 for exact MoE routing.
// Dispatch (nE, 1, 1) with workgroup_size(64).
const Ink2RouterF32WGSL = `
struct P { nE: u32, h: u32, _a: u32, _b: u32 };
@group(0) @binding(0) var<storage, read>       w:   array<f32>;
@group(0) @binding(1) var<storage, read>       x:   array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform>             p:   P;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let e = wid.x;
    if (e >= p.nE) { return; }
    let tid = lid.x;
    let base = e * p.h;
    var acc: f32 = 0.0;
    for (var i: u32 = tid; i < p.h; i = i + 64u) {
        acc = acc + w[base + i] * x[i];
    }
    red[tid] = acc;
    workgroupBarrier();
    var st: u32 = 32u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) { red[tid] = red[tid] + red[tid + st]; }
        workgroupBarrier();
        st = st >> 1u;
    }
    if (tid == 0u) { out[e] = red[0]; }
}
`
