package wgsl

import "fmt"

// Split-KV decode attention for an f32 cache and a head of at most 128 dims: one query head's keys are cut into
// AttnSplits contiguous chunks, each its own workgroup, so a long context's keys are read by many workgroups at once
// instead of one per head. AttnSplitShaderWGSL writes each chunk's unnormalized result, and AttnSplitMergeShaderWGSL folds a
// head's chunks into its context vector.
//
// The result equals AttnKeysShaderWGSL's up to rounding, not bit for bit: the weighted V-sum is added up in another order.
const (
	AttnSplits = 32
	// attnSplitMinChunk is the fewest keys a chunk holds: one a lane. A chunk is a multiple of it.
	attnSplitMinChunk = 128
)

// AttnSplitPartialWidth is the floats of one chunk's record: the V-sum, then the running softmax maximum and denominator.
func AttnSplitPartialWidth(hd int) int { return hd + 2 }

// attnSplitChunkWGSL is the chunk both shaders derive from the uniform; they must agree on it.
var attnSplitChunkWGSL = fmt.Sprintf(`
const SPLITS: u32 = %du;
const MIN_CHUNK: u32 = %du;
struct P { nH: u32, nKV: u32, hd: u32, nKeys: u32, start: u32, group: u32, scale: f32, _p: u32 };

// chunkKeys is how many keys each split takes: an even share, rounded up to whole chunks of MIN_CHUNK.
fn chunkKeys(span: u32) -> u32 {
    let share = max((span + SPLITS - 1u) / SPLITS, MIN_CHUNK);
    return ((share + MIN_CHUNK - 1u) / MIN_CHUNK) * MIN_CHUNK;
}
`, AttnSplits, attnSplitMinChunk)

// AttnSplitShaderWGSL is the first pass, dispatched [nH, AttnSplits]. Within a chunk it is AttnKeysShaderWGSL's three passes a
// tile, with the V-sum taken over vec4s: hd/4 lanes own the dims, and the lanes left over take interleaved keys.
var AttnSplitShaderWGSL = attnSplitChunkWGSL + `
struct HS { v: u32, _a: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var<storage, read>       q4:    array<vec4<f32>>;  // [nH*hd/4]  (RoPE'd)
@group(0) @binding(1) var<storage, read>       k4:    array<vec4<f32>>;  // [nKeys*kvDim/4]
@group(0) @binding(2) var<storage, read>       v4:    array<vec4<f32>>;  // [nKeys*kvDim/4]
@group(0) @binding(3) var<storage, read_write> part:  array<f32>;        // [nH][SPLITS][hd+2]
@group(0) @binding(4) var<storage, read>       sinks: array<f32>;        // [nH]; real but unused when hs.v==0
@group(0) @binding(5) var<uniform>             p:     P;
@group(0) @binding(6) var<uniform>             hs:    HS;

const TILE: u32 = 2048u;
var<workgroup> sc:  array<f32, 2048>;        // one tile of scores
var<workgroup> red: array<f32, 128>;         // the two per-tile reductions
var<workgroup> r4:  array<vec4<f32>, 128>;   // the lanes' V-sums, for the last fold

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let qh = wid.x;
    let split = wid.y;
    let chunk = chunkKeys(p.nKeys - p.start);
    let first = p.start + split * chunk;
    if (qh >= p.nH || first >= p.nKeys) { return; }   // uniform per workgroup, so the barriers below stay uniform
    let last = min(first + chunk, p.nKeys);
    let t = lid.x;
    let hd4 = p.hd / 4u;
    let kvDim4 = p.nKV * hd4;
    let qb4 = qh * hd4;
    let kvb4 = (qh / p.group) * hd4;

    // An attention sink is an imaginary zero-value key at the sink's score, so only the first chunk is seeded with it.
    let sink = hs.v == 1u && split == 0u;
    var m: f32 = select(-1e30, sinks[qh], sink);   // running softmax max
    var l: f32 = select(0.0, 1.0, sink);           // running denominator
    var acc = vec4<f32>(0.0);                      // this lane's running weighted V-sum

    let nsub = 128u / hd4;   // interleaved key subsets
    let sub = t / hd4;
    let vb = kvb4 + t % hd4;

    var tileStart: u32 = first;
    loop {
        if (tileStart >= last) { break; }
        let tileEnd = min(tileStart + TILE, last);

        // pass 1: scores, lanes split over keys
        var lm: f32 = -1e30;
        for (var s: u32 = tileStart + t; s < tileEnd; s = s + 128u) {
            let kb = s * kvDim4 + kvb4;
            var d: f32 = 0.0;
            var i: u32 = 0u;
            for (; i + 7u < hd4; i = i + 8u) {
                d = d + dot(q4[qb4 + i],      k4[kb + i])      + dot(q4[qb4 + i + 1u], k4[kb + i + 1u])
                      + dot(q4[qb4 + i + 2u], k4[kb + i + 2u]) + dot(q4[qb4 + i + 3u], k4[kb + i + 3u])
                      + dot(q4[qb4 + i + 4u], k4[kb + i + 4u]) + dot(q4[qb4 + i + 5u], k4[kb + i + 5u])
                      + dot(q4[qb4 + i + 6u], k4[kb + i + 6u]) + dot(q4[qb4 + i + 7u], k4[kb + i + 7u]);
            }
            for (; i < hd4; i = i + 1u) { d = d + dot(q4[qb4 + i], k4[kb + i]); }
            let x = d * p.scale;
            sc[s - tileStart] = x;
            lm = max(lm, x);
        }
        red[t] = lm;
        workgroupBarrier();
        for (var stride: u32 = 64u; stride > 0u; stride = stride / 2u) {
            if (t < stride) { red[t] = max(red[t], red[t + stride]); }
            workgroupBarrier();
        }
        let mnew = max(m, red[0]);
        let corr = exp(m - mnew);
        workgroupBarrier();   // every lane has read red[0] before pass 2 overwrites red[t]

        // pass 2: exponentiate in place, and the partial denominator
        var ls: f32 = 0.0;
        for (var s: u32 = tileStart + t; s < tileEnd; s = s + 128u) {
            let e = exp(sc[s - tileStart] - mnew);
            sc[s - tileStart] = e;
            ls = ls + e;
        }
        red[t] = ls;
        workgroupBarrier();
        for (var stride: u32 = 64u; stride > 0u; stride = stride / 2u) {
            if (t < stride) { red[t] = red[t] + red[t + stride]; }
            workgroupBarrier();
        }
        l = l * corr + red[0];

        // pass 3: the V-sum over this lane's four dims and its share of the keys
        var a = vec4<f32>(0.0);
        if (sub < nsub) {
            var s: u32 = tileStart + sub;
            for (; s + 3u * nsub < tileEnd; s = s + 4u * nsub) {
                let j = s - tileStart;
                a = a + sc[j]             * v4[s * kvDim4 + vb];
                a = a + sc[j + nsub]      * v4[(s + nsub) * kvDim4 + vb];
                a = a + sc[j + 2u * nsub] * v4[(s + 2u * nsub) * kvDim4 + vb];
                a = a + sc[j + 3u * nsub] * v4[(s + 3u * nsub) * kvDim4 + vb];
            }
            for (; s < tileEnd; s = s + nsub) { a = a + sc[s - tileStart] * v4[s * kvDim4 + vb]; }
        }
        acc = acc * corr + a;
        m = mnew;
        workgroupBarrier();   // sc and red are reused by the next tile
        tileStart = tileEnd;
    }

    r4[t] = acc;
    workgroupBarrier();
    let base = (qh * SPLITS + split) * (p.hd + 2u);
    if (t < hd4) {
        var o = r4[t];
        for (var j: u32 = 1u; j < nsub; j = j + 1u) { o = o + r4[t + j * hd4]; }
        part[base + t * 4u]      = o.x;
        part[base + t * 4u + 1u] = o.y;
        part[base + t * 4u + 2u] = o.z;
        part[base + t * 4u + 3u] = o.w;
    }
    if (t == 0u) {
        part[base + p.hd]      = m;
        part[base + p.hd + 1u] = l;
    }
}
`

// AttnSplitMergeShaderWGSL is the second pass, one thread an output, dispatched ceil(nH*hd/64): it rescales a head's chunks
// to their common softmax maximum and divides by the whole denominator.
var AttnSplitMergeShaderWGSL = attnSplitChunkWGSL + `
@group(0) @binding(0) var<storage, read>       part: array<f32>;  // [nH][SPLITS][hd+2]
@group(0) @binding(1) var<storage, read_write> ctx:  array<f32>;  // [nH*hd]
@group(0) @binding(2) var<uniform>             p:    P;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let hd = p.hd;
    if (gid.x >= p.nH * hd) { return; }
    let qh = gid.x / hd;
    let d = gid.x % hd;
    let span = p.nKeys - p.start;
    let chunk = chunkKeys(span);
    let n = min(SPLITS, (span + chunk - 1u) / chunk);   // the chunks the first pass wrote this token
    let w = hd + 2u;
    var m: f32 = -1e30;
    for (var i: u32 = 0u; i < n; i = i + 1u) { m = max(m, part[(qh * SPLITS + i) * w + hd]); }
    var l: f32 = 0.0;
    var a: f32 = 0.0;
    for (var i: u32 = 0u; i < n; i = i + 1u) {
        let b = (qh * SPLITS + i) * w;
        let c = exp(part[b + hd] - m);
        l = l + part[b + hd + 1u] * c;
        a = a + part[b + d] * c;
    }
    ctx[gid.x] = a / l;
}
`
