package wgsl

// AttnPrefillRows is the query rows one workgroup of AttnPrefillRowsShaderWGSL serves.
const AttnPrefillRows = 8

// AttnPrefillRowsShaderWGSL is AttnKeysBatchedShaderWGSL over AttnPrefillRows query rows a workgroup, with the same
// bindings: each key and value is loaded once for all of them. A row's masked keys score -1e30 and weigh nothing. Its
// tiles, and so its sums, are not the one-row kernel's, and its output is not bit-identical. It takes heads of at most
// 128 floats, a multiple of 4. Dispatch (nH, ceil(m / AttnPrefillRows)).
const AttnPrefillRowsShaderWGSL = `
struct P { nH: u32, nKV: u32, hd: u32, basePos: u32, group: u32, scale: f32, m: u32, _p: u32 };
@group(0) @binding(0) var<storage, read>       q4:  array<vec4<f32>>;  // [M, nH*hd/4]  (RoPE'd)
@group(0) @binding(1) var<storage, read>       k4:  array<vec4<f32>>;  // [nKeysCache*kvDim/4]
@group(0) @binding(2) var<storage, read>       v4:  array<vec4<f32>>;  // [nKeysCache*kvDim/4]
@group(0) @binding(3) var<storage, read_write> ctx: array<vec4<f32>>;  // [M, nH*hd/4]
@group(0) @binding(4) var<uniform>             p:   P;

const R: u32 = 8u;
const TILE: u32 = 128u;                       // keys a tile: one a lane
var<workgroup> sq:  array<vec4<f32>, 256>;    // [hd/4][R] the rows' queries
var<workgroup> sc:  array<f32, 1024>;         // [TILE][R] scores, then weights
var<workgroup> red: array<f32, 1024>;         // [128 lanes][R]

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let qh = wid.x;
    let row0 = wid.y * R;
    if (qh >= p.nH || row0 >= p.m) { return; }
    let t = lid.x;
    let hd4 = p.hd / 4u;
    let kvDim4 = p.nKV * hd4;
    let kvb4 = (qh / p.group) * hd4;
    let rowDim4 = p.nH * hd4;
    let qb4 = row0 * rowDim4 + qh * hd4;
    let nr = min(R, p.m - row0);
    let key0 = p.basePos + row0;              // the last key row0 attends; row0 + r attends r more
    let nKeys = key0 + nr;

    // The V sum gives each group of 4 floats several lanes, each with its own subset of the tile's keys.
    let nsub = 128u / hd4;
    let dg = t % hd4;
    let sub = t / hd4;

    var mVal: array<f32, R>;
    var l: array<f32, R>;
    var corr: array<f32, R>;
    var lane: array<f32, R>;
    var acc: array<vec4<f32>, R>;
    for (var r: u32 = 0u; r < R; r = r + 1u) {
        mVal[r] = -1e30;
        l[r] = 0.0;
        acc[r] = vec4<f32>(0.0);
        if (t < hd4) {
            var qq = vec4<f32>(0.0);
            if (r < nr) { qq = q4[qb4 + r * rowDim4 + t]; }
            sq[t * R + r] = qq;
        }
    }
    workgroupBarrier();

    for (var tileStart: u32 = 0u; tileStart < nKeys; tileStart = tileStart + TILE) {
        let tileEnd = min(tileStart + TILE, nKeys);
        let s = tileStart + t;
        for (var r: u32 = 0u; r < R; r = r + 1u) { lane[r] = -1e30; }
        if (s < tileEnd) {
            let kb = s * kvDim4 + kvb4;
            var d: array<f32, R>;
            for (var r: u32 = 0u; r < R; r = r + 1u) { d[r] = 0.0; }
            for (var i: u32 = 0u; i < hd4; i = i + 1u) {
                let kk = k4[kb + i];
                for (var r: u32 = 0u; r < R; r = r + 1u) { d[r] = d[r] + dot(sq[i * R + r], kk); }
            }
            for (var r: u32 = 0u; r < R; r = r + 1u) {
                lane[r] = select(-1e30, d[r] * p.scale, s <= key0 + r);
                sc[t * R + r] = lane[r];
            }
        }
        for (var r: u32 = 0u; r < R; r = r + 1u) { red[t * R + r] = lane[r]; }
        workgroupBarrier();
        for (var stride: u32 = 64u; stride > 0u; stride = stride / 2u) {
            if (t < stride) {
                for (var r: u32 = 0u; r < R; r = r + 1u) { red[t * R + r] = max(red[t * R + r], red[(t + stride) * R + r]); }
            }
            workgroupBarrier();
        }
        for (var r: u32 = 0u; r < R; r = r + 1u) {
            let mnew = max(mVal[r], red[r]);
            corr[r] = exp(mVal[r] - mnew);
            mVal[r] = mnew;
        }
        workgroupBarrier();
        for (var r: u32 = 0u; r < R; r = r + 1u) {
            let e = exp(lane[r] - mVal[r]);  // 0 for a masked key and for a lane past the tile
            sc[t * R + r] = e;
            red[t * R + r] = e;
        }
        workgroupBarrier();
        for (var stride: u32 = 64u; stride > 0u; stride = stride / 2u) {
            if (t < stride) {
                for (var r: u32 = 0u; r < R; r = r + 1u) { red[t * R + r] = red[t * R + r] + red[(t + stride) * R + r]; }
            }
            workgroupBarrier();
        }
        for (var r: u32 = 0u; r < R; r = r + 1u) {
            l[r] = l[r] * corr[r] + red[r];
            acc[r] = acc[r] * corr[r];
        }
        if (sub < nsub) {
            for (var k: u32 = tileStart + sub; k < tileEnd; k = k + nsub) {
                let vv = v4[k * kvDim4 + kvb4 + dg];
                for (var r: u32 = 0u; r < R; r = r + 1u) { acc[r] = acc[r] + sc[(k - tileStart) * R + r] * vv; }
            }
        }
        workgroupBarrier();
    }

    // Join each group's key subsets, a row at a time.
    for (var r: u32 = 0u; r < nr; r = r + 1u) {
        red[t * 4u] = acc[r].x;
        red[t * 4u + 1u] = acc[r].y;
        red[t * 4u + 2u] = acc[r].z;
        red[t * 4u + 3u] = acc[r].w;
        workgroupBarrier();
        if (t < hd4) {
            var o = acc[r];
            for (var j: u32 = 1u; j < nsub; j = j + 1u) {
                let b = (t + j * hd4) * 4u;
                o = o + vec4<f32>(red[b], red[b + 1u], red[b + 2u], red[b + 3u]);
            }
            ctx[qb4 + r * rowDim4 + t] = o / l[r];
        }
        workgroupBarrier();
    }
}
`
