package wgsl

// GemvW4Rows is the output rows one workgroup of GemvW4A8RowsShaderWGSL serves.
const GemvW4Rows = 4

// GemvW4A8RowsShaderWGSL is GemvW4A8ShaderWGSL over GemvW4Rows output rows a workgroup, with the same bindings: a lane
// unpacks its activation groups once for all the rows, and one set of barriers reduces them together. A row's groups are
// added in the same lanes and the same tree, so its output has the single-row kernel's bits. Dispatch
// GemvGrid(ceil(n / GemvW4Rows)).
const GemvW4A8RowsShaderWGSL = `
struct Dims { m: u32, kp: u32, n: u32, addResidual: u32 };

@group(0) @binding(0) var<storage, read>       aq:      array<vec4<u32>>;  // [kp/16] int8 act, 16/vec4
@group(0) @binding(1) var<storage, read>       bq:      array<vec4<u32>>;  // [N*kp/32] nibbles, 32/vec4
@group(0) @binding(2) var<storage, read>       aScale:  array<f32>;        // [1]
@group(0) @binding(3) var<storage, read>       bScales: array<u32>;        // [N*kp/32] f16 group scales, 2/u32
@group(0) @binding(4) var<storage, read_write> dst:     array<f32>;        // [N]
@group(0) @binding(5) var<uniform>             dims:    Dims;

const R: u32 = 4u;
var<workgroup> partial: array<f32, 256>;  // [64 lanes][R]

// nibbles is the low four nibbles of x as signed weights.
fn nibbles(x: u32) -> vec4<i32> {
    return vec4<i32>((vec4<u32>(x) >> vec4<u32>(0u, 4u, 8u, 12u)) & vec4<u32>(15u)) - vec4<i32>(8);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let n0 = (wid.x + wid.y * 32768u) * R;
    if (n0 >= dims.n) { return; }
    let t = lid.x;
    let ng = dims.kp / 32u;
    let nr = min(R, dims.n - n0);
    var acc: array<f32, R>;
    for (var r: u32 = 0u; r < R; r = r + 1u) { acc[r] = 0.0; }
    for (var v: u32 = t; v < ng; v = v + 64u) {
        let a0 = aq[v * 2u];
        let a1 = aq[v * 2u + 1u];
        let x0 = unpack4xI8(a0.x);
        let x1 = unpack4xI8(a0.y);
        let x2 = unpack4xI8(a0.z);
        let x3 = unpack4xI8(a0.w);
        let x4 = unpack4xI8(a1.x);
        let x5 = unpack4xI8(a1.y);
        let x6 = unpack4xI8(a1.z);
        let x7 = unpack4xI8(a1.w);
        for (var r: u32 = 0u; r < nr; r = r + 1u) {
            let s = (n0 + r) * ng + v;
            let w4 = bq[s];
            var idot = dot(nibbles(w4.x), x0) + dot(nibbles(w4.x >> 16u), x1);
            idot = idot + dot(nibbles(w4.y), x2) + dot(nibbles(w4.y >> 16u), x3);
            idot = idot + dot(nibbles(w4.z), x4) + dot(nibbles(w4.z >> 16u), x5);
            idot = idot + dot(nibbles(w4.w), x6) + dot(nibbles(w4.w >> 16u), x7);
            let pair = unpack2x16float(bScales[s >> 1u]);
            acc[r] = acc[r] + f32(idot) * select(pair.x, pair.y, (s & 1u) == 1u);
        }
    }
    for (var r: u32 = 0u; r < R; r = r + 1u) { partial[t * R + r] = acc[r]; }
    workgroupBarrier();
    for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
        if (t < stride) {
            for (var r: u32 = 0u; r < R; r = r + 1u) {
                partial[t * R + r] = partial[t * R + r] + partial[(t + stride) * R + r];
            }
        }
        workgroupBarrier();
    }
    if (t < nr) {
        let v = partial[t] * aScale[0];
        if (dims.addResidual == 1u) { dst[n0 + t] = dst[n0 + t] + v; } else { dst[n0 + t] = v; }
    }
}
`
