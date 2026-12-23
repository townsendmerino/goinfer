package wgsl

import (
	"fmt"
	"strings"
)

// The block kernel's shape: AttnRowBlockRows query rows a workgroup, scored against AttnRowBlockKeys keys at a time.
const (
	AttnRowBlockRows    = 16
	AttnRowBlockKeys    = 128
	attnRowBlockThreads = 64
	attnRowBlockQ       = 8 // query rows a thread scores at once
	attnRowBlockK       = 4 // against this many keys
)

// AttnRowBlockTakes reports whether the block kernel serves a head width: a workgroup's threads share out a head's floats
// evenly only at multiples of 16, and a head wider than 128 has its own kernels.
func AttnRowBlockTakes(hd int) bool { return hd > 0 && hd%16 == 0 && hd <= 128 }

// AttnRowBlockShaderWGSL is batched prefill attention over an f32 KV cache for heads of hd floats: AttnKeysBatchedShaderWGSL's
// bindings and result, with AttnRowBlockRows rows a workgroup, so a key or value read from storage serves all of them. The
// grid is (nH, ceil(m / AttnRowBlockRows)).
//
// Each row keeps the running softmax of the per-row kernel, a tile of keys at a time, and a key past a row's own position
// scores -1e30, which adds an exact zero. Tiles start at key 0 whatever row a pass starts at, so a row's bits depend neither
// on the rows beside it nor on how a prompt is cut. They are not the per-row kernel's bits: the tile and the order of the
// sums differ.
//
// A thread scores attnRowBlockQ rows against attnRowBlockK keys, then takes one row's softmax over its share of the tile's keys,
// then sums values for its own block of rows and floats. The inner bodies are written out because a register block has to be
// named variables: an indexed private array costs more than the arithmetic.
func AttnRowBlockShaderWGSL(hd int) string {
	const (
		scoreRows = AttnRowBlockRows / attnRowBlockQ // score blocks across the rows
		scoreKeys = AttnRowBlockKeys / attnRowBlockK // and down the keys
		shares    = attnRowBlockThreads / AttnRowBlockRows
		perShare  = AttnRowBlockKeys / shares // keys of a row's softmax a thread
	)
	hd4 := hd / 4
	// A thread sums hd4/4 vec4s of values: as many rows of them as divide a workgroup's rows, then vec4s of one row.
	vRows, vVecs := 1, hd4/4
	for vVecs%2 == 0 && vRows < AttnRowBlockRows {
		vRows, vVecs = vRows*2, vVecs/2
	}
	valueRows := AttnRowBlockRows / vRows

	var b strings.Builder
	w := func(format string, a ...any) { fmt.Fprintf(&b, format+"\n", a...) }
	w(`struct P { nH: u32, nKV: u32, hd: u32, basePos: u32, group: u32, scale: f32, m: u32, _p: u32 };
@group(0) @binding(0) var<storage, read>       q4:  array<vec4<f32>>;  // [M, nH*hd/4]  (RoPE'd)
@group(0) @binding(1) var<storage, read>       k4:  array<vec4<f32>>;  // [nKeysCache*kvDim/4]
@group(0) @binding(2) var<storage, read>       v4:  array<vec4<f32>>;  // [nKeysCache*kvDim/4]
@group(0) @binding(3) var<storage, read_write> ctx: array<vec4<f32>>;  // [M, nH*hd/4]
@group(0) @binding(4) var<uniform>             p:   P;`)
	w("const ROWS: u32 = %du;\nconst KEYS: u32 = %du;\nconst HD4: u32 = %du;", AttnRowBlockRows, AttnRowBlockKeys, hd4)
	w("var<workgroup> sc:  array<f32, %d>;   // [key][row]: scores, then their exponentials", AttnRowBlockKeys*AttnRowBlockRows)
	w("var<workgroup> red: array<f32, %d>;     // [share][row]", attnRowBlockThreads)
	w("var<workgroup> rs:  array<f32, %d>;     // a row's rescaling for this tile; at the end, its softmax's denominator", AttnRowBlockRows)
	w("@compute @workgroup_size(%d)", attnRowBlockThreads)
	w(`fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let qh = wid.x;
    let row0 = wid.y * ROWS;
    if (qh >= p.nH || row0 >= p.m) { return; }
    let t = lid.x;
    let kvDim4 = p.nKV * HD4;
    let kvb4 = (qh / p.group) * HD4;
    let rowDim4 = p.nH * HD4;
    let qb4 = row0 * rowDim4 + qh * HD4;
    let nr = min(ROWS, p.m - row0);
    let key0 = p.basePos + row0;          // the last key of the block's first row
    let nKeys = key0 + nr;`)
	w("    let sr = t %% %du;                    // this thread's score block: rows sr + %d*i, keys sk + %d*j of a tile", scoreRows, scoreRows, scoreKeys)
	w("    let sk = t / %du;", scoreRows)
	w("    let mr = t %% ROWS;                   // its softmax row, and which share of the row's keys")
	w("    let mh = t / ROWS;")
	w("    let vr = t %% %du;                    // its value block: rows vr + %d*i, vec4s vd + %d*j of a head", valueRows, valueRows, hd4/vVecs)
	w("    let vd = t / %du;", valueRows)
	for r := range attnRowBlockQ {
		w("    let qr%d = qb4 + (sr + %du) * rowDim4;", r, r*scoreRows)
	}
	for r := range vRows {
		for d := range vVecs {
			w("    var a%d_%d = vec4<f32>(0.0);", r, d)
		}
	}
	w("    var mPrev: f32 = -1e30;\n    var l: f32 = 0.0;")
	w("    for (var ts: u32 = 0u; ts < nKeys; ts = ts + KEYS) {\n        {")
	for k := range attnRowBlockK {
		w("            let s%d = ts + sk + %du;\n            let kb%d = s%d * kvDim4 + kvb4;", k, k*scoreKeys, k, k)
	}
	for r := range attnRowBlockQ {
		for k := range attnRowBlockK {
			w("            var d%d_%d: f32 = 0.0;", r, k)
		}
	}
	w("            for (var i: u32 = 0u; i < HD4; i = i + 1u) {")
	for k := range attnRowBlockK {
		w("                let kk%d = k4[kb%d + i];", k, k)
	}
	for r := range attnRowBlockQ {
		w("                let qq%d = q4[qr%d + i];", r, r)
		for k := range attnRowBlockK {
			w("                d%d_%d += dot(qq%d, kk%d);", r, k, r, k)
		}
	}
	w("            }")
	for r := range attnRowBlockQ {
		for k := range attnRowBlockK {
			w("            sc[(sk + %du) * ROWS + sr + %du] = select(-1e30, d%d_%d * p.scale, s%d <= key0 + sr + %du);",
				k*scoreKeys, r*scoreRows, r, k, k, r*scoreRows)
		}
	}
	w("        }\n        workgroupBarrier();\n        var mx: f32 = -1e30;")
	for j := range perShare {
		w("        mx = max(mx, sc[(mh + %du) * ROWS + mr]);", j*shares)
	}
	w("        red[t] = mx;\n        workgroupBarrier();")
	for h := range shares {
		w("        mx = max(mx, red[mr + %du]);", h*AttnRowBlockRows)
	}
	w("        workgroupBarrier();\n        mx = max(mPrev, mx);\n        let co = exp(mPrev - mx);\n        mPrev = mx;\n        var ls: f32 = 0.0;")
	for j := range perShare {
		w("        { let ix = (mh + %du) * ROWS + mr; let e = exp(sc[ix] - mPrev); sc[ix] = e; ls += e; }", j*shares)
	}
	w("        red[t] = ls;\n        if (mh == 0u) { rs[mr] = co; }\n        workgroupBarrier();\n        ls = 0.0;")
	for h := range shares {
		w("        ls += red[mr + %du];", h*AttnRowBlockRows)
	}
	w("        l = l * co + ls;")
	for r := range vRows {
		for d := range vVecs {
			w("        a%d_%d *= rs[vr + %du];", r, d, r*valueRows)
		}
	}
	w("        let te = min(KEYS, nKeys - ts);\n        for (var k: u32 = 0u; k < te; k = k + 1u) {")
	w("            let vb = (ts + k) * kvDim4 + kvb4 + vd;\n            let si = k * ROWS + vr;")
	for d := range vVecs {
		w("            let vv%d = v4[vb + %du];", d, d*hd4/vVecs)
	}
	for r := range vRows {
		w("            let w%d = sc[si + %du];", r, r*valueRows)
		for d := range vVecs {
			w("            a%d_%d += w%d * vv%d;", r, d, r, d)
		}
	}
	w("        }\n        workgroupBarrier();\n    }")
	w("    if (mh == 0u) { rs[mr] = l; }\n    workgroupBarrier();")
	for r := range vRows {
		w("    if (vr + %du < nr) {", r*valueRows)
		for d := range vVecs {
			w("        ctx[qb4 + (vr + %du) * rowDim4 + vd + %du] = a%d_%d / rs[vr + %du];", r*valueRows, d*hd4/vVecs, r, d, r*valueRows)
		}
		w("    }")
	}
	w("}")
	return b.String()
}
