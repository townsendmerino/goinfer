//go:build gpu

package kernels

import (
	"math"
	"strings"
	"testing"

	"github.com/oliverbestmann/webgpu/wgpu"

	"github.com/townsendmerino/goinfer/backend/webgpu/internal/wgsl"
)

// attnBatchedOn runs a batched key-split pipeline (attnKeysBatchedShaderWGSL's bindings) over M query rows, row r
// attending keys up to firstKeys+r, and returns the packed [M, nH*hd] contexts.
func attnBatchedOn(t *testing.T, c *Context, p tiledPipes, q, keys, vals []float32, nH, nKV, hd, M, firstKeys int, scale float32) []float32 {
	t.Helper()
	n := M * nH * hd
	es := make([]wgpu.BindGroupEntry, 5)
	for i, d := range []wgpu.BufferInitDescriptor{
		{Contents: wgpu.ToBytes(q), Usage: wgpu.BufferUsageStorage},
		{Contents: wgpu.ToBytes(keys), Usage: wgpu.BufferUsageStorage},
		{Contents: wgpu.ToBytes(vals), Usage: wgpu.BufferUsageStorage},
		{Contents: wgpu.ToBytes(make([]float32, n)), Usage: wgpu.BufferUsageStorage | wgpu.BufferUsageCopySrc},
		{Contents: wgpu.ToBytes([]uint32{uint32(nH), uint32(nKV), uint32(hd), uint32(firstKeys - 1), uint32(nH / nKV), F32bits(scale), uint32(M), 0}), Usage: wgpu.BufferUsageUniform},
	} {
		b, err := c.device.TryCreateBufferInit(&d)
		if err != nil {
			t.Fatal(err)
		}
		defer b.Release()
		es[i] = wgpu.BindGroupEntry{Binding: uint32(i), Buffer: b, Size: b.GetSize()}
	}
	bg, err := c.device.TryCreateBindGroup(&wgpu.BindGroupDescriptor{Layout: p.Layout, Entries: es})
	if err != nil {
		t.Fatal(err)
	}
	defer bg.Release()
	enc, err := c.device.TryCreateCommandEncoder(nil)
	if err != nil {
		t.Fatal(err)
	}
	defer enc.Release()
	pass := enc.BeginComputePass(nil)
	pass.SetPipeline(p.Pl)
	pass.SetBindGroup(0, bg, nil)
	pass.DispatchWorkgroups(uint32(nH), uint32(M), 1)
	if err := pass.TryEnd(); err != nil {
		t.Fatal(err)
	}
	pass.Release()
	cmd, err := enc.TryFinish(nil)
	if err != nil {
		t.Fatal(err)
	}
	c.queue.Submit(cmd)
	cmd.Release()
	out, err := c.readbackRaw(es[3].Buffer, n)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// TestAttnKeysUnroll_matchesPlainLoops compares every shipped key-split attention pipeline (narrow, wide, both rows forms
// and the batched prefill's) with the same shader compiled with its plain loops, bit for bit. The head widths and key
// counts put zero, one and several steps in each unrolled loop, with and without a remainder, and cross a tile. Then the
// planted defects, each of which must differ.
func TestAttnKeysUnroll_matchesPlainLoops(t *testing.T) {
	c, err := New()
	if err != nil {
		t.Skipf("no GPU adapter: %v", err)
	}
	defer c.Close()
	for _, f := range []func() error{c.ensureAttn, c.ensureAttnWide, c.ensureAttnKeysRows, c.ensurePrefillBatched} {
		if err := f(); err != nil {
			t.Fatal(err)
		}
	}
	must := func(src string, err error) string {
		if err != nil {
			t.Fatal(err)
		}
		return src
	}
	compile := func(src string) tiledPipes {
		sh, pl, ly, err := c.mkPipeline("attn-keys-plain", src)
		if err != nil {
			t.Fatal(err)
		}
		return tiledPipes{sh: sh, Pl: pl, Layout: ly}
	}
	const M = 3
	type run func(p tiledPipes, q, keys, vals []float32, hd, firstKeys, start int) []float32
	const nH, nKV = 4, 2
	scaleOf := func(hd int) float32 { return float32(1.0 / math.Sqrt(float64(hd))) }
	single := func(p tiledPipes, q, keys, vals []float32, hd, firstKeys, start int) []float32 {
		n := firstKeys * nKV * hd
		out, err := c.attentionOn(p.Pl, p.Layout, q[:nH*hd], keys[:n], vals[:n], nH, nKV, hd, firstKeys, min(start, firstKeys-1), scaleOf(hd))
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	rows := func(p tiledPipes, q, keys, vals []float32, hd, firstKeys, start int) []float32 {
		return attnRowsOn(t, c, p, q, keys, vals, nH, nKV, hd, M, firstKeys, start*100, scaleOf(hd))
	}
	batched := func(p tiledPipes, q, keys, vals []float32, hd, firstKeys, _ int) []float32 {
		return attnBatchedOn(t, c, p, q, keys, vals, nH, nKV, hd, M, firstKeys, scaleOf(hd))
	}
	narrowHD, wideHD := []int{4, 60, 64, 72, 128}, []int{132, 192, 256}
	forms := []struct {
		name    string
		shipped tiledPipes
		src     string
		hds     []int
		run     run
	}{
		{"narrow", tiledPipes{Pl: c.attnKeysPipeline, Layout: c.attnKeysLayout}, wgsl.AttnKeysShaderWGSL, narrowHD, single},
		{"wide", c.attnKeysWide, must(attnKeysWideSource()), wideHD, single},
		{"narrow rows", c.attnKeysRows[0], must(attnKeysRowsSource(false)), narrowHD, rows},
		{"wide rows", c.attnKeysRows[1], must(attnKeysRowsSource(true)), wideHD, rows},
		{"batched", tiledPipes{Pl: c.attnKeysBatchedPipeline, Layout: c.attnKeysBatchedLayout}, wgsl.AttnKeysBatchedShaderWGSL, narrowHD, batched},
	}
	keyCounts := []int{1, 31, 32, 33, 100, attnKeysTile - 1, attnKeysTile, attnKeysTile + 33}
	differing := func(r run, a, b tiledPipes, hd, nKeys, start int) (diff, nonzero int) {
		kv := (nKeys + M - 1) * nKV * hd
		q, keys, vals := randMat(M*nH*hd, 1), randMat(kv, 2), randMat(kv, 3)
		x, y := r(a, q, keys, vals, hd, nKeys, start), r(b, q, keys, vals, hd, nKeys, start)
		for i := range x {
			if math.Float32bits(x[i]) != math.Float32bits(y[i]) {
				diff++
			}
			if x[i] != 0 {
				nonzero++
			}
		}
		return diff, nonzero
	}
	for _, f := range forms {
		plain := compile(f.src)
		for _, hd := range f.hds {
			for _, k := range keyCounts {
				for _, start := range []int{0, 5} {
					d, nz := differing(f.run, plain, f.shipped, hd, k, start)
					if d != 0 {
						t.Errorf("%s hd=%d keys=%d start=%d: %d outputs differ in their bits from the plain loops'", f.name, hd, k, start, d)
					}
					if nz == 0 {
						t.Errorf("%s hd=%d keys=%d start=%d: every output is zero, so the comparison saw nothing", f.name, hd, k, start)
					}
				}
			}
		}
	}

	plain := compile(wgsl.AttnKeysShaderWGSL)
	unrolled := must(attnKeysUnrolled("attn-keys", wgsl.AttnKeysShaderWGSL))
	for name, d := range map[string]struct {
		old, new  string
		hd, nKeys int
	}{
		"the score remainder dropped":         {"for (; i < hd4; i = i + 1u) {", "for (; i < 0u; i = i + 1u) {", 72, 40},
		"the V-sum remainder dropped":         {"for (; s < tileEnd; s = s + 1u) {", "for (; s < 0u; s = s + 1u) {", 64, 33},
		"a key's value read for its neighbor": {"let v7 = vals[(s + 7u) ", "let v7 = vals[(s + 6u) ", 64, 40},
		"a score term taken twice":            {"let ku3 = k4[kb + i + 3u];", "let ku3 = k4[kb + i + 2u];", 64, 40},
	} {
		if strings.Count(unrolled, d.old) != 1 {
			t.Fatalf("%s: the text to edit appears %d times", name, strings.Count(unrolled, d.old))
		}
		if n, _ := differing(single, plain, compile(strings.Replace(unrolled, d.old, d.new, 1)), d.hd, d.nKeys, 0); n == 0 {
			t.Errorf("%s: the gate stayed green", name)
		} else {
			t.Logf("%s: red (%d outputs differ)", name, n)
		}
	}
	if _, err := attnKeysUnrolled("no loops", "fn main() {}"); err == nil {
		t.Error("a source without the two loops was accepted")
	}
}

// TestAttnPrefillRows_nearFloat64 grades the several-rows prefill attention against a float64 softmax written out here,
// and holds it to the one-row kernel's own distance from that reference: over head widths on both sides of a lane group,
// row counts on both sides of a workgroup's share, and key counts that end inside, on and past a tile. Its planted
// defects miss the bar.
func TestAttnPrefillRows_nearFloat64(t *testing.T) {
	c, err := New()
	if err != nil {
		t.Skipf("no GPU adapter: %v", err)
	}
	defer c.Close()
	c.prefillRowsAttn = true
	if err := c.ensurePrefillBatched(); err != nil {
		t.Fatal(err)
	}
	const nH, nKV = 4, 2
	exact := func(q, keys, vals []float32, hd, M, firstKeys int, scale float32) []float64 {
		out := make([]float64, M*nH*hd)
		for r := range M {
			for h := range nH {
				kv := h / (nH / nKV) * hd
				w := make([]float64, firstKeys+r)
				top := math.Inf(-1)
				for s := range w {
					for d := range hd {
						w[s] += float64(q[(r*nH+h)*hd+d]) * float64(keys[s*nKV*hd+kv+d])
					}
					w[s] *= float64(scale)
					top = math.Max(top, w[s])
				}
				var sum float64
				for s := range w {
					w[s] = math.Exp(w[s] - top)
					sum += w[s]
				}
				for s := range w {
					for d := range hd {
						out[(r*nH+h)*hd+d] += w[s] / sum * float64(vals[s*nKV*hd+kv+d])
					}
				}
			}
		}
		return out
	}
	far := func(p tiledPipes, hd, M, firstKeys int) float64 {
		kv := (firstKeys + M - 1) * nKV * hd
		q, keys, vals := randMat(M*nH*hd, 1), randMat(kv, 2), randMat(kv, 3)
		scale := float32(1.0 / math.Sqrt(float64(hd)))
		want, got := exact(q, keys, vals, hd, M, firstKeys, scale), attnBatchedOn(t, c, p, q, keys, vals, nH, nKV, hd, M, firstKeys, scale)
		var worst float64
		for i := range want {
			if d := math.Abs(want[i] - float64(got[i])); !(d <= worst) { // a NaN counts as the worst
				worst = d
			}
		}
		return worst
	}
	const bar = 2e-5
	one := tiledPipes{Pl: c.attnKeysBatchedPipeline, Layout: c.attnKeysBatchedLayout}
	for _, hd := range []int{4, 60, 64, 128} {
		for _, M := range []int{1, 7, 8, 9, 17} {
			for _, keys := range []int{1, 100, 121, 128, 129, 700} {
				if d := far(c.attnPrefillRows, hd, M, keys); !(d <= bar) {
					t.Errorf("hd=%d rows=%d keys=%d: %.3g from the float64 softmax, want at most %.0e", hd, M, keys, d, bar)
				}
			}
		}
	}
	if d := far(one, 64, 17, 700); !(d <= bar) {
		t.Errorf("the one-row kernel is %.3g from the reference: the bar is not one a good kernel meets", d)
	}
	for name, edit := range map[string][2]string{
		"a row attends the next row's key":   {"d[r] * p.scale, s <= key0 + r);", "d[r] * p.scale, s <= key0 + r + 1u);"},
		"a tile's running maximum ignored":   {"corr[r] = exp(mVal[r] - mnew);", "corr[r] = 1.0;"},
		"the last key subset left out":       {"for (var j: u32 = 1u; j < nsub; j = j + 1u) {", "for (var j: u32 = 2u; j < nsub; j = j + 1u) {"},
		"every row given the first's query":  {"dot(sq[i * R + r], kk)", "dot(sq[i * R], kk)"},
		"a row's context written a row late": {"ctx[qb4 + r * rowDim4 + t] =", "ctx[qb4 + ((r + 1u) % nr) * rowDim4 + t] ="},
	} {
		if strings.Count(wgsl.AttnPrefillRowsShaderWGSL, edit[0]) != 1 {
			t.Fatalf("%s: the text to edit appears %d times", name, strings.Count(wgsl.AttnPrefillRowsShaderWGSL, edit[0]))
		}
		sh, pl, ly, err := c.mkPipeline("attn-prefill-rows-defect", strings.Replace(wgsl.AttnPrefillRowsShaderWGSL, edit[0], edit[1], 1))
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if d := far(tiledPipes{sh: sh, Pl: pl, Layout: ly}, 64, 9, 300); d <= bar {
			t.Errorf("%s: the bar stayed green (%.3g)", name, d)
		}
	}
}
