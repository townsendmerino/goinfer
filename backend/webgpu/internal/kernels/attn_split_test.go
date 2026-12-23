//go:build gpu

package kernels

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/oliverbestmann/webgpu/wgpu"
	"github.com/townsendmerino/goinfer/backend/webgpu/internal/wgsl"
)

// attnSplitRun is one token's split-KV attention, both passes, over partials that start as NaN: a chunk the merge reads
// and the first pass did not write shows.
func attnSplitRun(t *testing.T, c *Context, sp, mg tiledPipes, q, keys, vals, sinks []float32, nH, nKV, hd, nKeys, start int, scale float32) []float32 {
	t.Helper()
	buf := func(b []byte, u wgpu.BufferUsage) *wgpu.Buffer {
		b2, err := c.device.TryCreateBufferInit(&wgpu.BufferInitDescriptor{Contents: b, Usage: u})
		if err != nil {
			t.Fatal(err)
		}
		return b2
	}
	hasSink := uint32(1)
	if sinks == nil {
		hasSink, sinks = 0, []float32{0}
	}
	nan := make([]float32, nH*wgsl.AttnSplits*wgsl.AttnSplitPartialWidth(hd))
	for i := range nan {
		nan[i] = float32(math.NaN())
	}
	st := wgpu.BufferUsageStorage
	qb, kb, vb, sb, pb := buf(wgpu.ToBytes(q), st), buf(wgpu.ToBytes(keys), st), buf(wgpu.ToBytes(vals), st), buf(wgpu.ToBytes(sinks), st), buf(wgpu.ToBytes(nan), st)
	defer func() {
		for _, b := range []*wgpu.Buffer{qb, kb, vb, sb, pb} {
			b.Release()
		}
	}()
	return w4Encode(t, c, nH*hd, func(dst *wgpu.Buffer, uni func([]uint32) *wgpu.Buffer, bind func(*wgpu.BindGroupLayout, ...*wgpu.Buffer) *wgpu.BindGroup, disp func(*wgpu.ComputePipeline, *wgpu.BindGroup, uint32, uint32)) {
		p := uni([]uint32{uint32(nH), uint32(nKV), uint32(hd), uint32(nKeys), uint32(start), uint32(nH / nKV), F32bits(scale), 0})
		hs := uni([]uint32{hasSink, 0, 0, 0})
		disp(sp.Pl, bind(sp.Layout, qb, kb, vb, pb, sb, p, hs), uint32(nH), wgsl.AttnSplits)
		disp(mg.Pl, bind(mg.Layout, pb, dst, p), uint32((nH*hd+63)/64), 1)
	})
}

// The split-KV pair against the float64 reference, at key counts on both sides of a lane, a chunk, the first full set
// of chunks and a chunk wider than a tile, from key 0 and from a window start, with and without a sink. Then planted
// defects, each of which must fail the same bar.
func TestAttnSplit_parity(t *testing.T) {
	c := newOrSkipHW(t)
	t.Cleanup(func() { c.Close() })
	if err := c.ensureAttnSplit(); err != nil {
		t.Fatal(err)
	}
	type shape struct{ nH, nKV, hd int }
	const S = wgsl.AttnSplits
	grade := func(sp, mg tiledPipes, g shape, nKeys, start int, sink bool) string {
		kvDim := g.nKV * g.hd
		scale := float32(1 / math.Sqrt(float64(g.hd)))
		q, keys, vals := randMat(g.nH*g.hd, 1), randMat(nKeys*kvDim, 2), randMat(nKeys*kvDim, 3)
		var sinks []float32
		ref := attnRef64(q, keys, vals, g.nH, g.nKV, g.hd, nKeys, start, scale)
		if sink {
			sinks = make([]float32, g.nH)
			for h := range sinks {
				sinks[h] = 0.5 + float32(h)
			}
			ref = attnRef64Sink(q, keys, vals, sinks, g.nH, g.nKV, g.hd, nKeys, start, scale)
		}
		got := attnSplitRun(t, c, sp, mg, q, keys, vals, sinks, g.nH, g.nKV, g.hd, nKeys, start, scale)
		worst := 0.0
		for i := range got {
			d := math.Abs(float64(got[i]) - float64(ref[i]))
			if !(d <= worst) { // a NaN difference counts as the worst
				worst = d
			}
		}
		if !(worst <= 1e-4) {
			return fmt.Sprintf("max |diff| %.3g from the float64 reference, want at most 1e-4", worst)
		}
		return ""
	}
	type cut struct{ nKeys, start int }
	cuts := []cut{{1, 0}, {127, 0}, {128, 0}, {129, 0}, {2047, 0}, {2048, 0}, {S * 128, 0}, {S*128 + 1, 0}, {9001, 0}, {5000, 1700}}
	shapes := []shape{{4, 2, 64}, {2, 1, 128}, {3, 3, 96}, {2, 2, 40}, {2, 1, 4}}
	for _, g := range shapes {
		for _, k := range cuts {
			for _, sink := range []bool{false, true} {
				if why := grade(c.attnSplit.partials, c.attnSplit.merge, g, k.nKeys, k.start, sink); why != "" {
					t.Errorf("%+v nKeys=%d start=%d sink=%v: %s", g, k.nKeys, k.start, sink, why)
				}
			}
		}
	}
	// A chunk wider than one tile of scores.
	if why := grade(c.attnSplit.partials, c.attnSplit.merge, shape{1, 1, 16}, S*2048+300, 0, true); why != "" {
		t.Errorf("a chunk past one tile: %s", why)
	}

	for _, d := range []struct {
		name     string
		merge    bool
		old, new string
		sink     bool
	}{
		{"every chunk seeded with the sink", false, "hs.v == 1u && split == 0u", "hs.v == 1u", true},
		{"the last lanes' keys dropped from the V-sum", false, "for (var j: u32 = 1u; j < nsub; j = j + 1u) { o", "for (var j: u32 = 1u; j < nsub - 1u; j = j + 1u) { o", false},
		{"the V-sum's remainder loop dropped", false, "for (; s < tileEnd; s = s + nsub) { a = a", "for (; s < 0u; s = s + nsub) { a = a", false},
		{"a chunk's own maximum ignored by the merge", true, "let c = exp(part[b + hd] - m);", "let c = 1.0;", false},
		{"the last chunk left out of the merge", true, "let n = min(SPLITS, (span + chunk - 1u) / chunk);", "let n = min(SPLITS, span / chunk);", false},
	} {
		src := wgsl.AttnSplitShaderWGSL
		if d.merge {
			src = wgsl.AttnSplitMergeShaderWGSL
		}
		if n := strings.Count(src, d.old); n != 1 {
			t.Fatalf("%s: the text to edit appears %d times", d.name, n)
		}
		sh, pl, ly, err := c.mkPipeline("attn-split-defect", strings.Replace(src, d.old, d.new, 1))
		if err != nil {
			t.Fatalf("%s: %v", d.name, err)
		}
		sp, mg := c.attnSplit.partials, c.attnSplit.merge
		if d.merge {
			mg = tiledPipes{sh: sh, Pl: pl, Layout: ly}
		} else {
			sp = tiledPipes{sh: sh, Pl: pl, Layout: ly}
		}
		if why := grade(sp, mg, shapes[0], 1001, 0, d.sink); why == "" {
			t.Errorf("%s: the bar stayed green", d.name)
		} else {
			t.Logf("%s: red (%s)", d.name, why)
		}
	}
}

// The lane is on for the two adapter families that passed its fidelity gate, and for no other.
func TestAttnSplitFloorFor(t *testing.T) {
	for _, tc := range []struct {
		name    string
		backend wgpu.BackendType
		vendor  uint32
		want    int
	}{
		{"Metal", wgpu.BackendTypeMetal, 0, 2048},
		{"NVIDIA, Vulkan", wgpu.BackendTypeVulkan, vendorNVIDIA, 2048},
		{"NVIDIA, D3D12", wgpu.BackendTypeD3D12, vendorNVIDIA, AttnSplitOff},
		{"Intel, Vulkan", wgpu.BackendTypeVulkan, vendorIntel, AttnSplitOff},
		{"AMD, Vulkan", wgpu.BackendTypeVulkan, 0x1002, AttnSplitOff},
	} {
		if got := attnSplitFloorFor(tc.backend, tc.vendor); got != tc.want {
			t.Errorf("%s: a floor of %d keys, want %d", tc.name, got, tc.want)
		}
	}
	c := newOrSkipHW(t)
	t.Cleanup(func() { c.Close() })
	if got, want := c.attnSplit.minKeys, attnSplitFloorFor(c.info.BackendType, c.info.VendorId); got != want {
		t.Errorf("this adapter's context starts the lane at %d keys, want %d", got, want)
	}
}

// attnRef64Sink is attnRef64 with one more key a head, of value zero, at the sink's score.
func attnRef64Sink(q, keys, vals, sinks []float32, nH, nKV, hd, nKeys, start int, scale float32) []float32 {
	kvDim, group := nKV*hd, nH/nKV
	ref := make([]float32, nH*hd)
	for qh := range nH {
		kvb := qh / group * hd
		maxS := float64(sinks[qh])
		sc := make([]float64, nKeys)
		for s := start; s < nKeys; s++ {
			var dot float64
			for d := range hd {
				dot += float64(q[qh*hd+d]) * float64(keys[s*kvDim+kvb+d])
			}
			sc[s] = dot * float64(scale)
			maxS = math.Max(maxS, sc[s])
		}
		sum := math.Exp(float64(sinks[qh]) - maxS)
		out := make([]float64, hd)
		for s := start; s < nKeys; s++ {
			w := math.Exp(sc[s] - maxS)
			sum += w
			for d := range hd {
				out[d] += w * float64(vals[s*kvDim+kvb+d])
			}
		}
		for d := range hd {
			ref[qh*hd+d] = float32(out[d] / sum)
		}
	}
	return ref
}
