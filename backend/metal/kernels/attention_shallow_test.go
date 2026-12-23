//go:build darwin

package kernels

import (
	"fmt"
	"math"
	"math/rand"
	"slices"
	"strings"
	"testing"

	"github.com/ebitengine/purego/objc"
)

// shallowBar bounds attention_shallow's per-head relative L2 error against float64 on synthetic inputs. It is a correctness bound,
// far above f32 rounding: a wrong key, table entry, scale or merge gives errors orders of magnitude past it.
const shallowBar = 1e-4

// shallowCase is one synthetic input: nH query heads of hd dims over nKV KV heads and nKeys keys. paged lays the cache out in
// permuted 64-key blocks behind a table; peaked aligns three keys with each KV head's first query, so the running softmax rescales.
type shallowCase struct {
	hd, nH, nKV, nKeys int
	peaked, paged      bool
}

// shallowCases covers both head dims, grouped and ungrouped heads, and key counts either side of one key per simdgroup (32) and of a
// cache block (64), up to the last depth the resident runs the kernel at.
func shallowCases() []shallowCase {
	var cs []shallowCase
	for _, g := range []struct{ hd, nH, nKV int }{{64, 14, 2}, {64, 4, 4}, {128, 12, 2}, {128, 4, 4}} {
		for _, nKeys := range []int{1, 2, 31, 32, 33, 64, 65, 257, 1000, 1023} {
			for _, peaked := range []bool{false, true} {
				for _, paged := range []bool{false, true} {
					cs = append(cs, shallowCase{g.hd, g.nH, g.nKV, nKeys, peaked, paged})
				}
			}
		}
	}
	return cs
}

// shallowTable is c's block table: identity, or (paged) a permutation of one more block than the keys fill.
func shallowTable(c shallowCase) []uint32 {
	table := make([]uint32, (c.nKeys+63)/64)
	perm := rand.New(rand.NewSource(int64(c.nKeys + c.hd))).Perm(len(table) + 1)
	for b := range table {
		table[b] = uint32(b)
		if c.paged {
			table[b] = uint32(perm[b])
		}
	}
	if c.paged && table[0] == 0 { // block 0 must move, or a one-block case would not see an ignored table
		table[0] = uint32(perm[len(table)])
	}
	return table
}

// shallowInputs builds q (f32, [nH*hd]) and f16 K/V ([nKeys][nKV][hd]).
func shallowInputs(c shallowCase) (q []float32, kh, vh []uint16) {
	rng := rand.New(rand.NewSource(int64(c.nKeys*1000 + c.hd*10 + c.nH)))
	q = make([]float32, c.nH*c.hd)
	for i := range q {
		q[i] = float32(rng.NormFloat64())
	}
	n := c.nKeys * c.nKV * c.hd
	kh, vh = make([]uint16, n), make([]uint16, n)
	for i := range n {
		kh[i] = f32ToF16(float32(rng.NormFloat64() * 0.5))
		vh[i] = f32ToF16(float32(rng.NormFloat64()))
	}
	if c.peaked {
		for _, s := range []int{0, c.nKeys / 3, c.nKeys - 1} {
			for h := range c.nKV {
				for d := range c.hd {
					kh[(s*c.nKV+h)*c.hd+d] = f32ToF16(q[h*(c.nH/c.nKV)*c.hd+d] * 0.35)
				}
			}
		}
	}
	return q, kh, vh
}

// shallowRef is grouped-query attention in float64 from the same f32 q and f16 K/V.
func shallowRef(c shallowCase, q []float32, kh, vh []uint16) []float64 {
	scale := float64(float32(1 / math.Sqrt(float64(c.hd))))
	ref, sc := make([]float64, c.nH*c.hd), make([]float64, c.nKeys)
	for h := range c.nH {
		kv, mx := h/(c.nH/c.nKV), math.Inf(-1)
		for s := range sc {
			var a float64
			for d := range c.hd {
				a += float64(q[h*c.hd+d]) * float64(f16ToF32(kh[(s*c.nKV+kv)*c.hd+d]))
			}
			sc[s] = a * scale
			mx = math.Max(mx, sc[s])
		}
		var sum float64
		for s := range sc {
			sc[s] = math.Exp(sc[s] - mx)
			sum += sc[s]
		}
		for d := range c.hd {
			var a float64
			for s := range sc {
				a += sc[s] * float64(f16ToF32(vh[(s*c.nKV+kv)*c.hd+d]))
			}
			ref[h*c.hd+d] = a / sum
		}
	}
	return ref
}

// shallowRun dispatches attention_shallow_hd<hd> from lib the way the resident does and returns its context rows.
func shallowRun(t *testing.T, d *Device, cq Queue, lib objc.ID, c shallowCase, q []float32, kh, vh []uint16) []float32 {
	t.Helper()
	pipe, err := d.NewComputePipeline(lib, fmt.Sprintf("attention_shallow_hd%d", c.hd))
	if err != nil {
		t.Fatalf("pipeline: %v", err)
	}
	if w, n := pipe.ThreadExecutionWidth(), pipe.MaxTotalThreads(); w != ShallowAttnSIMD || n < ShallowAttnThreads {
		t.Skipf("this GPU runs the kernel at SIMD width %d and %d threads a group; the resident does not bind it here", w, n)
	}
	table, row := shallowTable(c), c.nKV*c.hd
	kb, vb := d.NewBufferBytes((len(table)+1)*64*row*2), d.NewBufferBytes((len(table)+1)*64*row*2)
	for s := range c.nKeys {
		p := int(table[s/64])*64 + s%64
		copy(kb.U16s()[p*row:(p+1)*row], kh[s*row:(s+1)*row])
		copy(vb.U16s()[p*row:(p+1)*row], vh[s*row:(s+1)*row])
	}
	out := d.NewBufferLen(c.nH * c.hd)
	e := cq.Begin()
	e.Dispatch(pipe, c.nH*ShallowAttnThreads, ShallowAttnThreads, NewBufferFloats(d, q), kb, vb, out, NewBufferU32(d, uint32(c.nH)),
		NewBufferU32(d, uint32(c.nKV)), NewBufferU32(d, uint32(c.nKeys)), NewBufferFloats(d, []float32{float32(1 / math.Sqrt(float64(c.hd)))}),
		NewBufferUint32s(d, table))
	e.End()
	if err := e.Err(); err != nil {
		t.Fatalf("dispatch: %v", err)
	}
	return slices.Clone(out.Floats()[:c.nH*c.hd])
}

// shallowMisses runs every case on lib, calls report for each head outside the bar, and returns their count and the worst error.
func shallowMisses(t *testing.T, d *Device, lib objc.ID, report func(c shallowCase, h int, rel float64)) (misses int, worst float64) {
	t.Helper()
	cq := d.NewCommandQueue()
	for _, c := range shallowCases() {
		q, kh, vh := shallowInputs(c)
		got, ref := shallowRun(t, d, cq, lib, c, q, kh, vh), shallowRef(c, q, kh, vh)
		for h := range c.nH {
			var num, den float64
			for i := h * c.hd; i < (h+1)*c.hd; i++ {
				x := float64(got[i]) - ref[i]
				num, den = num+x*x, den+ref[i]*ref[i]
			}
			rel := math.Sqrt(num / den)
			worst = math.Max(worst, rel)
			if !(rel <= shallowBar) {
				misses++
				report(c, h, rel)
			}
		}
	}
	return misses, worst
}

// TestAttnShallowMatchesFloat64 checks both instantiations of attention_shallow against float64 attention.
func TestAttnShallowMatchesFloat64(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no metal device: %v", err)
	}
	lib, err := d.CompileLibrary(allKernels, MSL3_1)
	if err != nil {
		t.Fatalf("compile allKernels: %v", err)
	}
	misses, worst := shallowMisses(t, d, lib, func(c shallowCase, h int, rel float64) {
		t.Errorf("%+v head %d: relative L2 error %.3g vs float64 (bar %g)", c, h, rel, shallowBar)
	})
	t.Logf("%d cases, %d heads outside the bar; worst relative L2 error %.3g", len(shallowCases()), misses, worst)
}

// TestAttnShallow_plantsGoRed: the cases see an ignored block table, a merge that drops the partials' relative weights, and a lane
// that skips its last dimension; the first leaves every contiguous case inside the bar, which is why the paged ones exist.
func TestAttnShallow_plantsGoRed(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no metal device: %v", err)
	}
	for _, p := range []struct {
		name, from, to string
		pagedOnly      bool
	}{
		{"block table ignored", "uint row = kv_row(kt, s) * kvDim;", "uint row = s * kvDim;", true},
		{"merge weight dropped", "simd_sum(outs[sg*32u + lane] * w)", "simd_sum(outs[sg*32u + lane])", false},
		{"last lane dimension skipped", "for (uint j = 0u; j < V; j++) a += qv[j]", "for (uint j = 0u; j < V - 1u; j++) a += qv[j]", false},
	} {
		t.Run(p.name, func(t *testing.T) {
			if n := strings.Count(allKernels, p.from); n != 1 {
				t.Fatalf("the plant's source appears %d times in allKernels, want 1: %q", n, p.from)
			}
			lib, err := d.CompileLibrary(strings.Replace(allKernels, p.from, p.to, 1), MSL3_1)
			if err != nil {
				t.Fatalf("compile the planted library: %v", err)
			}
			contiguous := 0
			misses, _ := shallowMisses(t, d, lib, func(c shallowCase, _ int, _ float64) {
				if !c.paged {
					contiguous++
				}
			})
			if misses == 0 {
				t.Error("the planted kernel passes every case")
			}
			if p.pagedOnly && contiguous > 0 {
				t.Errorf("%d contiguous heads fall outside the bar: the plant is not about the table", contiguous)
			}
			t.Logf("%d heads outside the bar, %d of them contiguous", misses, contiguous)
		})
	}
}
