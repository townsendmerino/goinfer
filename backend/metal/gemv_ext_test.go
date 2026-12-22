//go:build darwin

package metal

import (
	"math"
	"math/rand"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// TestGemvExt_bitIdentical is D-B04's identity gate (docs/audit-metal-2026-09-30.md): teacher-forced decode on the tiny
// Qwen3.5 hybrid (DeltaNet layers, and MoE layers with a gated shared expert) with gemvExtOn against the same tokens
// with it off, each on its own freshly built resident. Every logit at every position must match bit for bit, and the
// on arm must have dispatched the coal rows kernel (DeltaNet qkv/z, the shared expert's down) and the SA rows kernel
// (the shared expert's gate|up), or the comparison is of a path with itself.
func TestGemvExt_bitIdentical(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	const steps = 24
	run := func(on bool) ([][]float32, [3]int) {
		prev := gemvExtOn
		gemvExtOn = on
		defer func() { gemvExtOn = prev }()
		m, err := decoder.Load(filepath.Join("../../testdata/qwen35-tiny"), decoder.Options{Quant: "int4", ResidentContext: 256, ResidentKVSlots: 1})
		if err != nil {
			t.Fatalf("load: %v", err)
		}
		defer m.Close()
		r, err := buildResident(m, metalCtxPlan{})
		if err != nil {
			t.Fatalf("build: %v", err)
		}
		defer r.Close()
		var out [][]float32
		e := make([]float32, r.H)
		for pos := range steps {
			r.embed.Row((pos*131+7)%r.V, e)
			out = append(out, slices.Clone(r.ForwardEmb(e, pos)))
		}
		return out, r.gemvExtRows
	}
	ref, off := run(false)
	got, on := run(true)
	if off != [3]int{} {
		t.Fatalf("the off arm dispatched rows kernels: %v", off)
	}
	if on[gemvExtKCoal] == 0 || on[gemvExtKSA] == 0 {
		t.Fatalf("the on arm dispatched coal/sa/resid rows kernels %v: the fixture did not reach the coal and SA sites", on)
	}
	diff := 0
	for p := range ref {
		for i := range ref[p] {
			if math.Float32bits(ref[p][i]) != math.Float32bits(got[p][i]) {
				diff++
			}
		}
	}
	t.Logf("%d positions x %d logits: %d differ; rows-form dispatches coal/sa/resid %v", steps, len(ref[0]), diff, on)
	if diff != 0 {
		t.Fatalf("%d logits differ with gemvExtOn: the rows kernels are not bit-identical to the ones they replace", diff)
	}
}

// TestW4F16QMV_residentDecodeLane exercises the zero-SRAM half2 W4F16 QMV + fused SwiGLU
// + f16 down_proj path through buildResident, encodeAttention, and encodeFFNWalk on a
// synthetic dense int4 model, confirming default W4F16 stays off, opt-in W4F16 matches
// W4A8 closely (cosine >= 0.99), and Close drives the device ledger to 0/0.
func TestW4F16QMV_residentDecodeLane(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	w := genTinyWeights(rand.New(rand.NewSource(42)))
	dir := t.TempDir()
	writeDense(t, dir, w)

	t.Setenv("GOINFER_METAL_DECODE_LANE", "")
	m, err := decoder.Load(dir, decoder.Options{Quant: "int4", ResidentContext: 32})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()

	r, err := buildResident(m, metalCtxPlan{})
	if err != nil {
		t.Fatalf("buildResident: %v", err)
	}
	defer func() {
		r.Close()
		if a, o := r.d.LedgerLen(); a != 0 || o != 0 {
			t.Errorf("after Close, LedgerLen = %d/%d, want 0/0", a, o)
		}
	}()

	if r.decodeLaneW4F16 {
		t.Fatal("decodeLaneW4F16 defaulted to true; default W4A8 lane must stay unchanged")
	}

	run := func(f16 bool) [][]float32 {
		r.decodeLaneW4F16 = f16
		defer func() { r.decodeLaneW4F16 = false }()
		toks := []int{1, 7, 13, 5, 2, 9}
		out := make([][]float32, len(toks))
		for pos, id := range toks {
			lg := r.Forward(id, pos)
			if err := r.takeExecErr(); err != nil {
				t.Fatalf("Forward(f16=%v, pos=%d): %v", f16, pos, err)
			}
			for j, v := range lg {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Fatalf("Forward(f16=%v, pos=%d) logit[%d] = %v", f16, pos, j, v)
				}
			}
			out[pos] = slices.Clone(lg)
		}
		return out
	}

	w4a8 := run(false)
	w4f16 := run(true)
	for pos := range w4a8 {
		var dot, na, nb float64
		for i := range w4a8[pos] {
			a, b := float64(w4a8[pos][i]), float64(w4f16[pos][i])
			dot += a * b
			na += a * a
			nb += b * b
		}
		cos := dot / (math.Sqrt(na)*math.Sqrt(nb) + 1e-300)
		if cos < 0.99 {
			t.Errorf("pos %d: W4F16 vs W4A8 logit cosine = %.6f, want >= 0.99", pos, cos)
		}
	}
}
