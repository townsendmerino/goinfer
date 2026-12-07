package decoder

import (
	"math"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"

	"github.com/townsendmerino/goinfer/internal/runtime/wbuild"
	"github.com/townsendmerino/goinfer/internal/testassets"
)

// nativeTinyGGUF writes the tiny Inkling 2 with native gate‖up experts (testassets.WriteNativeTinyInkling2GGUF) and returns its path.
func nativeTinyGGUF(t *testing.T) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "inkling2-native-tiny.gguf")
	if err := testassets.WriteNativeTinyInkling2GGUF(inkling2TinyDir+"/inkling2-loop-tiny.gguf", path); err != nil {
		t.Fatal(err)
	}
	return path
}

// TestNativeExperts_tinyInkling2: Options.NativeExperts keeps the rewritten tiny Inkling 2's gate/up experts in their native
// kinds, holding exactly the values the plain f32 load dequantizes and scales, and the CPU decode through them tracks the
// f32 load's logits to rounding (only the dot order differs); at int8 it loads and decodes too. Close releases the mapping.
func TestNativeExperts_tinyInkling2(t *testing.T) {
	path := nativeTinyGGUF(t)
	plain, err := Load(path, Options{Quant: "f32", DirectLoad: true})
	if err != nil {
		t.Fatal(err)
	}
	defer plain.Close()
	native, err := Load(path, Options{Quant: "f32", DirectLoad: true, NativeExperts: true, Backend: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	if native.w.GGUF == nil {
		t.Fatal("the native load does not hold the GGUF mapping its experts alias")
	}
	kinds := map[linalg.Kind]int{}
	got, want := make([]float32, plain.w.Arch.HiddenDim), make([]float32, plain.w.Arch.HiddenDim)
	for l := range native.w.Layers {
		for e := range native.w.Layers[l].Experts {
			ne, pe := &native.w.Layers[l].Experts[e], &plain.w.Layers[l].Experts[e]
			for _, pair := range [][2]*linalg.WeightMat{{&ne.Gate, &pe.Gate}, {&ne.Up, &pe.Up}} {
				n, p := pair[0], pair[1]
				if !linalg.IsGGMLKind(n.Kind()) {
					t.Fatalf("layer %d expert %d: gate/up kind %s, want a native kind", l, e, n.Kind())
				}
				kinds[n.Kind()]++
				for row := range n.Rows() {
					n.Row(row, got)
					p.Row(row, want)
					for j := range got {
						if math.Float32bits(got[j]) != math.Float32bits(want[j]) {
							t.Fatalf("layer %d expert %d %s row %d [%d] = %v, the f32 load holds %v", l, e, n.Kind(), row, j, got[j], want[j])
						}
					}
				}
			}
			if ne.Down.Kind() != "f32" {
				t.Fatalf("layer %d expert %d: down is %s; an F32 tensor stays as the load's quant", l, e, ne.Down.Kind())
			}
		}
	}
	if len(kinds) != len(testassets.NativeTinyKinds) {
		t.Fatalf("native kinds held: %v, want all of %d", kinds, len(testassets.NativeTinyKinds))
	}

	toks := []int{1, 5, 9, 17, 33, 2, 64, 7}
	pc, nc := plain.NewCache(len(toks)), native.NewCache(len(toks))
	for i, tok := range toks {
		pl, _, err := plain.ForwardCapture(tok, pc, nil)
		if err != nil {
			t.Fatal(err)
		}
		nl, _, err := native.ForwardCapture(tok, nc, nil)
		if err != nil {
			t.Fatal(err)
		}
		var dot, pp, nn float64
		pa, na := 0, 0
		for j := range pl {
			dot += float64(pl[j]) * float64(nl[j])
			pp += float64(pl[j]) * float64(pl[j])
			nn += float64(nl[j]) * float64(nl[j])
			if pl[j] > pl[pa] {
				pa = j
			}
			if nl[j] > nl[na] {
				na = j
			}
		}
		if cos := dot / math.Sqrt(pp*nn); cos < 0.99999 || pa != na {
			t.Fatalf("position %d: cosine %.8f, argmax %d vs the f32 load's %d", i, cos, na, pa)
		}
	}

	// The paths the option grid marks n/a for NativeExperts: Inkling 2, the one family whose loader builds native experts,
	// takes no batched prefill, no batched CPU decode and no speculative verify.
	if native.canBatchN(4) || native.cpuBatchModelEligible() == nil || native.specRollbackSafe() {
		t.Fatalf("native Inkling 2: canBatchN %v, batched CPU decode eligible %v, spec rollback safe %v; the option grid's n/a cells for NativeExperts need tests",
			native.canBatchN(4), native.cpuBatchModelEligible() == nil, native.specRollbackSafe())
	}

	native.Close()
	if native.w.GGUF != nil {
		t.Fatal("Close left the native experts' mapping open")
	}

	q8, err := Load(path, Options{Quant: "int8", DirectLoad: true, NativeExperts: true})
	if err != nil {
		t.Fatal(err)
	}
	defer q8.Close()
	logits, _, err := q8.ForwardCapture(toks[0], q8.NewCache(1), nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatal("int8 + native experts: non-finite logit")
		}
	}
}

// TestNativeExperts_refusals: Load refuses NativeExperts off the CPU backend, with q4k, on a .giw or safetensors source,
// and on a file in which it would build no native tensor (it is never inert).
func TestNativeExperts_refusals(t *testing.T) {
	path := nativeTinyGGUF(t)
	for _, c := range []struct {
		name, path string
		opts       Options
		want       string
	}{
		{"webgpu", path, Options{Quant: "int8", DirectLoad: true, NativeExperts: true, Backend: "webgpu"}, "cpu, cuda and metal backends only"},
		{"q4k", path, Options{Quant: "q4k", DirectLoad: true, NativeExperts: true}, "q4k"},
		{"no native tensor", inkling2TinyDir + "/inkling2-loop-tiny.gguf", Options{Quant: "f32", DirectLoad: true, NativeExperts: true}, "no expert tensor"},
		{"giw", filepath.Join(t.TempDir(), "absent.giw"), Options{Quant: "int8", NativeExperts: true}, "needs a .gguf"},
		{"safetensors", "../testdata/phi3-tiny", Options{Quant: "int8", DirectLoad: true, NativeExperts: true}, "needs a .gguf"},
	} {
		m, err := Load(c.path, c.opts)
		if err == nil {
			m.Close()
			t.Fatalf("%s: loaded; want a refusal", c.name)
		}
		if !strings.Contains(err.Error(), c.want) {
			t.Fatalf("%s: err = %v, want it to name %q", c.name, err, c.want)
		}
	}
}

// TestNativeExperts_fitPricesStoredBytes: under NativeExperts the fit guard prices each native gate-up stack at its stored
// bytes (the tiny rewrite's gate-up tensors) rather than at the load's quant, and counts them out of the experts a CUDA
// expert cache would pin; without the option nothing changes.
func TestNativeExperts_fitPricesStoredBytes(t *testing.T) {
	path := nativeTinyGGUF(t)
	g, err := OpenGGUFMmap(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	var stored int64
	var quantPriced float64
	price := wbuild.NativeExpertPricer(g, "inkling2_loop", &stored)
	for _, name := range g.Names() {
		dims, _ := g.Dims(name)
		if _, ok := price(name, dims); ok {
			quantPriced += quantBytesPerElem(quantInt8I8) * float64(dims[0]*dims[1]*dims[2])
		}
	}
	delta := stored - int64(math.Round(quantPriced))
	if stored == 0 {
		t.Fatal("the tiny native rewrite holds no native expert tensor")
	}
	pt, pe, pn := estimateGGUFWeightBreakdownWith(path, quantInt8I8, false, false, nil)
	nt, ne, nn := estimateGGUFWeightBreakdownWith(path, quantInt8I8, false, true, nil)
	if pn != 0 {
		t.Errorf("without NativeExperts, %d bytes priced as native", pn)
	}
	if nn != stored {
		t.Errorf("native share %d, want the native tensors' stored %d", nn, stored)
	}
	near := func(a, b int64) bool { return a-b <= 2 && b-a <= 2 } // the sums are float64, truncated once
	if !near(nt, pt+delta) || !near(ne, pe+delta) {
		t.Errorf("total %d experts %d, want %d and %d (the int8 price of the native tensors replaced by their stored bytes)",
			nt, ne, pt+delta, pe+delta)
	}
}

// TestNativeExperts_defaultResolution: when NativeExpertsDefault is set (as chat, serve and fit do when --native-experts
// is left at its default), NativeExpertsFor stays on for a GGUF carrying native low-bit experts on cpu/cuda and quietly
// turns off for non-native GGUFs, .giw/safetensors, q4k, and unsupported backends.
func TestNativeExperts_defaultResolution(t *testing.T) {
	nativePath := nativeTinyGGUF(t)
	plainPath := inkling2TinyDir + "/inkling2-loop-tiny.gguf"
	for _, c := range []struct {
		name string
		path string
		opts Options
		want bool
	}{
		{"default native cpu", nativePath, Options{NativeExperts: true, NativeExpertsDefault: true, Backend: "cpu"}, true},
		{"default native cuda", nativePath, Options{NativeExperts: true, NativeExpertsDefault: true, Backend: "cuda"}, true},
		{"default native auto backend", nativePath, Options{NativeExperts: true, NativeExpertsDefault: true}, true},
		{"default native metal on", nativePath, Options{NativeExperts: true, NativeExpertsDefault: true, Backend: "metal"}, true},
		{"default native webgpu off", nativePath, Options{NativeExperts: true, NativeExpertsDefault: true, Backend: "webgpu"}, false},
		{"default native q4k off", nativePath, Options{NativeExperts: true, NativeExpertsDefault: true, Quant: "q4k"}, false},
		{"default non-native gguf off", plainPath, Options{NativeExperts: true, NativeExpertsDefault: true, Backend: "cpu"}, false},
		{"default giw off", filepath.Join(t.TempDir(), "x.giw"), Options{NativeExperts: true, NativeExpertsDefault: true}, false},
		{"explicit opt-out", nativePath, Options{NativeExperts: false, NativeExpertsDefault: false, Backend: "cpu"}, false},
		{"explicit opt-in stays true", plainPath, Options{NativeExperts: true, NativeExpertsDefault: false, Backend: "cpu"}, true},
	} {
		if got := NativeExpertsFor(c.path, c.opts); got != c.want {
			t.Errorf("%s: NativeExpertsFor = %v, want %v", c.name, got, c.want)
		}
	}
	// Default on a non-native GGUF loads without error (unlike an explicit request, which refuses).
	m, err := Load(plainPath, Options{Quant: "f32", DirectLoad: true, NativeExperts: true, NativeExpertsDefault: true, Backend: "cpu"})
	if err != nil {
		t.Fatalf("default NativeExperts on plain GGUF: %v", err)
	}
	m.Close()
	// Default on a native GGUF keeps its native blocks.
	mn, err := Load(nativePath, Options{Quant: "int8", DirectLoad: true, NativeExperts: true, NativeExpertsDefault: true, Backend: "cpu"})
	if err != nil {
		t.Fatalf("default NativeExperts on native GGUF: %v", err)
	}
	defer mn.Close()
	if wbuild.CountNativeGGML(mn.w) == 0 {
		t.Fatal("default NativeExperts on native GGUF built 0 native tensors")
	}
}
