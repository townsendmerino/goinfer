package memprice

import (
	"slices"
	"testing"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// TestKQuantSavings_onlyFromRecords: the q4k lane prices a native upload only for a projection with a K-quant record. A
// load whose file cannot be read back carries none (decoder.LoadGGUFBytes drops them once it closes the file), so it is
// priced at its int8 copies on both GPU lanes, and no projection is named native.
func TestKQuantSavings_onlyFromRecords(t *testing.T) {
	mk := func() linalg.WeightMat { return linalg.QuantizeInt8(make([]float32, 4*256), 4, 256, true) }
	build := func(recorded bool) *darch.Weights {
		w := &darch.Weights{Embed: mk(), LMHead: mk(), Layers: []darch.LayerWeights{{QProj: mk(), DownProj: mk()}},
			Arch: &darch.Architecture{NumLayers: 1}}
		if recorded {
			w.KQuant = map[*int8]archparts.KQuantSrc{}
			for _, wm := range []*linalg.WeightMat{&w.Layers[0].QProj, &w.Layers[0].DownProj} {
				q8, _, _, _ := wm.Int8()
				w.KQuant[unsafe.SliceData(q8)] = archparts.KQuantSrc{Kind: "q6k", Int8Bytes: 2000, NativeBytes: 1500}
			}
		}
		return w
	}
	for _, be := range []string{"metal", "cuda"} {
		with, without := build(true), build(false)
		if s := KQuantSavings(be, with, "q4k", 32, false); s != 1000 {
			t.Errorf("%s: two recorded projections save %d bytes, want 1000", be, s)
		}
		if s := KQuantSavings(be, without, "q4k", 32, false); s != 0 {
			t.Errorf("%s: no records, savings %d, want 0", be, s)
		}
		if k := KQuantNativeKind(be, without, "q4k", 32, false, &without.Layers[0].QProj); k != "" {
			t.Errorf("%s: no records, native kind %q, want \"\"", be, k)
		}
	}
}

// kquantLaneFixture is a q4k load's weights with every projection and the head recorded as K-quant (layers with Q5_K q, k
// and v, Q6_K down in every other layer, a Q6_K head), small int8 matrices keyed by their own data as the loader keys them.
// gemma4 makes the last two of its layers cross-layer-KV-shared and every odd layer global with K=V, so CUDA's lane
// drops k and v on the shared layers and v on the global ones.
func kquantLaneFixture(layers int, gemma4 bool) *darch.Weights {
	mk := func() linalg.WeightMat { return linalg.QuantizeInt8(make([]float32, 256), 1, 256, true) }
	w := &darch.Weights{Embed: mk(), LMHead: mk(), Layers: make([]darch.LayerWeights, layers),
		Arch: &darch.Architecture{NumLayers: layers}, KQuant: map[*int8]archparts.KQuantSrc{}}
	if gemma4 {
		w.Arch.Gemma4 = &archparts.Gemma4Params{SharedKVLayers: 2, KVShared: true}
		w.Arch.LayerIsGlobal = func(i int) bool { return i%2 == 1 }
	}
	note := func(wm *linalg.WeightMat, kind string) {
		q8, _, _, _ := wm.Int8()
		w.KQuant[unsafe.SliceData(q8)] = archparts.KQuantSrc{Kind: kind, Int8Bytes: 256, NativeBytes: 210}
	}
	for l := range w.Layers {
		lw := &w.Layers[l]
		for _, p := range []*linalg.WeightMat{&lw.QProj, &lw.KProj, &lw.VProj, &lw.OProj, &lw.GateProj, &lw.UpProj, &lw.DownProj} {
			*p = mk()
		}
		note(&lw.QProj, "q5k")
		note(&lw.KProj, "q5k")
		note(&lw.VProj, "q5k")
		if l%2 == 0 || gemma4 {
			note(&lw.DownProj, "q6k")
		}
		if gemma4 {
			note(&lw.OProj, "q5k")
		}
	}
	note(&w.LMHead, "q6k")
	return w
}

// kquantLaneWeights is every weight matrix of w, in and out of any lane, plus one w does not hold.
func kquantLaneWeights(w *darch.Weights) []*linalg.WeightMat {
	ws := []*linalg.WeightMat{&w.Embed, &w.LMHead}
	for l := range w.Layers {
		lw := &w.Layers[l]
		ws = append(ws, &lw.QProj, &lw.KProj, &lw.VProj, &lw.OProj, &lw.GateProj, &lw.UpProj, &lw.DownProj)
	}
	foreign := linalg.QuantizeInt8(make([]float32, 256), 1, 256, true)
	return append(ws, &foreign)
}

// TestKQuantNativeKind_isLaneMembership: for every weight, in and out of the lane, KQuantNativeKind names the recorded kind
// exactly when KQuantLane lists the weight, across the backends, quants, activation groups and the native-off switch the
// lane gates on, and across Gemma 4's shared-KV and K=V layers, which CUDA's lane leaves out.
func TestKQuantNativeKind_isLaneMembership(t *testing.T) {
	for _, gemma4 := range []bool{false, true} {
		w := kquantLaneFixture(6, gemma4)
		w.Layers[2].VFromK = true
		for _, be := range []string{"cuda", "metal", "webgpu", "cpu"} {
			for _, quant := range []string{"q4k", "int8"} {
				for _, g := range []int{32, 0, 64} {
					for _, off := range []bool{false, true} {
						lane := KQuantLane(be, w, quant, g, off)
						for i, wm := range kquantLaneWeights(w) {
							want := ""
							if slices.Contains(lane, wm) {
								s, _ := w.KQuantOf(wm)
								want = s.Kind
							}
							if got := KQuantNativeKind(be, w, quant, g, off, wm); got != want {
								t.Errorf("gemma4 %v %s %s group %d off %v weight %d: KQuantNativeKind %q, the lane says %q",
									gemma4, be, quant, g, off, i, got, want)
							}
						}
					}
				}
			}
		}
	}
	if k := KQuantNativeKind("cuda", nil, "q4k", 32, false, &linalg.WeightMat{}); k != "" {
		t.Errorf("nil weights: KQuantNativeKind %q, want \"\"", k)
	}
	// The shapes above must reach both answers, or the comparison checks nothing.
	w := kquantLaneFixture(6, true)
	if n := len(KQuantLane("cuda", w, "q4k", 32, false)); n == 0 || n == len(KQuantLane("metal", w, "q4k", 32, false)) {
		t.Errorf("gemma4 fixture: CUDA's lane holds %d weights, Metal's %d; want CUDA's non-empty and smaller", n, len(KQuantLane("metal", w, "q4k", 32, false)))
	}
}

// TestKQuantNativeKind_allocatesNothing: the CUDA build asks KQuantNativeKind about every projection, so on a lane the size
// of Phi-3 mini q4's (32 layers; q, k and v Q5_K, down Q6_K in half the layers, a Q6_K head: 113 weights) an answer, in the
// lane or out of it, allocates nothing.
func TestKQuantNativeKind_allocatesNothing(t *testing.T) {
	w := kquantLaneFixture(32, false)
	if n := len(KQuantLane("cuda", w, "q4k", 32, false)); n != 113 {
		t.Fatalf("the fixture's CUDA lane holds %d weights, want Phi-3 mini q4's 113", n)
	}
	for _, c := range []struct {
		name string
		wm   *linalg.WeightMat
		want string
	}{{"the head, last in the lane", &w.LMHead, "q6k"}, {"layer 31 gate, out of the lane", &w.Layers[31].GateProj, ""}} {
		var got string
		if a := testing.AllocsPerRun(20, func() { got = KQuantNativeKind("cuda", w, "q4k", 32, false, c.wm) }); a != 0 {
			t.Errorf("%s: %v allocations per answer, want 0", c.name, a)
		}
		if got != c.want {
			t.Errorf("%s: KQuantNativeKind %q, want %q", c.name, got, c.want)
		}
	}
}
