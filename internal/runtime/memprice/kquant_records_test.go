package memprice

import (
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
