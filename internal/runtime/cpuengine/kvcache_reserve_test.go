package cpuengine

import (
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// TestNewCacheForArch_paddedReservationHoldsThePlan builds an f32 and an f16 cache for capHint rows on an architecture whose
// KV row (16 heads x 128) Architecture.KVRowPad pads at either precision, and fills the planned rows: neither may grow.
func TestNewCacheForArch_paddedReservationHoldsThePlan(t *testing.T) {
	const capHint = 1024
	a := &darch.Architecture{
		NumLayers: 2, NumHeads: 16, NumKVHeads: 16, HeadDim: 128, HiddenDim: 2048, IntermediateDim: 64, VocabSize: 32,
		NormEps: 1e-6, KVRowPadAlign: archparts.KVRowPadAlignDefault,
	}
	if a.KVRowPad(4) == 0 || a.KVRowPad(2) == 0 || !a.KVF16OK() {
		t.Fatalf("fixture: want an architecture padded at f32 and f16 and f16-eligible")
	}
	k := make([]float32, a.NumKVHeads*a.HeadDim)
	for _, kvH := range []bool{false, true} {
		c := NewCacheForArch(a, capHint, false, kvH, nil)
		if c.RowPad == 0 {
			t.Fatalf("kvF16=%v: the cache is not padded", kvH)
		}
		before := KVRegrows.Load()
		for range capHint {
			for l := range a.NumLayers {
				c.Append(l, k, k)
			}
		}
		if grew := KVRegrows.Load() - before; grew != 0 {
			t.Errorf("kvF16=%v: filling the %d planned rows grew the cache %d times", kvH, capHint, grew)
		}
	}
}

// TestCache_regrowReleaseWithoutLastLayerKV grows a cache past kvRegrowReleaseBytes with every layer appending, and with a last
// layer that stores no KV (a Gemma 4 KV-shared tail, a recurrent last layer: ManualPos, the caller advances). Both must hand the
// dropped capacity back through Hooks.ReleaseHostMemory.
func TestCache_regrowReleaseWithoutLastLayerKV(t *testing.T) {
	prev := activeHooksPtr.Load()
	t.Cleanup(func() { activeHooksPtr.Store(prev) })
	const layers, kvh, hd, rows = 2, 64, 128, 1400
	for _, lastSkips := range []bool{false, true} {
		released := 0
		h := defaultHooks
		h.ReleaseHostMemory = func() { released++ }
		SyncHooks(&h)
		var skip func(int) bool
		if lastSkips {
			skip = func(l int) bool { return l == layers-1 }
		}
		c := NewCache(layers, kvh, hd, 0, 0, skip)
		c.ManualPos = lastSkips
		k := make([]float32, kvh*hd)
		before := KVRegrows.Load()
		for range rows {
			for l := range layers {
				if skip == nil || !skip(l) {
					c.Append(l, k, k)
				}
			}
			if c.ManualPos {
				c.Advance()
			}
		}
		if KVRegrows.Load() == before {
			t.Fatalf("lastLayerSkips=%v: fixture never grew the cache", lastSkips)
		}
		if released == 0 {
			t.Errorf("lastLayerSkips=%v: %d MiB of regrown capacity was never released", lastSkips, c.RegrownBytes>>20)
		}
	}
}
