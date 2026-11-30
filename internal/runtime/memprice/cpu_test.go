package memprice

import (
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// TestKvBytesForCtx_skipsRecurrentLayers is the end-to-end combination: a DeltaNet-hybrid-shaped architecture (half the
// layers linear, holding no KV) must price only the real attention layers.
func TestKvBytesForCtx_skipsRecurrentLayers(t *testing.T) {
	a := &darch.Architecture{
		NumLayers: 8, NumKVHeads: 8, HeadDim: 128,
		LayerIsLinear: func(i int) bool { return i%2 == 0 }, // layers 0,2,4,6 linear; 1,3,5,7 ordinary
	}
	const dim = 8 * 128
	const ctx = 1000
	perLayerAtCtx := int64(2 * 4 /* f32 */ * dim * ctx) // ×2 for K+V
	want := perLayerAtCtx * 4                           // 4 real attention layers, not 8
	if got := CPUKVBytesForCtx(a, ctx, false, false); got != want {
		t.Errorf("CPUKVBytesForCtx = %d, want %d (4 real attention layers, not the flat formula's 8)", got, want)
	}
}

// TestKvBytesForCtx_nilOrEmptyProceedsUnknown: an unresolved architecture or a non-positive ctx prices at zero rather
// than panicking or guessing (the guard's "every unknown proceeds" discipline).
func TestKvBytesForCtx_nilOrEmptyProceedsUnknown(t *testing.T) {
	if got := CPUKVBytesForCtx(nil, 1000, false, false); got != 0 {
		t.Errorf("CPUKVBytesForCtx(nil arch) = %d, want 0", got)
	}
	if got := CPUKVBytesForCtx(&darch.Architecture{NumLayers: 8, NumKVHeads: 8, HeadDim: 128}, 0, false, false); got != 0 {
		t.Errorf("CPUKVBytesForCtx(ctx=0) = %d, want 0", got)
	}
}
