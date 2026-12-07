package decoder

import (
	"bytes"
	"math"
	"slices"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
)

// testWeights builds a deterministic [rows*cols] f32 matrix with per-group range
// asymmetry and a few outliers, so int4 rounding is actually exercised.
func testWeights(rows, cols int) []float32 {
	w := make([]float32, rows*cols)
	for i := range w {
		v := math.Sin(float64(i)*0.7) * float64(1+i%5)
		if i%37 == 0 {
			v *= 6 // outliers → widen the per-group range
		}
		w[i] = float32(v)
	}
	return w
}

// TestFakeQuantOffBitIdentical proves the load-time hook is a strict no-op when
// GOINFER_FAKEQUANT is unset (the default): the int4 quantizeWM path is byte-for-byte
// identical to aikit's QuantizeInt4, so every existing int4 consumer is unaffected by the
// diagnostic's presence in the binary.
func TestFakeQuantOffBitIdentical(t *testing.T) {
	if fakeQuantScheme != "" {
		t.Skip("GOINFER_FAKEQUANT is set; the off-path identity check only holds when unset")
	}
	const rows, cols = 4, 64
	w := testWeights(rows, cols)

	got := quantizeWM(linalg.WrapF32(slices.Clone(w), rows, cols), quantInt4)
	want := linalg.QuantizeInt4(slices.Clone(w), rows, cols, int4GroupSize)

	gq, gs, gg, gok := Int4F32(&got)
	wq, ws, wg, wok := Int4F32(&want)
	if !gok || !wok {
		t.Fatalf("expected int4 resident (got ok=%v want ok=%v)", gok, wok)
	}
	if gg != wg {
		t.Fatalf("group size mismatch: %d vs %d", gg, wg)
	}
	if !bytes.Equal(gq, wq) {
		t.Fatal("packed nibbles differ — default int4 path is NOT bit-identical with the hook present")
	}
	for i := range ws {
		if gs[i] != ws[i] {
			t.Fatalf("scale mismatch at group %d: %g vs %g", i, gs[i], ws[i])
		}
	}
}
