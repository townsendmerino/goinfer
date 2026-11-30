package decoder

import (
	"math"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/normact"
)

func TestResolveArchitecture_unknownModelType(t *testing.T) {
	// The model_type lookup runs before any other check, so a config naming nothing else reaches it.
	_, _, err := resolveArchitecture(&Config{ModelType: "mamba"}) // not a registered decoder family
	if err == nil {
		t.Fatal("expected error for unknown model_type")
	}
	if !strings.Contains(err.Error(), "unsupported model_type") || !strings.Contains(err.Error(), "mamba") {
		t.Errorf("error = %q, want it to name the unsupported model_type", err)
	}
}

func TestSilu(t *testing.T) {
	sigmoid := func(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
	for _, x := range []float32{-4, -1, -0.3, 0, 0.7, 2, 5} {
		want := float64(x) * sigmoid(float64(x))
		if d := math.Abs(float64(normact.SiLU(x)) - want); d > 1e-6 {
			t.Errorf("silu(%v) = %v, want %v (Δ%v)", x, normact.SiLU(x), want, d)
		}
	}
	if normact.SiLU(0) != 0 {
		t.Errorf("silu(0) = %v, want 0", normact.SiLU(0))
	}
}

// TestRMSNorm_addOne checks the (1+w) vs w branch: with weight=0, addOne scales
// by 1 (identity up to normalization) while !addOne scales by 0 (zeroes out).
func TestRMSNorm_addOne(t *testing.T) {
	mk := func() []float32 { return []float32{1, 2, 3, 4} }
	w := []float32{0, 0, 0, 0}

	withOne := mk()
	normact.RMS(withOne, w, 1, 4, 1e-6, true)
	var ss float64
	for _, v := range withOne {
		ss += float64(v) * float64(v)
	}
	if ss == 0 {
		t.Error("addOne=true zeroed the row; expected normalized values")
	}

	without := mk()
	normact.RMS(without, w, 1, 4, 1e-6, false)
	for i, v := range without {
		if v != 0 {
			t.Errorf("addOne=false with weight 0: out[%d]=%v, want 0", i, v)
		}
	}
}
