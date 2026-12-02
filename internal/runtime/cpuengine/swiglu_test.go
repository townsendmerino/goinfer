package cpuengine

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/normact"
)

// TestSwiglu_isSiLUTimesUp: Swiglu is normact.SiLU(gate) * up bit for bit at the decode sizes, at a fan-out shard's odd length, and with
// zeros, huge values and infinities among the gates.
func TestSwiglu_isSiLUTimesUp(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 12))
	for _, n := range []int{0, 1, 3, 4, 5, 811, 1494, 4864, 8960} {
		for _, scale := range []float64{0.01, 2, 50, 2000} {
			gate, up := make([]float32, n), make([]float32, n)
			for i := range gate {
				gate[i], up[i] = float32(r.NormFloat64()*scale), float32(r.NormFloat64())
			}
			for i, v := range []float32{0, float32(math.Inf(1)), float32(math.Inf(-1)), -1e30} {
				if at := 7*i + 2; at < n {
					gate[at] = v
				}
			}
			want := slices.Clone(gate)
			for i := range want {
				want[i] = normact.SiLU(want[i]) * up[i]
			}
			Swiglu(gate, up)
			for i := range want {
				if math.Float32bits(gate[i]) != math.Float32bits(want[i]) && !(gate[i] != gate[i] && want[i] != want[i]) {
					t.Fatalf("n=%d scale=%g i=%d: got %v, want %v", n, scale, i, gate[i], want[i])
				}
			}
		}
	}
}
