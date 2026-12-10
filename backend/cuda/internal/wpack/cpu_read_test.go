package wpack

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
)

// A CPU can run its int4 kernels on the words Pack lays out for the GPU: Permute moves a weight only within its block of
// eight columns, so the dot with an activation moved the same way is the same integer sum, group by group.
func TestPack_int4WordsReadByTheCPUWithAPermutedActivation(t *testing.T) {
	const rows, cols, group = 16, 256, 32
	rng := rand.New(rand.NewPCG(7, 11))
	f := make([]float32, rows*cols)
	for i := range f {
		f[i] = float32(rng.NormFloat64())
	}
	act := make([]float32, cols)
	for i := range act {
		act[i] = float32(rng.NormFloat64())
	}
	canon := linalg.QuantizeInt4(f, rows, cols, group)
	p, err := Pack(&canon)
	if err != nil {
		t.Fatal(err)
	}
	raw := make([]byte, 4*len(p.Wpk))
	for i, w := range p.Wpk {
		binary.LittleEndian.PutUint32(raw[4*i:], w)
	}
	packed, ok := linalg.WrapInt4(raw, p.Ws16, rows, cols, group, linalg.LayoutCanonical)
	if !ok {
		t.Fatal("WrapInt4 refused the canonical layout")
	}
	moved := make([]float32, cols)
	for i, v := range act {
		moved[i&^7+NibblePos(i&7)] = v
	}
	want, got, unmoved := make([]float32, rows), make([]float32, rows), make([]float32, rows)
	canon.MatmulBT(act, want, 1)
	packed.MatmulBT(moved, got, 1)
	packed.MatmulBT(act, unmoved, 1)
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("row %d: %v from the packed words, %v from the canonical weight", i, got[i], want[i])
		}
	}
	if slices.Equal(unmoved, want) {
		t.Fatal("the packed words give the same product with the activation unmoved: the test cannot see the permutation")
	}
}
