package qwen4

import (
	"math"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

func TestFillRoPECosSinAt_scalarAndMRoPE(t *testing.T) {
	invFreq := make([]float64, 8)
	for i := range invFreq {
		invFreq[i] = 1.0 / math.Pow(10000.0, float64(2*i)/16.0)
	}
	section := []int{4, 2, 2}
	mropePos := [][3]int{
		{0, 0, 0},
		{1, 1, 1},
		{2, 2, 3},
		{2, 3, 2},
		{2, 3, 3},
	}
	delta := rope.MRoPEDelta(mropePos, len(mropePos)) // max(3)+1 - 5 = -1

	// 1. mropePos == nil is bit-identical to fillRoPECosSin.
	c1, s1 := make([]float32, 8), make([]float32, 8)
	c2, s2 := make([]float32, 8), make([]float32, 8)
	fillRoPECosSin(c1, s1, 7, invFreq)
	fillRoPECosSinAt(c2, s2, 7, invFreq, section, nil, 0, true)
	for i := range c1 {
		if c1[i] != c2[i] || s1[i] != s2[i] {
			t.Fatalf("nil mropePos mismatch at %d: (%v,%v) vs (%v,%v)", i, c1[i], s1[i], c2[i], s2[i])
		}
	}

	// 2. 3D m-RoPE matches rope.ApplyMRoPE(..., interleaved=true) and diverges from scalar RoPE.
	const headDim = 32
	base := make([]float32, headDim)
	for i := range base {
		base[i] = float32(i+1) * 0.125
	}
	got := append([]float32(nil), base...)
	fillRoPECosSinAt(c2, s2, 2, invFreq, section, mropePos, delta, true)
	applyPartialRoPEPrecomp(got, c2, s2, len(invFreq))

	want := append([]float32(nil), base...)
	rope.ApplyMRoPE(want, 1, headDim, mropePos[2], section, invFreq, 1.0, true)

	scalar := append([]float32(nil), base...)
	fillRoPECosSin(c1, s1, 2, invFreq)
	applyPartialRoPEPrecomp(scalar, c1, s1, len(invFreq))

	var maxDiff, scalarDiff float64
	for i := range got {
		if d := math.Abs(float64(got[i] - want[i])); d > maxDiff {
			maxDiff = d
		}
		if d := math.Abs(float64(got[i] - scalar[i])); d > scalarDiff {
			scalarDiff = d
		}
	}
	if maxDiff > 1e-6 {
		t.Fatalf("3D m-RoPE max diff vs rope.ApplyMRoPE = %g, want <= 1e-6", maxDiff)
	}
	if scalarDiff < 1e-3 {
		t.Fatalf("3D m-RoPE did not diverge from scalar RoPE (diff %g)", scalarDiff)
	}

	// 3. Decode positions >= len(mropePos) apply seqPos + mropeDelta.
	const decodePos = 6
	fillRoPECosSin(c1, s1, decodePos+delta, invFreq)
	fillRoPECosSinAt(c2, s2, decodePos, invFreq, section, mropePos, delta, true)
	for i := range c1 {
		if c1[i] != c2[i] || s1[i] != s2[i] {
			t.Fatalf("decode delta mismatch at %d: (%v,%v) vs (%v,%v)", i, c1[i], s1[i], c2[i], s2[i])
		}
	}
}
