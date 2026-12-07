//go:build goinfer_testhooks

package decoder

import (
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/internal/runtime/blockdraft"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// TestDraftBlockCPUForTest_runsTheTrunk drives the seam a GPU backend's drafter parity gate calls
// (backend/cuda's TestResidentDrafter_blockParity) on both drafter kinds, and requires the block it returns to be
// bit-identical to the trunk's own DraftBlock on the CPU backend.
func TestDraftBlockCPUForTest_runsTheTrunk(t *testing.T) {
	const h, nH, nKV, hd, inter, ctxLen, block = 32, 2, 1, 16, 48, 5, 4
	rng := rand.New(rand.NewPCG(3, 4))
	rnd := func(n int) []float32 {
		f := make([]float32, n)
		for i := range f {
			f[i] = 0.08 * float32(rng.NormFloat64())
		}
		return f
	}
	mk := func(rows, cols int) linalg.WeightMat { return linalg.WrapF32(rnd(rows*cols), rows, cols) }
	ones := func(n int) []float32 { return slices.Repeat([]float32{1}, n) }
	trunk := blockdraft.NewTestBlockTrunk(h, nH, nKV, hd, inter, 1e-6, rope.ComputeInvFreq(1e6, hd, nil),
		mk(h, 2*h), ones(h), ones(h),
		func() (linalg.WeightMat, linalg.WeightMat, linalg.WeightMat, linalg.WeightMat, linalg.WeightMat, linalg.WeightMat, linalg.WeightMat, []float32, []float32, []float32, []float32) {
			return mk(nH*hd, h), mk(nKV*hd, h), mk(nKV*hd, h), mk(h, nH*hd), mk(inter, h), mk(inter, h), mk(h, inter), ones(hd), ones(hd), ones(h), ones(h)
		}, 2)
	rows := func(n int) [][]float32 {
		out := make([][]float32, n)
		for i := range out {
			out[i] = rnd(h)
		}
		return out
	}
	fused, blockIn := rows(ctxLen), rows(block)
	want, err := trunk.DraftBlock(&cpuBackend{}, fused, blockIn)
	if err != nil {
		t.Fatal(err)
	}
	for name, d := range map[string]BlockDrafterWeights{
		"dflash": &DFlashDrafter{DFlash: &blockdraft.DFlash{BlockTrunk: *trunk}},
		"dspark": &DSparkDrafter{BlockTrunk: *trunk},
	} {
		got, err := DraftBlockCPUForTest(d, fused, blockIn)
		if err != nil {
			t.Errorf("%s: DraftBlockCPUForTest: %v", name, err)
			continue
		}
		if len(got) != len(want) {
			t.Errorf("%s: %d rows, want %d", name, len(got), len(want))
			continue
		}
		for i := range want {
			if !slices.Equal(got[i], want[i]) {
				t.Errorf("%s: row %d differs from the trunk's own DraftBlock", name, i)
			}
		}
	}
}
