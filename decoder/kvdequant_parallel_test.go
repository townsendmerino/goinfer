package decoder

import (
	"math"
	"math/rand"
	"os"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
)

// Audit R-15: the int8-KV widen is split by rows across goroutines. It is elementwise, so the split must change no bit; these tests say so on random shapes and on whole
// decodes.

// TestKVI8_parallelWidenBitIdenticalOnWholeDecodes decodes real tiny checkpoints with int8 KV, once with the widen forced serial and once with the fan-out forced on
// even at these sizes (threshold 1), and requires every logit of every step to match. cohere2-tiny and gemma2-tiny put int8 RINGS on the same path; the others
// are global-only.
func TestKVI8_parallelWidenBitIdenticalOnWholeDecodes(t *testing.T) {
	origMin, origPar := cpuengine.KVDequantMinFloats, cpuengine.KVDequantParallel
	t.Cleanup(func() { cpuengine.KVDequantMinFloats, cpuengine.KVDequantParallel = origMin, origPar })
	for _, fx := range []string{"cohere2-tiny", "gemma2-tiny", "llama-tiny"} {
		t.Run(fx, func(t *testing.T) {
			dir := "../testdata/" + fx
			if _, err := os.Stat(dir); err != nil {
				t.Skipf("no fixture %s", dir)
			}
			m, err := Load(dir, Options{Backend: "cpu", KVQuant: "i8"})
			if err != nil {
				t.Fatalf("load: %v", err)
			}
			defer m.Close()
			const N = 40
			toks := make([]int, N)
			rng := rand.New(rand.NewSource(8))
			for i := range toks {
				toks[i] = 1 + rng.Intn(m.w.Arch.VocabSize-1)
			}
			run := func(par bool) [][]float32 {
				cpuengine.KVDequantParallel = par
				cpuengine.KVDequantMinFloats = 1
				cache := m.NewCache(N + 2)
				if cache.c.Quant != kvI8 {
					t.Fatalf("the cache is not int8: this test would not touch the widen")
				}
				var all [][]float32
				for i, tok := range toks {
					lg, err := m.forward(tok, cache)
					if err != nil {
						t.Fatalf("par=%v step %d: %v", par, i, err)
					}
					all = append(all, slices.Clone(lg))
				}
				return all
			}
			ref := run(false)
			before := cpuengine.KVDequantFanouts.Load()
			got := run(true)
			if cpuengine.KVDequantFanouts.Load() == before {
				t.Fatal("the parallel run never forked: nothing was proved")
			}
			for i := range ref {
				for j := range ref[i] {
					if math.Float32bits(ref[i][j]) != math.Float32bits(got[i][j]) {
						t.Fatalf("step %d logit %d: parallel %v != serial %v", i, j, got[i][j], ref[i][j])
					}
				}
			}
		})
	}
}
