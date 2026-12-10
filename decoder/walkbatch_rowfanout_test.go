package decoder

import (
	"context"
	"math"
	"runtime"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

// TestWalkBatch_rowFanoutBitIdentical: the batched walk's row operations (norm, the projections' bias, the q/k norm, RoPE, the
// residual add, the head's norm) give the same bits with their rows fanned out over workers as on one goroutine. Each checkpoint's pass is long enough that every such operation crosses cpuengine.RowFanoutMinElems, and the cases
// between them hold every operation kind the fan-out touches.
//
// cpuengine.ActivationFanoutEnabled switches the row fan-out and the activation's together; the activation's own split is
// TestParallelElementwise_prefillThreshold's.
func TestWalkBatch_rowFanoutBitIdentical(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(4))
	seen := map[opKind]bool{}
	for _, dir := range []string{"llama-tiny", "glm-tiny-bias", "cohere-tiny", "phi3-tiny", "qwen3moe-tiny"} {
		t.Run(dir, func(t *testing.T) {
			m, err := Load("../testdata/"+dir, Options{})
			if err != nil {
				t.Fatalf("load ../testdata/%s: %v", dir, err)
			}
			defer m.Close()
			prog := m.program()
			arch := m.w.Arch
			// The narrowest fanned-out row is a norm's or a residual's: one hidden row.
			n := cpuengine.RowFanoutMinElems/arch.HiddenDim + 3
			ids := make([]int, n)
			for i := range ids {
				ids[i] = (i*37 + 11) % arch.VocabSize
			}
			run := func(fanout bool) []float32 {
				testgate.SetForTest(t, &cpuengine.ActivationFanoutEnabled, fanout)
				h, err := m.walkBatch(context.Background(), prog, m.embedN(ids), m.NewCache(n), false, 0, nil, nil)
				if err != nil {
					t.Fatal(err)
				}
				return slices.Clone(h)
			}
			want, got := run(false), run(true)
			if len(want) != n*arch.HiddenDim {
				t.Fatalf("the pass returned %d values, want %d rows of %d", len(want), n, arch.HiddenDim)
			}
			for i := range want {
				if math.Float32bits(want[i]) != math.Float32bits(got[i]) {
					t.Fatalf("row %d value %d: %v with the rows fanned out, %v on one goroutine", i/arch.HiddenDim, i%arch.HiddenDim, got[i], want[i])
				}
			}
			for _, ops := range prog.Layers {
				for i := range ops {
					seen[ops[i].Kind] = true
				}
			}
		})
	}
	for _, k := range []opKind{opNorm, opProjQKV, opQKNorm, opRope, opProjO, opResidual} {
		if !seen[k] {
			t.Errorf("no checkpoint above runs operation %v: its fanned-out rows are unchecked", k)
		}
	}
}
