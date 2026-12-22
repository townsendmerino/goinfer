package cpuengine

import (
	"math"
	"math/rand/v2"
	"runtime"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

func TestDecodeScratch_pCoreWorkersAndOverride(t *testing.T) {
	defer linalg.SetParallelWidth(0)
	arch := &darch.Architecture{
		HiddenDim:       64,
		IntermediateDim: 128,
		NumHeads:        4,
		NumKVHeads:      2,
		HeadDim:         16,
		VocabSize:       64,
		NumLayers:       1,
	}
	linalg.SetParallelWidth(0)
	scr := NewDecodeScratch(arch, nil)
	if runtime.GOOS == "darwin" && runtime.GOARCH == "arm64" {
		if got := decodeMatmulWorkers(); got <= 0 || got > runtime.NumCPU() {
			t.Fatalf("darwin/arm64 decodeMatmulWorkers() = %d, NumCPU = %d", got, runtime.NumCPU())
		}
	} else if got := decodeMatmulWorkers(); got != 0 {
		t.Fatalf("%s/%s decodeMatmulWorkers() = %d, want 0", runtime.GOOS, runtime.GOARCH, got)
	}

	// Setting a process-wide SetParallelWidth override clears the per-Workspace cap on syncDecodeWorkers,
	// and clearing the override restores it.
	linalg.SetParallelWidth(2)
	scr.syncDecodeWorkers()
	linalg.SetParallelWidth(0)
	scr.syncDecodeWorkers()
}

func TestW4A8FusedOps_row4AndWalkBatchBitIdentical(t *testing.T) {
	const (
		K     = 64
		qDim  = 64
		kvDim = 32
		inter = 128
		M     = 5
		group = 32
	)
	rng := rand.New(rand.NewPCG(0x51ce5, 0x231))
	makeInt4 := func(t *testing.T, rows int, repackedOnly bool) linalg.WeightMat {
		t.Helper()
		w := make([]float32, rows*K)
		for i := range w {
			w[i] = float32(rng.NormFloat64()) * 0.25
		}
		wm := linalg.QuantizeInt4(w, rows, K, group)
		if !repackedOnly {
			return wm
		}
		q4, q4s, _, _ := wm.Int4F16()
		rep, ok := linalg.RepackInt4InPlace(q4, q4s, rows, K, group, linalg.LayoutRow4)
		if !ok {
			t.Skip("LayoutRow4 repack unavailable on this CPU")
		}
		return rep
	}

	for _, repackedOnly := range []bool{false, true} {
		name := "canonical"
		if repackedOnly {
			name = "row4-only"
		}
		t.Run(name, func(t *testing.T) {
			lw := &darch.LayerWeights{
				QProj:    makeInt4(t, qDim, repackedOnly),
				KProj:    makeInt4(t, kvDim, repackedOnly),
				VProj:    makeInt4(t, kvDim, repackedOnly),
				GateProj: makeInt4(t, inter, repackedOnly),
				UpProj:   makeInt4(t, inter, repackedOnly),
				DownProj: makeInt4(t, K, repackedOnly),
			}
			var ops3 [3]linalg.BatchOp
			qA, kA, vA := make([]float32, M*qDim), make([]float32, M*kvDim), make([]float32, M*kvDim)
			qB, kB, vB := make([]float32, M*qDim), make([]float32, M*kvDim), make([]float32, M*kvDim)
			if g, ag, ok := W4A8FusedOps(ops3[:], []*linalg.WeightMat{&lw.QProj, &lw.KProj, &lw.VProj}, [][]float32{qA, kA, vA}); !ok || g != group || ag != 0 {
				t.Fatalf("W4A8FusedOps(%s) = (%d, %d, %v), want (%d, 0, true)", name, g, ag, ok, group)
			}

			x := make([]float32, M*K)
			for i := range x {
				x[i] = float32(rng.NormFloat64())
			}

			prev := activeHooksPtr.Load()
			t.Cleanup(func() { activeHooksPtr.Store(prev) })

			hkOn := defaultHooks
			hkOn.W4A8BatchEnabled = true
			SyncHooks(&hkOn)
			var wsOn linalg.Workspace
			var hqOn W4A8Act
			walkBatchProjQKV(testCPUBackend{}, &wsOn, &hqOn, &ops3, lw, x, qA, kA, vA, M, qDim, kvDim, projParams{})

			hkOff := defaultHooks
			hkOff.W4A8BatchEnabled = false
			SyncHooks(&hkOff)
			var wsOff linalg.Workspace
			var hqOff W4A8Act
			walkBatchProjQKV(testCPUBackend{}, &wsOff, &hqOff, &ops3, lw, x, qB, kB, vB, M, qDim, kvDim, projParams{})

			for idx := range qA {
				if math.Float32bits(qA[idx]) != math.Float32bits(qB[idx]) {
					t.Fatalf("Q[%d]: fused %v != per-op %v", idx, qA[idx], qB[idx])
				}
			}
			for idx := range kA {
				if math.Float32bits(kA[idx]) != math.Float32bits(kB[idx]) {
					t.Fatalf("K[%d]: fused %v != per-op %v", idx, kA[idx], kB[idx])
				}
				if math.Float32bits(vA[idx]) != math.Float32bits(vB[idx]) {
					t.Fatalf("V[%d]: fused %v != per-op %v", idx, vA[idx], vB[idx])
				}
			}

			eng := &Engine{
				W:  &darch.Weights{Arch: &darch.Architecture{HiddenDim: K, IntermediateDim: inter}},
				Be: testCPUBackend{},
			}
			ffn := ffnParams{Form: ffnGated, Act: darch.ActSiLU}
			outA, outB := make([]float32, M*K), make([]float32, M*K)
			gateA, upA := make([]float32, M*inter), make([]float32, M*inter)
			gateB, upB := make([]float32, M*inter), make([]float32, M*inter)
			var guOps [2]linalg.BatchOp

			SyncHooks(&hkOn)
			if err := eng.ffnBatch(&ffn, x, outA, regA, lw, M, &wsOn, &hqOn, gateA, upA, &guOps, &PrefillPassScratch{}); err != nil {
				t.Fatalf("ffnBatch fused: %v", err)
			}
			SyncHooks(&hkOff)
			if err := eng.ffnBatch(&ffn, x, outB, regA, lw, M, &wsOff, &hqOff, gateB, upB, &guOps, &PrefillPassScratch{}); err != nil {
				t.Fatalf("ffnBatch per-op: %v", err)
			}
			for idx := range outA {
				if math.Float32bits(outA[idx]) != math.Float32bits(outB[idx]) {
					t.Fatalf("FFN out[%d]: fused %v != per-op %v", idx, outA[idx], outB[idx])
				}
			}
		})
	}
}
