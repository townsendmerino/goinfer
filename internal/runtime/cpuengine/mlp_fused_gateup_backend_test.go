package cpuengine

import (
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// countingQ4Backend takes M=1 int4 matmuls, as a staged GPU backend does, and counts the offers; it declines each one so the
// CPU still computes the result.
type countingQ4Backend struct{ offers int }

func (b *countingQ4Backend) MatmulBT(a, w, dst []float32, M, K, N int) {
	linalg.MatmulBT(a, w, dst, M, K, N)
}

func (b *countingQ4Backend) MatmulW4A8(a []float32, bQ4 []byte, bScales16 []uint16, group int, dst []float32, M, K, N int) bool {
	if M == 1 {
		b.offers++
	}
	return false
}

// TestGatedMLPAct_fusedGateUpLeavesInt4ToTheBackend runs an int4 SiLU MLP with the fused gate+up hook on. A backend that
// takes int4 matmuls must be offered gate, up and down, as with the hook off; a CPU backend must still run the fused kernel
// (its fan-out workspaces are taken) and give the same output on every call, so CPU-only decode is unchanged.
func TestGatedMLPAct_fusedGateUpLeavesInt4ToTheBackend(t *testing.T) {
	const hidden, inter, group = 64, 128, 32
	rng := rand.New(rand.NewPCG(1, 2))
	f32 := func(n int) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = rng.Float32() - 0.5
		}
		return s
	}
	a := &darch.Architecture{NumLayers: 1, NumHeads: 2, NumKVHeads: 2, HeadDim: 32, HiddenDim: hidden, IntermediateDim: inter,
		VocabSize: 8, NormEps: 1e-6, Act: darch.ActSiLU}
	lw := &darch.LayerWeights{
		GateProj: linalg.QuantizeInt4(f32(inter*hidden), inter, hidden, group),
		UpProj:   linalg.QuantizeInt4(f32(inter*hidden), inter, hidden, group),
		DownProj: linalg.QuantizeInt4(f32(hidden*inter), hidden, inter, group),
	}
	if lw.GateProj.Int4Layout() != "canonical" {
		t.Fatalf("fixture: layout %q, want canonical (the fused kernel's)", lw.GateProj.Int4Layout())
	}
	prev := activeHooksPtr.Load()
	t.Cleanup(func() { activeHooksPtr.Store(prev) })
	h := f32(hidden)
	for _, fused := range []bool{false, true} {
		hk := defaultHooks
		hk.CPUFusedGateUp, hk.W4A8BatchEnabled = fused, false
		SyncHooks(&hk)
		be := &countingQ4Backend{}
		if err := GatedMLPAct(h, make([]float32, hidden), lw, darch.ActSiLU, be, NewDecodeScratch(a, nil), nil); err != nil {
			t.Fatal(err)
		}
		if be.offers != 3 {
			t.Errorf("CPUFusedGateUp=%v: the int4 backend was offered %d of the 3 projections", fused, be.offers)
		}
	}

	hk := defaultHooks
	hk.CPUFusedGateUp = true
	SyncHooks(&hk)
	scr := NewDecodeScratch(a, nil)
	first := make([]float32, hidden)
	if err := GatedMLPAct(h, first, lw, darch.ActSiLU, testCPUBackend{}, scr, nil); err != nil {
		t.Fatal(err)
	}
	if len(scr.fusedPair.ws) == 0 {
		t.Fatal("a CPU backend no longer takes the fused gate+up kernel")
	}
	again := make([]float32, hidden)
	if err := GatedMLPAct(h, again, lw, darch.ActSiLU, testCPUBackend{}, NewDecodeScratch(a, nil), nil); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(first, again) {
		t.Error("the CPU fused path is not deterministic across scratches")
	}
}
