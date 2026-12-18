//go:build darwin

package metal

import (
	"context"
	"testing"
)

// TestSteelHeadDim_kernelTheBatchedPassRuns: PrefillLast at each head dim the steel kernel is built at launches that head dim's
// own instance on every layer, and nothing else; at 80, built but not admitted, it launches attention_prefill_fused. An admitted
// head dim that steelFor or steelName maps to another instance goes red here, as does one that is not admitted.
func TestSteelHeadDim_kernelTheBatchedPassRuns(t *testing.T) {
	for _, c := range []struct {
		hd     int
		kernel string
	}{
		{64, "attention_prefill_steel_hd64"},
		{80, "attention_prefill_fused"},
		{96, "attention_prefill_steel_hd96"},
		{128, "attention_prefill_steel"},
	} {
		t.Run(c.kernel, func(t *testing.T) {
			prev := mc3FixtureWriter
			defer func() { mc3FixtureWriter = prev }()
			mc3FixtureWriter = func(t *testing.T, maxPositions int) string { return writeMC3FixtureGeom(t, maxPositions, 4, 4, c.hd) }
			_, r := mc3FixtureResident(t, 2, 512)
			if g := r.layers[0].geom; g.hd != c.hd {
				t.Fatalf("fixture head dim %d, want %d", g.hd, c.hd)
			}
			embs := make([][]float32, 100)
			for i := range embs {
				embs[i] = mc3Emb(r, i*7+3)
			}
			prefillAttnRanForTest = map[string]int{}
			defer func() { prefillAttnRanForTest = nil }()
			a := &metalResident{r: r, hidden: r.H}
			if _, err := a.PrefillLast(context.Background(), embs, 0); err != nil {
				t.Fatalf("PrefillLast: %v", err)
			}
			if len(prefillAttnRanForTest) != 1 || prefillAttnRanForTest[c.kernel] != r.nL {
				t.Errorf("head dim %d: attention launches %v, want %s once on each of %d layers", c.hd, prefillAttnRanForTest, c.kernel, r.nL)
			}
			want := map[int]Pipeline{64: r.pf.pAttnSteel64, 96: r.pf.pAttnSteel96, 128: r.pf.pAttnSteel}
			if p, ok := want[c.hd]; ok && (p == (Pipeline{}) || r.pf.steelFor(c.hd) != p) {
				t.Errorf("head dim %d: steelFor does not return its own pipeline", c.hd)
			}
		})
	}
}
