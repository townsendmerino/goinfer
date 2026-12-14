//go:build darwin

package metal

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/cost"
)

// TestMetalResident_CostSpanGenerate verifies that Metal's ResidentRuntimeSubsystem.CostSpan populates both prefill
// and decode phases of a cost.Report during a normal production Generate call (no goinfer_testhooks tag required).
func TestMetalResident_CostSpanGenerate(t *testing.T) {
	m, err := decoder.Load(filepath.Join("../../testdata/llama-tiny"), decoder.Options{Backend: "metal", Quant: "int4"})
	if err != nil {
		t.Fatalf("load llama-tiny: %v", err)
	}
	defer m.Close()

	c := cost.New()
	ctx := cost.WithCounter(context.Background(), c)
	ch, g := m.Generate(ctx, []int{1, 2, 3, 4}, 3, decoder.SamplingParams{Temperature: 0})
	var got []int
	for tok := range ch {
		got = append(got, tok)
	}
	if err := g.Err(); err != nil {
		t.Fatalf("Generate: %v", err)
	}
	if len(got) != 3 {
		t.Fatalf("generated %d tokens, want 3", len(got))
	}
	rep := c.Report()
	if rep.Prefill == nil || rep.Prefill.Totals.Launches == 0 || rep.Prefill.WallNs <= 0 {
		t.Fatalf("expected non-empty Metal prefill cost phase, got %+v", rep.Prefill)
	}
	if rep.Decode == nil || rep.Decode.Totals.Launches == 0 || rep.Decode.WallNs <= 0 {
		t.Fatalf("expected non-empty Metal decode cost phase, got %+v", rep.Decode)
	}
	if rep.Decode.Totals.Submits == 0 || rep.Decode.Totals.Syncs == 0 {
		t.Fatalf("expected non-zero Metal submits/syncs in decode, got %+v", rep.Decode.Totals)
	}
	if _, unattr := rep.Decode.Ops["dispatch_other"]; unattr {
		t.Errorf("unattributed Metal dispatches in decode: %+v", rep.Decode.Ops["dispatch_other"])
	}
}
