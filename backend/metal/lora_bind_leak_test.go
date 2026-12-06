//go:build darwin && goinfer_testhooks

package metal

import (
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// TestSetAdapter_partialBindErrorReleasesBuffers pins C-04 (docs/audit-metal-2026-09-12.md): a failed SetAdapter must release
// the device buffers (A/B plus their uniform buffers) of every layer it already converted. They are referenced by nothing
// (r.loraLayers/r.loraCached are not set on an error return), so a leak lasts until Close, and every failed bind added to it.
//
// llama-tiny (4 layers) lets layer 0 convert cleanly before layer 1's invalid rank fails the bind, so the partial-progress
// path runs rather than a failure on the first projection.
func TestSetAdapter_partialBindErrorReleasesBuffers(t *testing.T) {
	const ckpt = "../../testdata/llama-tiny"
	const hidden = 64 // testdata/llama-tiny's hidden_size

	m, err := decoder.Load(ckpt, decoder.Options{Backend: "metal", Quant: "int4"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	rf := m.ResidentForwardForTest()
	if rf == nil {
		t.Fatalf("llama-tiny did not go resident: decline=%s", m.ResidentDecline())
	}
	ra := decoder.SubsystemsOf(rf).Runtime
	ok := ra.AdapterAvailable()
	if !ok {
		t.Fatalf("metal resident runner does not implement decoder.ResidentRuntimeSubsystem")
	}
	mr, ok := rf.(*metalResident)
	if !ok {
		t.Fatalf("resident runner is %T, not *metalResident", rf)
	}
	nL := mr.r.nL
	if nL < 2 {
		t.Fatalf("llama-tiny has %d layers, need >= 2 to exercise a PARTIAL bind", nL)
	}

	before, beforeObjs := mr.r.d.LedgerLen()

	layers := make([]decoder.ResidentAdapterLayer, nL)
	layers[0].Q = &decoder.ResidentAdapterProj{
		A: make([]float32, 4*hidden), B: make([]float32, hidden*4), R: 4, In: hidden, Out: hidden, Scale: 1,
	}
	layers[1].Q = &decoder.ResidentAdapterProj{
		A: make([]float32, hidden), B: make([]float32, hidden), R: 0, In: hidden, Out: hidden, Scale: 1, // R<=0: conv refuses
	}

	if err := ra.SetAdapter(layers); err == nil {
		t.Fatal("SetAdapter accepted an invalid rank on layer 1 — test setup is wrong")
	}

	after, afterObjs := mr.r.d.LedgerLen()
	if after != before || afterObjs != beforeObjs {
		t.Errorf("device ledger grew across a failed SetAdapter: before=(%d,%d) after=(%d,%d) — "+
			"layer 0's converted A/B/uniform buffers leaked (C-04)", before, beforeObjs, after, afterObjs)
	}

	// The resident must still be usable after a rejected bind — no adapter, but not broken.
	if err := ra.SetAdapter(nil); err != nil {
		t.Errorf("SetAdapter(nil) after a failed bind: %v", err)
	}
}

func TestSetAdapter_clearsPreviousOnError(t *testing.T) {
	r := &resident{
		nL:         2,
		loraLayers: make([]residLoRALayer, 2),
	}
	err := r.SetAdapter(make([]decoder.ResidentAdapterLayer, 1))
	if err == nil {
		t.Fatal("expected error for mismatched layer count")
	}
	if r.loraLayers != nil {
		t.Fatalf("SetAdapter error left previous loraLayers bound (len=%d)", len(r.loraLayers))
	}
}
