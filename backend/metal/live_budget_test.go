//go:build darwin && goinfer_testhooks

package metal

import (
	"path/filepath"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// liveMachine makes the live reading what is free before anything is allocated, less drop once this process holds more on the GPU
// than it does now: a machine whose reading falls by the weights a build writes.
func liveMachine(t *testing.T, free, drop int64) {
	t.Helper()
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skip(err)
	}
	t.Cleanup(d.ReleaseObjects)
	prev, before := metalLiveAvailable, d.CurrentAllocatedSize()
	metalLiveAvailable = func() int64 {
		if d.CurrentAllocatedSize() > before {
			return free - drop
		}
		return free
	}
	t.Cleanup(func() { metalLiveAvailable = prev })
}

// TestCkptFits_liveMemoryCountsTheWeightsOnce: a load whose need, checkpoint and batched step fit what is free to the byte keeps its
// checkpoint, though the weights have left the live reading by the time the checkpoint is judged. One byte less keeps none, and the
// step it keeps does not change. Through decoder.Load, on each recurrent family's fixture.
func TestCkptFits_liveMemoryCountsTheWeightsOnce(t *testing.T) {
	requireMetal(t)
	for _, fx := range kv8aFixtures {
		t.Run(fx, func(t *testing.T) {
			load := func() (*metalResident, *decoder.Model) {
				m, err := decoder.Load(filepath.Join("../../testdata", fx), decoder.Options{Backend: "metal", Quant: "int4", ResidentContext: 4096})
				if err != nil {
					t.Fatal(err)
				}
				a, ok := m.ResidentForwardForTest().(*metalResident)
				if !ok {
					t.Fatalf("not resident: %s", m.ResidentDecline())
				}
				return a, m
			}
			a, m := load()
			slots := a.r.kvSlotCount()
			plan := a.r.ctxPlan()
			build := residentNeedBytes(m, plan) + metalRaisedTableBytes(m, plan, slots) + int64(slots-1)*metalSlotBytes(m, plan)
			ckpt, step := metalRecurrentSlotBytes(m), int64(0)
			if a.r.batch != nil {
				step = a.r.stepScratchBytes()
			}
			led, _ := a.r.d.Leaser().(*deviceLedger)
			u := led.Usage()
			weights := u.ByLine[mem.LineDense] + u.ByLine[mem.LineExperts]
			m.Close()
			if weights <= 0 || ckpt <= 0 {
				t.Fatalf("VOID: %d bytes of weights, %d of checkpoint", weights, ckpt)
			}
			for _, short := range []int64{0, 1} {
				liveMachine(t, build+ckpt+step-short, weights)
				a, m := load()
				if a.r.kvSlotCount() != slots || (a.r.batch != nil) != (step > 0) {
					t.Errorf("%d bytes short: %d slots, batched step %v; want %d and %v", short, a.r.kvSlotCount(), a.r.batch != nil, slots, step > 0)
				}
				if kept := a.RecurrentCheckpointBytes() > 0; kept != (short == 0) {
					t.Errorf("%d bytes short of the load and its checkpoint: kept %v (%s)", short, kept, a.r.ckptDeclined)
				}
				m.Close()
			}
		})
	}
}

// TestPrefillBlock_liveMemoryCountsTheWeightsOnce: once the weights have left the live reading, the block is sized without taking all
// of them off it again, and the pass it sizes still fits what is free.
func TestPrefillBlock_liveMemoryCountsTheWeightsOnce(t *testing.T) {
	_, r := mc3FixtureResident(t, 2, 2048)
	const weights, rest, left = int64(256 << 20), int64(64 << 20), int64(128 << 20)
	r.d.NewBufferBytesOn(mem.LineDense, int(weights)) // the weights of a larger model
	a := &metalResident{r: r, hidden: r.H, need: func() int64 { return weights + rest }}
	// What is free beside the model is left: the reading has fallen by the weights, and the rest is still to be written.
	prev := metalLiveAvailable
	defer func() { metalLiveAvailable = prev }()
	metalLiveAvailable = func() int64 { return rest + left }
	B := a.PrefillBlockRows()
	t.Logf("block %d rows, %d bytes of scratch, %d free beside the model", B, a.PrefillScratchBytes(B), left)
	if B <= prefillBlockRowsMin {
		t.Errorf("a block of %d rows, the minimum, with %d bytes free beside the model", B, left)
	}
	if got := a.PrefillScratchBytes(B); got > left {
		t.Errorf("a block of %d rows takes %d bytes, over the %d free beside the model", B, got, left)
	}
}
