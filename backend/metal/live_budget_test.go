//go:build darwin && goinfer_testhooks

package metal

import (
	"path/filepath"
	"runtime"
	"testing"
	"time"
	"unsafe"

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
// slots and the step it keeps do not change. Through decoder.Load, on each recurrent family's fixture.
func TestCkptFits_liveMemoryCountsTheWeightsOnce(t *testing.T) {
	requireMetal(t)
	for _, fx := range kv8aFixtures {
		t.Run(fx, func(t *testing.T) {
			load := func() (*metalResident, *decoder.Model) {
				m, err := decoder.Load(filepath.Join("../../testdata", fx), decoder.Options{Backend: "metal", Quant: "int4", ResidentContext: 4096, ResidentKVSlots: 2,
					ResidentMoEStep: true, ResidentRecurrentStep: true})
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
			if weights <= 0 || ckpt <= 0 || step <= 0 || slots != 2 {
				t.Fatalf("VOID: %d bytes of weights, %d of checkpoint, %d of step, %d slots", weights, ckpt, step, slots)
			}
			free, unwritten := build+ckpt+step, residentKVBytes(m, plan)+metalSlotBytes(m, plan)
			for _, c := range []struct {
				name       string
				free, drop int64
				keeps      bool
			}{
				{"fits to the byte", free, weights, true},
				{"one byte short", free - 1, weights, false},
				{"something else took the memory during the load", free, free - (unwritten + ckpt + step - 1), false},
			} {
				liveMachine(t, c.free, c.drop)
				a, m := load()
				if a.r.kvSlotCount() != slots || (a.r.batch != nil) != (step > 0) {
					t.Errorf("%s: %d slots, batched step %v; want %d and %v", c.name, a.r.kvSlotCount(), a.r.batch != nil, slots, step > 0)
				}
				if kept := a.RecurrentCheckpointBytes() > 0; kept != c.keeps {
					t.Errorf("%s: kept %v (%s)", c.name, kept, a.r.ckptDeclined)
				}
				m.Close()
			}
		})
	}
}

// blockOnMachine is a resident whose weights a larger model would hold, on a machine with left free beside it: the live reading has
// fallen by dropped of its weights, and rest of its need is still to be written.
func blockOnMachine(t *testing.T, weights, rest, left, dropped int64) *metalResident {
	_, r := mc3FixtureResident(t, 2, 2048)
	r.d.NewBufferBytesOn(mem.LineDense, int(weights-r.credit.written)) // beside the fixture's own
	r.credit = newLiveCredit(r, 0)
	r.credit.built = r.credit.built.Add(-time.Minute)
	prev := metalLiveAvailable
	t.Cleanup(func() { metalLiveAvailable = prev })
	metalLiveAvailable = func() int64 { return weights + rest + left - dropped }
	return &metalResident{r: r, hidden: r.H, need: func() int64 { return weights + rest }}
}

// TestPrefillBlock_liveMemoryCountsTheWeightsOnce: once the weights have left the live reading, the block is sized without taking all
// of them off it again, and the pass still fits what is free beside the model however much of them the reading has fallen by, from
// half (inactive pages) to all.
func TestPrefillBlock_liveMemoryCountsTheWeightsOnce(t *testing.T) {
	const weights = int64(256 << 20)
	for _, c := range []struct{ rest, left int64 }{
		{64 << 20, 160 << 20}, // all of the weights credited would pass left
		{1 << 20, 400 << 20},  // half of them credited would pass half of what is free
	} {
		for _, dropped := range []int64{weights, weights * 3 / 4, weights / 2} {
			a := blockOnMachine(t, weights, c.rest, c.left, dropped)
			B := a.PrefillBlockRows()
			got, live := a.PrefillScratchBytes(B), metalLiveAvailable()
			t.Logf("%d free beside the model, %d of its weights gone from the reading: block %d rows, %d bytes", c.left, dropped, B, got)
			if B <= prefillBlockRowsMin {
				t.Errorf("%d gone: a block of %d rows, the minimum, with %d bytes free beside the model", dropped, B, c.left)
			}
			if uncredited := live - weights - c.rest; got > c.left || got > max(live/2, uncredited) {
				t.Errorf("%d gone: a block of %d rows takes %d bytes, over the %d free beside the model or half of the %d read", dropped, B, got, c.left, live)
			}
		}
	}
}

// TestPrefillBlock_noCreditYet: a reading that can predate the build excludes none of the weights, so the block keeps the size it has
// without credit. The fixed share of RAM never takes credit.
func TestPrefillBlock_noCreditYet(t *testing.T) {
	const weights, rest, left = int64(256 << 20), int64(64 << 20), int64(192 << 20)
	a := blockOnMachine(t, weights, rest, left, weights)
	defer func(c int64) { metalMemoryCeilingForTest = c }(metalMemoryCeilingForTest)
	metalMemoryCeilingForTest = weights + rest + 1<<20
	if B := a.PrefillBlockRows(); B != prefillBlockRowsMin {
		t.Errorf("the fixed share leaves 1 MiB: a block of %d rows, want the minimum", B)
	}
	metalMemoryCeilingForTest = 0
	a.r.credit.built = time.Now()
	if B := a.PrefillBlockRows(); B != prefillBlockRowsMin {
		t.Errorf("just built: a block of %d rows, want the minimum", B)
	}
}

// TestLiveCredit_isWhatTheBuildWrote: a loaded model's credit is its own weight buffers, and nothing aliased from its file.
func TestLiveCredit_isWhatTheBuildWrote(t *testing.T) {
	_, r := mc3FixtureResident(t, 1, 2048)
	led, _ := r.d.Leaser().(*deviceLedger)
	var want int64
	for _, l := range led.OpenLeases() {
		if l.Line == mem.LineDense || l.Line == mem.LineExperts {
			want += l.Requested
		}
	}
	if u := led.Usage(); u.ByTier[mem.FileMapped] != 0 {
		t.Fatalf("VOID: the fixture aliases %d bytes", u.ByTier[mem.FileMapped])
	}
	if r.credit.written != want || want <= 0 {
		t.Errorf("credit for %d bytes, the build wrote %d", r.credit.written, want)
	}
	page := make([]byte, 2<<14)
	off := (1<<14 - int(uintptr(unsafe.Pointer(&page[0]))%(1<<14))) % (1 << 14)
	r.d.NewBufferNoCopyOn(mem.LineDense, unsafe.Pointer(&page[off]), 1<<14)
	if got := newLiveCredit(r, 0).written; got != want {
		t.Errorf("an aliased buffer took the credit from %d to %d", want, got)
	}
	runtime.KeepAlive(page)
}
