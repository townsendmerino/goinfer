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

func loadRecurrent(t *testing.T, fx string, o decoder.Options) (*metalResident, *decoder.Model) {
	t.Helper()
	o.Backend, o.Quant, o.ResidentContext = "metal", "int4", 4096
	m, err := decoder.Load(filepath.Join("../../testdata", fx), o)
	if err != nil {
		t.Fatal(err)
	}
	a, ok := m.ResidentForwardForTest().(*metalResident)
	if !ok {
		t.Fatalf("not resident: %s", m.ResidentDecline())
	}
	return a, m
}

// TestCkptFits_liveMemoryCountsTheWeightsOnce: a load that fits with its checkpoint what is free, to the byte, keeps the checkpoint,
// though the weights have left the live reading by the time it is judged. With one byte less, or with the memory taken by something
// else during the load, it keeps none. Through decoder.Load, on each recurrent family's fixture.
func TestCkptFits_liveMemoryCountsTheWeightsOnce(t *testing.T) {
	requireMetal(t)
	for _, fx := range kv8aFixtures {
		t.Run(fx, func(t *testing.T) {
			a, m := loadRecurrent(t, fx, decoder.Options{})
			plan, ckpt, weights := a.r.ctxPlan(), metalRecurrentSlotBytes(m), a.r.credit.written
			free := residentNeedBytes(m, plan) + metalRaisedTableBytes(m, plan, 1) + ckpt
			if a.r.kvSlotCount() != 1 || a.r.batch != nil || weights <= 1 || ckpt <= 0 {
				t.Fatalf("VOID: %d slots, step %v, %d bytes of weights, %d of checkpoint", a.r.kvSlotCount(), a.r.batch != nil, weights, ckpt)
			}
			unwritten := residentKVBytes(m, plan)
			m.Close()
			for _, c := range []struct {
				name       string
				free, drop int64
				keeps      bool
			}{
				{"fits to the byte", free, weights, true},
				{"one byte short", free - 1, weights, false},
				{"taken during the load", free, free - (unwritten + ckpt - 1), false},
			} {
				liveMachine(t, c.free, c.drop)
				a, m := loadRecurrent(t, fx, decoder.Options{})
				if kept := a.RecurrentCheckpointBytes() > 0; kept != c.keeps {
					t.Errorf("%s: kept %v (%s)", c.name, kept, a.r.ckptDeclined)
				}
				m.Close()
			}
		})
	}
}

// TestCkptRoom_countsSlotsAndStep: the room a build hands the checkpoint is what was free before it, less the load with every KV slot,
// and it names the batched step's scratch and the KV still to be written.
func TestCkptRoom_countsSlotsAndStep(t *testing.T) {
	requireMetal(t)
	var got ckptRoom
	saved := ckptFits
	ckptFits = func(_ residentModel, _ metalCtxPlan, _ int64, room ckptRoom) (bool, string) {
		got = room
		return true, ""
	}
	defer func() { ckptFits = saved }()
	const free = int64(1 << 30)
	liveMachine(t, free, 1<<20)
	for _, fx := range kv8aFixtures {
		a, m := loadRecurrent(t, fx, decoder.Options{ResidentKVSlots: 2, ResidentMoEStep: true, ResidentRecurrentStep: true})
		plan, slot := a.r.ctxPlan(), metalSlotBytes(m, a.r.ctxPlan())
		want := ckptRoom{before: free - residentNeedBytes(m, plan) - metalRaisedTableBytes(m, plan, 2) - slot,
			step: a.r.stepScratchBytes(), unwritten: residentKVBytes(m, plan) + slot}
		if a.r.kvSlotCount() != 2 || a.r.batch == nil || slot <= 0 {
			t.Fatalf("VOID: %s has %d slots, step %v, %d bytes a slot", fx, a.r.kvSlotCount(), a.r.batch != nil, slot)
		}
		if got != want {
			t.Errorf("%s: the checkpoint is judged on %+v, want %+v", fx, got, want)
		}
		m.Close()
	}
}

// TestCkptRoom_holds: the checkpoint and the step fit the room before the build, and with the unwritten KV the reading now, each to
// the byte; an unknown reading leaves the first alone.
func TestCkptRoom_holds(t *testing.T) {
	const bytes, step, unwritten = 10, 20, 40
	for _, c := range []struct {
		before, live int64
		want         bool
	}{{30, 70, true}, {29, 70, false}, {30, 69, false}, {30, 0, true}, {29, 0, false}, {0, 0, false}, {-1, 1 << 40, false}} {
		if got := (ckptRoom{before: c.before, step: step, unwritten: unwritten}).holds(bytes, c.live); got != c.want {
			t.Errorf("before %d, live %d: %v, want %v", c.before, c.live, got, c.want)
		}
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
