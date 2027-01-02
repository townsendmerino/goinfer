package residency

import (
	"context"
	"errors"
	"testing"
	"testing/synctest"
	"time"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
	"github.com/townsendmerino/goinfer/internal/runtime/kvsnap"
)

// zeroOf is a new zero value of the type p points to, which this package may not name.
func zeroOf[T any](*T) *T { return new(T) }

// fakeSnap is a host snapshot of rows rows that restores no fewer than floor.
type fakeSnap struct{ rows, floor int }

func (s fakeSnap) Rows() int           { return s.rows }
func (s fakeSnap) Bytes() int64        { return int64(s.rows) }
func (s fakeSnap) Serves(end int) bool { return end >= s.floor && end <= s.rows }
func (fakeSnap) Release()              {}

// TestAwaitPrefill: when a request waits for the prefill in flight in slot 0, and when it does not.
func TestAwaitPrefill(t *testing.T) {
	join := func(n, own, seed int) []int { return append(seqTokens(n, 1), seqTokens(own, seed)...) }
	for _, tc := range []struct {
		name       string
		donor      []int
		at         int // rows the donor holds
		req        []int
		window     int
		noCopy     bool
		parked     []int // slot 1's committed sequence
		parkedDone int   // its prompt's length
		sc         KVScope
		recurrent  bool
		snap       []int // a host snapshot's rows
		snapFloor  int   // the fewest rows it can restore
		want       bool
	}{
		{name: "a long shared prefix", donor: join(4096, 70, 2), at: 512, req: join(4096, 70, 3), want: true},
		{name: "nothing prefilled yet", donor: join(4096, 70, 2), req: join(4096, 70, 3), want: true},
		{name: "prefilled, not yet published", donor: join(4096, 70, 2), at: 4166, req: join(4096, 70, 3), want: true},
		{name: "the least saving", donor: join(256, 70, 2), req: join(256, 70, 3), want: true},
		{name: "a block less", donor: join(255, 70, 2), req: join(255, 70, 3)},
		{name: "a donor with more left, still worth it", donor: join(4096, 3000, 2), req: join(4096, 70, 3), want: true},
		{name: "a donor with too much left", donor: join(1024, 30000, 2), at: 512, req: join(1024, 70, 3)},
		{name: "the same donor near its end", donor: join(1024, 30000, 2), at: 30500, req: join(1024, 70, 3), want: true},
		{name: "a slot already holds the prefix", donor: join(4096, 70, 2), req: join(4096, 70, 3), parked: join(4096, 90, 4), parkedDone: 4186},
		{name: "a slot holds half of it, the donor past that", donor: join(4096, 70, 2), at: 2048, req: join(4096, 70, 3), parked: join(2048, 90, 4), parkedDone: 2138, want: true},
		{name: "a slot holds half of it, the donor at its start", donor: join(4096, 70, 2), req: join(4096, 70, 3), parked: join(2048, 90, 4), parkedDone: 2138},
		{name: "a resident that cannot copy", donor: join(4096, 70, 2), req: join(4096, 70, 3), noCopy: true},
		{name: "recurrent state", donor: join(4096, 70, 2), req: join(4096, 70, 3), recurrent: true},
		{name: "a window that will still hold the rows", donor: join(4096, 70, 2), req: join(4096, 70, 3), window: 1024, want: true},
		{name: "a window that will have moved on", donor: join(4096, 600, 2), req: join(4096, 70, 3), window: 1024},
		{name: "NoEvict", donor: join(4096, 70, 2), req: join(4096, 70, 3), sc: KVScope{NoEvict: true}},
		{name: "read-only", donor: join(4096, 70, 2), req: join(4096, 70, 3), sc: KVScope{ReadOnly: true}, want: true},
		{name: "sharing off", donor: join(4096, 70, 2), req: join(4096, 70, 3), sc: KVScope{Off: true}},
		{name: "a host snapshot holds the prefix", donor: join(4096, 70, 2), req: join(4096, 70, 3), snap: seqTokens(4096, 1)},
		{name: "a host snapshot that cannot serve it", donor: join(4096, 70, 2), req: join(4096, 70, 3), snap: join(4096, 640, 4), snapFloor: 4480, want: true},
		{name: "a host snapshot of another prompt", donor: join(4096, 70, 2), req: join(4096, 70, 3), snap: seqTokens(4096, 5), want: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			res := newPagedFakeResident(3, 1024)
			res.canCopy = !tc.noCopy
			h, _ := makeHost(res)
			if tc.snap != nil {
				res.snapshots = true
				store := kvsnap.NewStore(1 << 30)
				h.KVSnaps = &store
				store.Add(&kvsnap.Entry{Root: h.KVRootIn(0, ""), IDs: tc.snap, Handle: fakeSnap{len(tc.snap) / kvmgr.BlockRows * kvmgr.BlockRows, tc.snapFloor}}, nil, 0, 0)
			}
			h.RecurrentSlotsOK = true
			if tc.window > 0 {
				h.Arch = &darch.Architecture{SlidingWindow: tc.window}
			}
			if tc.recurrent {
				h.Arch = &darch.Architecture{NumLayers: 1, LayerIsMamba: func(int) bool { return true }, MoE: &darch.MoEConfig{}}
				h.Arch.Granite = zeroOf(h.Arch.Granite)
				if !h.Arch.Recurrent() {
					t.Fatal("the architecture is not recurrent")
				}
			}
			var f PrefillFlights
			if h.AwaitPrefill(&f, tc.req, nil, tc.sc) != nil {
				t.Fatal("a wait with nothing in flight")
			}
			a := h.KVSlots()
			if tc.parked != nil {
				if err := h.Bind(1); err != nil {
					t.Fatal(err)
				}
				h.KVSlots().Acquired(1, 0, tc.parked[:tc.parkedDone])
				h.CommitIDs(tc.parked[:tc.parkedDone], tc.parked[tc.parkedDone:], nil, 0)
				if err := h.Bind(0); err != nil {
					t.Fatal(err)
				}
			}
			a.Acquired(0, 0, tc.donor)
			p := f.Begin(0, h.KVRootIn(0, ""), tc.donor, 0)
			p.Advance(tc.at)
			got := h.AwaitPrefill(&f, tc.req, []bool{true, false, false}, tc.sc)
			if (got == p) != tc.want || (got != nil && got != p) {
				t.Errorf("waits %v, want %v", got != nil, tc.want)
			}
			f.End(p)
			if h.AwaitPrefill(&f, tc.req, []bool{true, false, false}, tc.sc) != nil {
				t.Error("waits for a prefill that has ended")
			}
		})
	}
}

// TestPrefillFlights_wait: a wait ends with its prefill, with its context, or when the prefill stops making progress, and not
// while it makes some.
func TestPrefillFlights_wait(t *testing.T) {
	synctest.Test(t, func(t *testing.T) { // the bubble's clock moves only while everything in it is blocked
		f := &PrefillFlights{Stall: 60 * time.Millisecond}
		p := f.Begin(0, kvmgr.Root{}, seqTokens(64, 1), 0)
		t0 := time.Now()
		if err := f.Wait(context.Background(), p); err != nil || time.Since(t0) != f.Stall {
			t.Errorf("a stalled prefill: %v after %v", err, time.Since(t0))
		}
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		if err := f.Wait(ctx, p); !errors.Is(err, context.Canceled) {
			t.Errorf("a cancelled wait returned %v", err)
		}
		go func() {
			for i := range 10 {
				time.Sleep(20 * time.Millisecond)
				p.Advance(i + 1)
			}
			f.End(p)
			f.End(p) // a second End does nothing
		}()
		t0 = time.Now()
		if err := f.Wait(context.Background(), p); err != nil || time.Since(t0) != 200*time.Millisecond {
			t.Errorf("a prefill making progress: %v after %v", err, time.Since(t0))
		}
		if err := f.Wait(context.Background(), p); err != nil || len(f.snapshot()) != 0 || f.Waits() != 4 {
			t.Errorf("after the end: %v, %d in flight, %d waits", err, len(f.snapshot()), f.Waits())
		}
		stalled := f.Begin(0, kvmgr.Root{}, seqTokens(64, 1), 0)
		if err := f.Wait(endedContext{context.Background()}, stalled); !errors.Is(err, context.Canceled) {
			t.Errorf("a stalled wait whose context has ended returned %v", err)
		}
		(*PrefillFlight)(nil).Advance(3)
		f.End(nil)
	})
}

// TestAcquirePrompt_waitedIsNeverZeroAfterAWait: Waited is positive exactly when the request waited, also when the clock did not move
// during the wait (a coarse clock's tick is longer than a short wait) and when the wait ended in cancellation.
func TestAcquirePrompt_waitedIsNeverZeroAfterAWait(t *testing.T) {
	for _, tc := range []struct {
		name   string
		cancel bool
		took   time.Duration
		want   time.Duration
	}{{"no tick", false, 0, 1}, {"no tick, cancelled", true, 0, 1}, {"a second", false, time.Second, time.Second}} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				res := newPagedFakeResident(3, 64)
				h, _ := makeHost(res)
				b := NewBatcher(res, 3, 3, 2, 2, nil, nil)
				ctx, cancel := context.WithCancel(context.Background())
				defer cancel()
				donor, err := b.AcquirePrompt(ctx, h, append(seqTokens(600, 1), 7), 0, KVScope{}, true)
				if err != nil || donor.Flight == nil || donor.Waited != 0 {
					t.Fatalf("the donor: flight %v, waited %v, %v", donor.Flight != nil, donor.Waited, err)
				}
				var got BatchedPrompt
				done := make(chan error, 1)
				go func() {
					var err error
					got, err = b.AcquirePrompt(ctx, h, append(seqTokens(600, 1), 8), 0, KVScope{}, true)
					done <- err
				}()
				synctest.Wait()
				if b.Flights.Waits() != 1 {
					t.Fatal("the request did not wait")
				}
				time.Sleep(tc.took)
				if tc.cancel {
					cancel()
				} else {
					b.ReleasePrompt(donor)
				}
				if err := <-done; errors.Is(err, context.Canceled) != tc.cancel {
					t.Errorf("the request returned %v", err)
				}
				if got.Waited != tc.want {
					t.Errorf("Waited = %v, want %v", got.Waited, tc.want)
				}
			})
		})
	}
}

// endedContext has an error and a Done that never fires, so only Wait's stall path can see that it has ended.
type endedContext struct{ context.Context }

func (endedContext) Err() error { return context.Canceled }

// TestAcquirePrompt_registersOnlyWhatCanBeShared: a prefill is offered to waiters only where a request could take its rows.
func TestAcquirePrompt_registersOnlyWhatCanBeShared(t *testing.T) {
	for _, tc := range []struct {
		name    string
		slots   int
		noWait  bool
		adapter uint64
		sc      KVScope
		set     func(*Host, *pagedFakeResident)
		want    bool
	}{
		{name: "a plain request", slots: 3, want: true},
		{name: "read-only", slots: 3, sc: KVScope{ReadOnly: true}, want: true},
		{name: "the option off", slots: 3, noWait: true},
		{name: "sharing off for the request", slots: 3, sc: KVScope{Off: true}},
		{name: "sharing off for the model", slots: 3, set: func(h *Host, _ *pagedFakeResident) { h.ShareOff = true }},
		{name: "an adapter", slots: 3, adapter: 7},
		{name: "one slot", slots: 1},
		{name: "a resident that cannot copy", slots: 3, set: func(_ *Host, r *pagedFakeResident) { r.canCopy = false }},
		{name: "recurrent state", slots: 3, set: func(h *Host, _ *pagedFakeResident) {
			h.RecurrentSlotsOK = true
			h.Arch = &darch.Architecture{NumLayers: 1, LayerIsMamba: func(int) bool { return true }, MoE: &darch.MoEConfig{}}
			h.Arch.Granite = zeroOf(h.Arch.Granite)
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			res := newPagedFakeResident(tc.slots, 64)
			h, _ := makeHost(res)
			if tc.set != nil {
				tc.set(h, res)
			}
			b := NewBatcher(res, tc.slots, tc.slots, 2, 2, nil, nil)
			got, err := b.AcquirePrompt(context.Background(), h, seqTokens(600, 1), tc.adapter, tc.sc, !tc.noWait)
			if err != nil {
				t.Fatal(err)
			}
			if n := len(b.Flights.snapshot()); (got.Flight != nil) != tc.want || (n == 1) != tc.want {
				t.Errorf("flight %v, %d registered; want one: %v", got.Flight != nil, n, tc.want)
			}
			b.ReleasePrompt(got)
			if len(b.Flights.snapshot()) != 0 {
				t.Error("a flight outlived its generation")
			}
		})
	}
}
