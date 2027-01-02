package residency

import (
	"context"
	"errors"
	"testing"
	"time"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
)

// zeroOf is a new zero value of the type p points to, which this package may not name.
func zeroOf[T any](*T) *T { return new(T) }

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
	} {
		t.Run(tc.name, func(t *testing.T) {
			res := newPagedFakeResident(3, 1024)
			res.canCopy = !tc.noCopy
			h, _ := makeHost(res)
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
	f := &PrefillFlights{Stall: 60 * time.Millisecond}
	p := f.Begin(0, kvmgr.Root{}, seqTokens(64, 1), 0)
	t0 := time.Now()
	if err := f.Wait(context.Background(), p); err != nil || time.Since(t0) < f.Stall {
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
	if err := f.Wait(context.Background(), p); err != nil || time.Since(t0) < 150*time.Millisecond {
		t.Errorf("a prefill making progress: %v after %v", err, time.Since(t0))
	}
	if err := f.Wait(context.Background(), p); err != nil || len(f.snapshot()) != 0 || f.Waits() != 4 {
		t.Errorf("after the end: %v, %d in flight, %d waits", err, len(f.snapshot()), f.Waits())
	}
	(*PrefillFlight)(nil).Advance(3)
	f.End(nil)
}
