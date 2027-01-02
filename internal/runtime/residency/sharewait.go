package residency

import (
	"context"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
)

// Waiting for a prefix another slot is still prefilling (Options.KVShareWait). A prompt's blocks are published when its whole
// prefill has finished, so a request that arrives between two of its chunks finds nothing to copy. AwaitPrefill tells it to let
// that prefill finish first.
//
// The wait cannot deadlock: only a generation that holds its slot and is prefilling has a PrefillFlight, and a request waits
// before it takes a slot and waits once, so nothing that is waited for ever waits.

// ShareWaitMinRows is the least saving, in prompt rows, a request waits for: four blocks, half of serve's default prefill chunk.
// The device changes hands between requests a chunk at a time, so a smaller saving is within what the order of two chunks
// already moves.
const ShareWaitMinRows = 4 * kvmgr.BlockRows

// shareWaitStall is how long a prefill may show no progress before its waiters give up on it. One pass can hold the
// resident for many seconds on a model that pages its experts, and a waiter that left during it would only queue for the same
// resident, so this is a guard against a prefill that has hung and not a latency bound (that one is AwaitPrefill's rule).
const shareWaitStall = 2 * time.Minute

// PrefillFlight is one batched generation's prefill, from its acquire until its prompt is published or it ends without that.
// Its methods do nothing on nil, which is what a model without KVShareWait carries.
type PrefillFlight struct {
	slot   int
	root   kvmgr.Root
	prompt []int
	at     atomic.Int64 // rows of prompt the slot holds
	done   chan struct{}
}

// Advance records that the slot holds the first at rows. Call it before the exclusive section that wrote them ends, where
// there is one, so a request that acquires next reads it.
func (p *PrefillFlight) Advance(at int) {
	if p != nil {
		p.at.Store(int64(at))
	}
}

// PrefillFlights is the prefills in flight on one batcher.
type PrefillFlights struct {
	mu    sync.Mutex
	list  []*PrefillFlight
	waits int
	Stall time.Duration // no-progress bound of Wait; 0 is shareWaitStall
}

// Begin registers the prefill of prompt into slot, which already holds its first at rows. Every Begin needs an End.
func (f *PrefillFlights) Begin(slot int, root kvmgr.Root, prompt []int, at int) *PrefillFlight {
	p := &PrefillFlight{slot: slot, root: root, prompt: slices.Clone(prompt), done: make(chan struct{})}
	p.Advance(at)
	f.mu.Lock()
	f.list = append(f.list, p)
	f.mu.Unlock()
	return p
}

// End releases p's waiters, whether or not its rows were published. Only the first call acts.
func (f *PrefillFlights) End(p *PrefillFlight) {
	if p == nil {
		return
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if i := slices.Index(f.list, p); i >= 0 {
		f.list = slices.Delete(f.list, i, i+1)
		close(p.done)
	}
}

// Wait returns once p has ended or has stopped making progress, or with ctx's error once ctx is done. It must not be called
// inside an exclusive section: the prefill needs the resident.
func (f *PrefillFlights) Wait(ctx context.Context, p *PrefillFlight) error {
	f.mu.Lock()
	f.waits++
	f.mu.Unlock()
	stall := f.Stall
	if stall <= 0 {
		stall = shareWaitStall
	}
	t := time.NewTimer(stall)
	defer t.Stop()
	for at := p.at.Load(); ; {
		select {
		case <-p.done:
			return ctx.Err()
		case <-ctx.Done():
			return ctx.Err()
		case <-t.C:
			now := p.at.Load()
			if now == at {
				return ctx.Err()
			}
			at = now
			t.Reset(stall)
		}
	}
}

// Waits is how many waits have begun.
func (f *PrefillFlights) Waits() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.waits
}

func (f *PrefillFlights) snapshot() []*PrefillFlight {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.list)
}

// mayShareFlight reports whether a request under sc takes part in waiting, as the one that waits or the one waited for: a text
// request with the base weights, on a resident with another slot to copy to, where sc and the model allow sharing.
func (h *Host) mayShareFlight(adapterID uint64, sc KVScope) bool {
	return adapterID == 0 && h.canShare(sc) && h.SlotCount() > 1
}

// AwaitPrefill returns the prefill in flight that a text request for prompt, with the base weights, should let finish before
// it acquires a slot, or nil to acquire now. It changes nothing; call it in the exclusive section that would acquire.
//
// A request that does not wait prefills its own missing rows, its chunks alternating with the other prefill's. One that waits
// gets the other's remaining rows first and then only what it cannot copy. The difference in rows before its first token
// is the copied rows less what the other prefill has left beyond the request's own, and that has to reach ShareWaitMinRows. So
// a short request never waits out a much longer prompt, and no wait is longer than twice the request's own prefill.
//
// It asks only where Share could copy, and a NoEvict request never waits: it takes what is free now or is refused.
func (h *Host) AwaitPrefill(f *PrefillFlights, prompt []int, busy []bool, sc KVScope) *PrefillFlight {
	flights := f.snapshot()
	if len(flights) == 0 || sc.NoEvict || !h.mayShareFlight(0, sc) {
		return nil
	}
	a, cm := h.KVSlots(), h.KVClassMap()
	req := kvmgr.Request{Root: h.KVRootIn(0, sc.Namespace), Tokens: prompt}
	cold := cm.ColdClasses(len(prompt))
	held := -1
	var best *PrefillFlight
	most := ShareWaitMinRows - 1
	for _, p := range flights {
		if p.root != req.Root || kvmgr.CommonPrefixLen(p.prompt, prompt) <= most {
			continue
		}
		hit := cm.CapHit(len(prompt), a.PrefillHit(p.slot, p.root, p.prompt, cm, req, cold))
		if h.Arch != nil && h.Arch.SlidingWindow > 0 && len(p.prompt)-hit >= h.KVRollbackAllowance() {
			continue // its window will have moved past the shared rows by the time it publishes them
		}
		if held < 0 {
			held = h.heldRows(req, cold, busy)
		}
		left := len(p.prompt) - int(p.at.Load())
		if saves := hit - held - max(0, left-(len(prompt)-held)); saves > most {
			best, most = p, saves
		}
	}
	return best
}

// heldRows is how many leading rows of a text request it could take now: from a free slot's own sequence, by a copy of another
// slot's published blocks, or from a host snapshot. It changes nothing, so where a slot or a snapshot turns out to serve less, the
// request waits less often than it might, never more.
func (h *Host) heldRows(req kvmgr.Request, cold []kvmgr.ClassRun, busy []bool) int {
	a, kv, cm, n := h.KVSlots(), h.resKV(), h.KVClassMap(), len(req.Tokens)
	_, held, _ := KVChooseDonor(h.Resident, a.Hits(req, cold), cm, n, -1, 0)
	for i := range a.Count() {
		if i < len(busy) && busy[i] {
			continue
		}
		s := a.Score(i, req, false)
		if s > held && kv.ReusableKVSlotAvailable() {
			s = kv.ReusableKVSlot(i, s)
		}
		held = max(held, s)
	}
	if h.Snapshotter() != nil {
		for _, c := range (*h.KVSnaps).Candidates(req.Root, req.Tokens) {
			if q := cm.CapHit(n, min(c.LCP, c.Entry.Rows(), n-1)/kvmgr.BlockRows*kvmgr.BlockRows); q > held && c.Entry.Serves(q) {
				held = q
			}
		}
	}
	return held
}

// BatchedPrompt is what AcquirePrompt did for one batched generation: the slot it took and its reuse (Slot -1: none), its own
// prefill in flight (nil where no request may wait for it), and how long it waited for another's (0 exactly when it did not).
type BatchedPrompt struct {
	KVAcquired
	Flight *PrefillFlight
	Waited time.Duration
}

// AcquirePrompt chooses a slot no other running generation holds for prompt, marks it busy and forgets its record, with the
// resident to itself between the other generations' steps. Under wait it may first wait, once and holding no slot, for a prefill in
// flight (AwaitPrefill), and it registers the prefill it is about to do. The caller prefills, calls PublishPrompt when that has
// succeeded, and always ReleasePrompt at the generation's end.
func (b *Batcher) AcquirePrompt(ctx context.Context, h *Host, prompt []int, adapterID uint64, sc KVScope, wait bool) (BatchedPrompt, error) {
	t := BatchedPrompt{KVAcquired: KVAcquired{Slot: -1, Src: -1}}
	try := func(mayWait bool) (await *PrefillFlight, err error) {
		b.Exclusive(func() {
			busy := b.BusySlots()
			if mayWait {
				if await = h.AwaitPrefill(&b.Flights, prompt, busy, sc); await != nil {
					return
				}
			}
			t.KVAcquired = h.AcquireIn(prompt, nil, adapterID, busy, sc)
			if t.Slot < 0 {
				err = AcquireSlotErr(t.KVAcquired)
				return
			}
			b.MarkSlot(t.Slot, true)
			h.ForgetIDs()
			if t.Reuse <= 0 {
				h.WritesFromZero()
			}
			if wait && h.mayShareFlight(adapterID, sc) {
				t.Flight = b.Flights.Begin(t.Slot, h.KVRootIn(adapterID, sc.Namespace), prompt, t.Reuse)
			}
		})
		return await, err
	}
	await, err := try(wait && h.mayShareFlight(adapterID, sc))
	if await != nil {
		t0 := time.Now()
		err = b.Flights.Wait(ctx, await)
		t.Waited = max(time.Since(t0), 1) // a clock whose tick is longer than the wait reads 0, which means no wait
		if err != nil {
			return t, err
		}
		_, err = try(false)
	}
	return t, err
}

// NextChunk is ctx's error at the boundary before the chunk of prompt that starts at row from, outside any exclusive section.
func (b *Batcher) NextChunk(ctx context.Context, prompt []int, from int) error {
	if b.ChunkHookForTest != nil {
		b.ChunkHookForTest(prompt, from)
	}
	return ctx.Err()
}

// PublishPrompt publishes prompt's rows, which are final once its prefill has ended, for a request that arrives while the
// generation decodes, takes its snapshot, and releases the requests that waited for it.
func (b *Batcher) PublishPrompt(h *Host, t BatchedPrompt, prompt []int, adapterID uint64, sc KVScope) {
	b.Exclusive(func() {
		h.PublishPrompt(t.Slot, prompt, adapterID)
		h.SnapshotPrompt(t.Slot, prompt, adapterID, sc, t.KVAcquired)
		b.Flights.End(t.Flight)
	})
}

// ReleasePrompt frees t's slot and then releases any request still waiting for its prefill, which ended without publishing.
func (b *Batcher) ReleasePrompt(t BatchedPrompt) {
	if t.Slot >= 0 {
		b.MarkSlot(t.Slot, false)
	}
	b.Flights.End(t.Flight)
}
