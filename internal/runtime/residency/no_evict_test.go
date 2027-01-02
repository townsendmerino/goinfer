package residency

import (
	"errors"
	"slices"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
)

// pagedFakeResident is a minimal paged KV resident implementing resident.Forward + resident.SubsystemProvider
// to test Host.AcquireIn, KVNoEvictHeadroom, SetKVSlotNoEvict, SetKVSlotEphemeral, and Batcher.MarkSlot without a GPU.
type pagedFakeResident struct {
	NoopKV
	mu          sync.Mutex
	slots       int
	bound       int
	pool        kvmgr.BlockPool
	tabs        [][]int32
	busy        []bool
	noEvict     []bool
	ephem       []bool
	uses        []uint64
	tick        uint64
	evictions   []int
	canCopy     bool
	snapshots   bool
	noEvictSet  int
	noEvictClr  int
	onDisarm    func(slot int)
	onClearBusy func(slot int)
}

func newPagedFakeResident(slots, usableBlocks int) *pagedFakeResident {
	tabs := make([][]int32, slots)
	for i := range tabs {
		tabs[i] = make([]int32, usableBlocks)
	}
	return &pagedFakeResident{
		slots:   slots,
		pool:    kvmgr.NewBlockPool(usableBlocks+1, nil),
		tabs:    tabs,
		busy:    make([]bool, slots),
		noEvict: make([]bool, slots),
		ephem:   make([]bool, slots),
		uses:    make([]uint64, slots),
		canCopy: true,
	}
}

func (f *pagedFakeResident) Forward([]float32, int) ([]float32, error)      { return nil, nil }
func (f *pagedFakeResident) ForwardN([][]float32, int) ([][]float32, error) { return nil, nil }
func (f *pagedFakeResident) UploadKV(int, int, []float32, []float32) error  { return nil }
func (f *pagedFakeResident) TruncateTo(int)                                 {}
func (f *pagedFakeResident) Reset()                                         {}
func (f *pagedFakeResident) Close() error                                   { return nil }
func (f *pagedFakeResident) ResidentSubsystems() residentSubsystems {
	sub := NoopSubsystems
	sub.KV = f
	return sub
}

func (f *pagedFakeResident) KVSlotterAvailable() bool     { return f.slots > 1 }
func (f *pagedFakeResident) KVSnapshotterAvailable() bool { return f.snapshots }

func (f *pagedFakeResident) KVSlots() int { return f.slots }
func (f *pagedFakeResident) UseKVSlot(i int) error {
	f.bound = i
	return nil
}
func (f *pagedFakeResident) SetKVSlotBusy(slot int, busy bool) {
	if !busy && f.onClearBusy != nil {
		f.onClearBusy(slot)
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if slot >= 0 && slot < len(f.busy) {
		f.busy[slot] = busy
	}
}
func (f *pagedFakeResident) KVCopierAvailable() bool { return f.canCopy && f.slots > 1 }
func (f *pagedFakeResident) CopyKV(src, dst, start, end int) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	for b := start / kvmgr.BlockRows; b < end/kvmgr.BlockRows; b++ {
		id := f.tabs[src][b]
		if id == 0 {
			continue
		}
		if f.tabs[dst][b] != 0 {
			f.pool.Unref(f.tabs[dst][b])
		}
		f.pool.Ref(id)
		f.tabs[dst][b] = id
	}
	return nil
}
func (f *pagedFakeResident) SetKVSlotNoEvict(slot int, on bool) {
	if !on && f.onDisarm != nil {
		f.onDisarm(slot)
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if slot >= 0 && slot < len(f.noEvict) {
		f.noEvict[slot] = on
	}
	if on {
		f.noEvictSet++
	} else {
		f.noEvictClr++
	}
}
func (f *pagedFakeResident) SetKVSlotEphemeral(slot int, ephemeral bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if slot >= 0 && slot < len(f.ephem) {
		f.ephem[slot] = ephemeral
	}
}
func (f *pagedFakeResident) KVNoEvictHeadroom(slot, needRows, donorSlot, sharedRows int, ephemeral []bool) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	needBlocks := kvmgr.BlocksFor(needRows)
	var sharedIDs []int32
	if donorSlot >= 0 && donorSlot < f.slots && donorSlot != slot {
		nBlocks := min(sharedRows/kvmgr.BlockRows, len(f.tabs[donorSlot]))
		sharedIDs = make([]int32, 0, nBlocks)
		for b := range nBlocks {
			if id := f.tabs[donorSlot][b]; id != 0 {
				sharedIDs = append(sharedIDs, id)
			}
		}
		needBlocks = max(0, needBlocks-len(sharedIDs))
	}
	avail := kvmgr.NoEvictAvailableBlocks(f.pool.Free(), f.slots,
		func(t int) bool { return t == slot || (!f.busy[t] && t < len(ephemeral) && ephemeral[t]) },
		func(t int) []int32 { return f.tabs[t] },
		f.pool.Refs, sharedIDs)
	return avail >= needBlocks
}

func (f *pagedFakeResident) held(slot int) int {
	n := 0
	for _, id := range f.tabs[slot] {
		if id != 0 {
			n++
		}
	}
	return n
}

func (f *pagedFakeResident) releaseSlot(slot int) {
	for i, id := range f.tabs[slot] {
		if id != 0 {
			f.pool.Unref(id)
			f.tabs[slot][i] = 0
		}
	}
}

// allocBlocks simulates paged allocation for slot s over nBlocks, respecting f.noEvict[s] identically to CUDA/Metal.
func (f *pagedFakeResident) allocBlocks(slot, nBlocks int) error {
	f.tick++
	f.uses[slot] = f.tick
	noEvict := f.noEvict[slot]
	for b := range nBlocks {
		if f.tabs[slot][b] != 0 && f.pool.Refs(f.tabs[slot][b]) <= 1 {
			continue
		}
		for {
			if id, ok := f.pool.Take(); ok {
				if old := f.tabs[slot][b]; old != 0 {
					f.pool.Unref(old)
				}
				f.tabs[slot][b] = id
				break
			}
			victim := kvmgr.PickIdleVictim(f.slots, slot,
				func(t int) bool {
					if f.busy[t] || f.held(t) == 0 {
						return false
					}
					if noEvict && !f.ephem[t] {
						return false
					}
					return true
				},
				func(t int) uint64 { return f.uses[t] }, false)
			if victim < 0 {
				return ErrKVPoolFull
			}
			f.releaseSlot(victim)
			f.evictions = append(f.evictions, victim)
		}
	}
	return nil
}

func makeHost(res residentForward) (*Host, **kvmgr.Slots) {
	var slots *kvmgr.Slots
	var ns []string
	var ckpt SavedCheckpoint
	h := &Host{
		Resident: res,
		KV:       &slots,
		KVNS:     &ns,
		Ckpt:     &ckpt,
	}
	return h, &slots
}

func seqTokens(n, seed int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = seed*10000 + i + 1
	}
	return out
}

func TestNoEvict_OneSlotDeclinesWhenMainPresent(t *testing.T) {
	res := newPagedFakeResident(1, 128)
	h, _ := makeHost(res)

	mainPrompt := seqTokens(256, 1)
	acqMain := h.AcquireIn(mainPrompt, nil, 0, nil, KVScope{})
	if acqMain.NoEvictDeclined || acqMain.Slot != 0 {
		t.Fatalf("main acquire = %+v, want slot 0", acqMain)
	}
	doneMain := h.BeginTurn(acqMain)
	h.CommitIDs(mainPrompt, []int{99, 100}, nil, 0)
	h.KVSlots().SetCheckpoint(0, len(mainPrompt), []float32{1.5, 2.5})
	doneMain()

	origSeq := h.KVSlots().Seq(0)
	origTokens := slices.Clone(origSeq.Tokens())

	// Both a short (<2K) and a long (~4K) distinct prompt must be declined identically (no length heuristic!).
	for _, tc := range []struct {
		name string
		n    int
	}{
		{"short_512", 512},
		{"long_4096", 4096},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sidePrompt := seqTokens(tc.n, 7)
			acq := h.AcquireIn(sidePrompt, nil, 0, nil, KVScope{ReadOnly: true, NoEvict: true})
			if !acq.NoEvictDeclined || acq.Slot != -1 {
				t.Fatalf("NoEvict acquire = %+v, want NoEvictDeclined=true Slot=-1", acq)
			}
			if !errors.Is(DeclineErr(acq), ErrKVNoEvictDeclined) || !errors.Is(AcquireSlotErr(acq), ErrKVNoEvictDeclined) {
				t.Fatalf("DeclineErr/AcquireSlotErr did not return ErrKVNoEvictDeclined")
			}
			// BeginTurn on a declined acquire must NOT forget slot 0.
			cleanup := h.BeginTurn(acq)
			cleanup()

			if got := h.KVSlots().Seq(0); got != origSeq || !slices.Equal(got.Tokens(), origTokens) {
				t.Fatalf("slot 0 sequence mutated after declined NoEvict")
			}
			if h.KVSlots().Ephemeral(0) {
				t.Fatalf("slot 0 became ephemeral after declined NoEvict")
			}
		})
	}

	// A non-NoEvict subagent on 1-slot must succeed normally (never deadlocks).
	subPrompt := seqTokens(128, 9)
	acqSub := h.AcquireIn(subPrompt, nil, 0, nil, KVScope{})
	if acqSub.NoEvictDeclined || acqSub.Slot != 0 {
		t.Fatalf("subagent acquire on 1-slot = %+v, want admitted on slot 0", acqSub)
	}
}

func TestNoEvict_OneSlotAllowsEmptyAndEphemeral(t *testing.T) {
	res := newPagedFakeResident(1, 32)
	h, _ := makeHost(res)

	// Empty slot 0: NoEvict is admitted and commits as ephemeral.
	p1 := seqTokens(128, 1)
	acq1 := h.AcquireIn(p1, nil, 0, nil, KVScope{NoEvict: true})
	if acq1.NoEvictDeclined || acq1.Slot != 0 || !acq1.NoEvict {
		t.Fatalf("empty 1-slot NoEvict = %+v, want admitted on slot 0", acq1)
	}
	if !res.noEvict[0] {
		t.Fatalf("slot 0 noEvict guard not armed during turn")
	}
	done1 := h.BeginTurn(acq1)
	h.CommitIDs(p1, []int{5}, nil, 0)
	done1()
	if res.noEvict[0] {
		t.Fatalf("slot 0 noEvict guard not cleared on turn exit")
	}
	if !h.KVSlots().Ephemeral(0) {
		t.Fatalf("slot 0 not marked ephemeral after NoEvict commit")
	}

	// Second NoEvict on ephemeral slot 0 succeeds as well.
	p2 := seqTokens(128, 2)
	acq2 := h.AcquireIn(p2, nil, 0, nil, KVScope{ReadOnly: true, NoEvict: true})
	if acq2.NoEvictDeclined || acq2.Slot != 0 {
		t.Fatalf("second NoEvict on ephemeral slot 0 = %+v, want admitted", acq2)
	}
	done2 := h.BeginTurn(acq2)
	h.CommitIDs(p2, []int{6}, nil, 0)
	done2()
}

func TestNoEvict_TwoSlotPagedHeadroomAndVictimGuard(t *testing.T) {
	// 2 slots, 8 usable blocks (512 rows total).
	res := newPagedFakeResident(2, 8)
	h, _ := makeHost(res)

	// Main conversation takes slot 0 using 5 blocks (320 rows), leaving 3 blocks free.
	mainPrompt := seqTokens(320, 1)
	acq0 := h.AcquireIn(mainPrompt, nil, 0, nil, KVScope{})
	done0 := h.BeginTurn(acq0)
	if err := res.allocBlocks(0, 5); err != nil {
		t.Fatal(err)
	}
	h.CommitIDs(mainPrompt, []int{42}, nil, 0)
	done0()

	// Distinct NoEvict prompt needing 4 blocks (256 rows -> BlocksFor(257)=5 blocks) exceeds 3 free blocks -> declined!
	tooBig := seqTokens(256, 2)
	acqBig := h.AcquireIn(tooBig, nil, 0, nil, KVScope{ReadOnly: true, NoEvict: true})
	if !acqBig.NoEvictDeclined || acqBig.Slot != -1 {
		t.Fatalf("tight headroom NoEvict = %+v, want declined", acqBig)
	}
	if res.bound != 0 || res.held(0) != 5 || h.KVSlots().Len(0) != 321 {
		t.Fatalf("slot 0 disturbed by declined headroom check: bound=%d held=%d len=%d", res.bound, res.held(0), h.KVSlots().Len(0))
	}

	// Distinct NoEvict prompt needing 2 blocks (127 rows -> BlocksFor(128)=2 <= 3 free) -> admitted on spare slot 1!
	fits := seqTokens(127, 3)
	acqFit := h.AcquireIn(fits, nil, 0, nil, KVScope{ReadOnly: true, NoEvict: true})
	if acqFit.NoEvictDeclined || acqFit.Slot != 1 || !acqFit.NoEvict {
		t.Fatalf("fitting NoEvict = %+v, want admitted on slot 1", acqFit)
	}
	if !res.noEvict[1] {
		t.Fatalf("slot 1 noEvict guard not armed")
	}
	doneFit := h.BeginTurn(acqFit)
	if err := res.allocBlocks(1, 2); err != nil {
		t.Fatalf("alloc 2 blocks on slot 1: %v", err)
	}
	// Growing slot 1 past remaining free blocks (asking for 4 blocks total when only 1 free block remains) must hit
	// ErrKVPoolFull rather than evicting idle non-ephemeral slot 0!
	if err := res.allocBlocks(1, 4); !errors.Is(err, ErrKVPoolFull) {
		t.Fatalf("growing NoEvict slot past free blocks returned %v, want ErrKVPoolFull", err)
	}
	if len(res.evictions) != 0 || res.held(0) != 5 {
		t.Fatalf("non-ephemeral slot 0 was evicted during NoEvict growth: evictions=%v held(0)=%d", res.evictions, res.held(0))
	}
	h.CommitIDs(fits, []int{7}, nil, 0)
	doneFit()
	if res.noEvict[1] {
		t.Fatalf("slot 1 noEvict guard not cleared after BeginTurn cleanup")
	}

	// Shared-prefix NoEvict prompt (shares 256 rows = 4 blocks with slot 0 + 64 new rows = 1 block; total 6 blocks needed,
	// 4 shared by ref -> only 2 new blocks needed; slot 1's 3 ephemeral blocks are reclaimable + 0 free = 3 >= 2!) -> admitted!
	sharedPrompt := append(slices.Clone(mainPrompt[:256]), seqTokens(64, 9)...)
	acqShared := h.AcquireIn(sharedPrompt, nil, 0, nil, KVScope{ReadOnly: true, NoEvict: true})
	if acqShared.NoEvictDeclined || acqShared.Slot != 1 || acqShared.Shared != 256 {
		t.Fatalf("shared-prefix NoEvict = %+v, want slot 1 with Shared=256", acqShared)
	}
	h.BeginTurn(acqShared)()

	// Verify Batcher.MarkSlot(slot, false) clears SetKVSlotNoEvict cleanly too.
	bt := NewBatcher(res, 2, 2, 2, 2, nil, nil)
	res.SetKVSlotNoEvict(1, true)
	bt.MarkSlot(1, true)
	bt.MarkSlot(1, false)
	if res.noEvict[1] {
		t.Fatalf("Batcher.MarkSlot(1, false) did not clear noEvict guard")
	}
}

func TestNoEvict_LiveEphemeralUpdateProtectsConcurrentMainSlot(t *testing.T) {
	// 3 slots, 6 usable blocks:
	// - slot 0: main (2 blocks)
	// - slot 2: idle ephemeral (2 blocks)
	// - slot 1: concurrent NoEvict turn (1 block -> 1 block free)
	// While slot 1 is still decoding, a non-ephemeral main turn takes over previously-ephemeral slot 2 and finishes.
	// Slot 1 must NOT be able to evict slot 2 when growing past the 1 remaining free block.
	res := newPagedFakeResident(3, 6)
	h, _ := makeHost(res)

	main0 := seqTokens(127, 1)
	acq0 := h.AcquireIn(main0, nil, 0, nil, KVScope{})
	done0 := h.BeginTurn(acq0)
	if err := res.allocBlocks(acq0.Slot, 2); err != nil {
		t.Fatal(err)
	}
	h.CommitIDs(main0, []int{1}, nil, 0)
	done0()

	// Seed slot 2 as an ephemeral slot (use slot 1 briefly as main, then let's place ephemeral directly in slot 1 or 2).
	ephemSeed := seqTokens(127, 2)
	acqE := h.AcquireIn(ephemSeed, nil, 0, nil, KVScope{ReadOnly: true, NoEvict: true})
	if acqE.NoEvictDeclined {
		t.Fatalf("seed ephemeral declined: %+v", acqE)
	}
	ephemSlot := acqE.Slot
	doneE := h.BeginTurn(acqE)
	if err := res.allocBlocks(ephemSlot, 2); err != nil {
		t.Fatal(err)
	}
	h.CommitIDs(ephemSeed, []int{2}, nil, 0)
	doneE()
	if !res.ephem[ephemSlot] {
		t.Fatalf("ephemSlot %d not marked ephemeral after commit", ephemSlot)
	}

	// Start concurrent NoEvict turn on the remaining empty slot.
	sidePrompt := seqTokens(63, 3)
	acqSide := h.AcquireIn(sidePrompt, nil, 0, nil, KVScope{ReadOnly: true, NoEvict: true})
	if acqSide.NoEvictDeclined || acqSide.Slot == ephemSlot || acqSide.Slot == acq0.Slot {
		t.Fatalf("concurrent NoEvict = %+v, want empty spare slot", acqSide)
	}
	sideSlot := acqSide.Slot
	doneSide := h.BeginTurn(acqSide)
	defer doneSide()
	res.SetKVSlotBusy(sideSlot, true)
	if err := res.allocBlocks(sideSlot, 1); err != nil {
		t.Fatal(err)
	}

	// While sideSlot is busy with noEvict=true, a non-ephemeral main turn acquires ephemSlot and finishes.
	busy := make([]bool, 3)
	busy[sideSlot] = true
	main2 := seqTokens(127, 4)
	acqMain2 := h.AcquireIn(main2, nil, 0, busy, KVScope{})
	if acqMain2.Slot != ephemSlot {
		t.Fatalf("non-ephemeral main turn picked slot %d, want previously-ephemeral slot %d", acqMain2.Slot, ephemSlot)
	}
	// Backend ephemeral bit must clear immediately on acquire, before CommitIDs.
	if res.ephem[ephemSlot] {
		t.Fatalf("slot %d still marked ephemeral after non-ephemeral acquire", ephemSlot)
	}
	doneMain2 := h.BeginTurn(acqMain2)
	h.CommitIDs(main2, []int{4}, nil, 0)
	doneMain2()
	if res.ephem[ephemSlot] {
		t.Fatalf("slot %d marked ephemeral after non-ephemeral commit", ephemSlot)
	}

	// Now sideSlot grows past the 1 remaining free block (needs 3 total): must hit ErrKVPoolFull and NEVER evict ephemSlot or slot 0.
	if err := res.allocBlocks(sideSlot, 3); !errors.Is(err, ErrKVPoolFull) {
		t.Fatalf("sideSlot growth = %v, want ErrKVPoolFull", err)
	}
	if len(res.evictions) != 0 || res.held(ephemSlot) != 2 || res.held(acq0.Slot) != 2 {
		t.Fatalf("concurrent non-ephemeral slot evicted: evictions=%v held(main0)=%d held(main2)=%d",
			res.evictions, res.held(acq0.Slot), res.held(ephemSlot))
	}
}

func TestBatcher_MarkSlotReleaseDisarmsBeforeUnlock(t *testing.T) {
	res := newPagedFakeResident(2, 8)
	bt := NewBatcher(res, 2, 2, 2, 2, nil, nil)

	// 1. Deterministic ordering check: both SetKVSlotNoEvict(slot, false) and SetKVSlotBusy(slot, false)
	// must execute while Batcher.BusySlots()[slot] is still true.
	var sawBusyOnDisarm, sawBusyOnClear atomic.Bool
	res.onDisarm = func(slot int) {
		sawBusyOnDisarm.Store(bt.BusySlots()[slot])
	}
	res.onClearBusy = func(slot int) {
		sawBusyOnClear.Store(bt.BusySlots()[slot])
	}
	res.SetKVSlotNoEvict(0, true)
	bt.MarkSlot(0, true)
	bt.MarkSlot(0, false)
	if !sawBusyOnDisarm.Load() || !sawBusyOnClear.Load() {
		t.Fatalf("backend disarm ran after slotBusy=false: disarm=%v clearBusy=%v",
			sawBusyOnDisarm.Load(), sawBusyOnClear.Load())
	}

	// 2. Concurrent -race stress: once BusySlots()[0] observes false, a newly-admitted turn arming
	// SetKVSlotNoEvict(0, true) + MarkSlot(0, true) must never have its flags wiped by the releasing goroutine.
	res.onDisarm, res.onClearBusy = nil, nil
	for range 200 {
		res.SetKVSlotNoEvict(0, true)
		bt.MarkSlot(0, true)
		var wg sync.WaitGroup
		wg.Add(2)
		go func() {
			defer wg.Done()
			bt.MarkSlot(0, false)
		}()
		go func() {
			defer wg.Done()
			for bt.BusySlots()[0] {
			}
			res.SetKVSlotNoEvict(0, true)
			bt.MarkSlot(0, true)
		}()
		wg.Wait()
		res.mu.Lock()
		armed, busy := res.noEvict[0], res.busy[0]
		res.mu.Unlock()
		if !armed || !busy {
			t.Fatalf("concurrent MarkSlot release wiped newly-admitted turn flags: noEvict=%v busy=%v", armed, busy)
		}
		bt.MarkSlot(0, false)
	}
}

func TestNoEvict_HeadroomSharedEphemeralDonorNoDoubleCount(t *testing.T) {
	// 3 slots, 5 usable blocks:
	// - slot 0 (main): 3 blocks
	// - slot 1 (idle ephemeral donor): 2 blocks -> 0 free blocks remaining
	// - slot 2 (empty): spare slot
	// A NoEvict prompt sharing all 2 blocks (128 rows) from slot 1 plus 64 new rows needs 3 total blocks
	// (2 shared by ref + 1 new block). Because slot 1's 2 blocks are pinned by CopyKV, available = 0 < 1 -> MUST decline.
	res := newPagedFakeResident(3, 5)
	h, _ := makeHost(res)

	main0 := seqTokens(191, 1) // 3 blocks
	a0 := h.AcquireIn(main0, nil, 0, nil, KVScope{})
	d0 := h.BeginTurn(a0)
	if err := res.allocBlocks(a0.Slot, 3); err != nil {
		t.Fatal(err)
	}
	h.CommitIDs(main0, []int{1}, nil, 0)
	d0()

	donorPrompt := seqTokens(127, 2) // BlocksFor(128) = 2 blocks; after 1 generated token, slot 1 holds 128 rows (2 full blocks)
	a1 := h.AcquireIn(donorPrompt, nil, 0, nil, KVScope{ReadOnly: true, NoEvict: true})
	if a1.NoEvictDeclined {
		t.Fatalf("donor seed declined: %+v", a1)
	}
	d1 := h.BeginTurn(a1)
	if err := res.allocBlocks(a1.Slot, 2); err != nil {
		t.Fatal(err)
	}
	h.CommitIDs(donorPrompt, []int{2}, nil, 0)
	d1()

	// Prompt shares 128 rows (2 full blocks) with ephemeral donor slot 1 + 64 new rows -> needs 1 new block, 0 available.
	nextPrompt := append(append(slices.Clone(donorPrompt), 2), seqTokens(64, 9)...)
	acq := h.AcquireIn(nextPrompt, nil, 0, nil, KVScope{ReadOnly: true, NoEvict: true})
	if !acq.NoEvictDeclined || acq.Slot != -1 {
		t.Fatalf("shared ephemeral donor double-counted: acq=%+v, want NoEvictDeclined=true", acq)
	}
}

func TestNoEvict_TwoSlotBothMainDeclines(t *testing.T) {
	res := newPagedFakeResident(2, 16)
	h, _ := makeHost(res)

	p0 := seqTokens(128, 1)
	a0 := h.AcquireIn(p0, nil, 0, nil, KVScope{})
	h.BeginTurn(a0)()
	h.CommitIDs(p0, []int{1}, nil, 0)

	p1 := seqTokens(128, 2)
	a1 := h.AcquireIn(p1, nil, 0, nil, KVScope{})
	h.BeginTurn(a1)()
	h.CommitIDs(p1, []int{2}, nil, 0)

	acq := h.AcquireIn(seqTokens(64, 3), nil, 0, nil, KVScope{ReadOnly: true, NoEvict: true})
	if !acq.NoEvictDeclined || acq.Slot != -1 {
		t.Fatalf("2-slot full of main sessions: NoEvict = %+v, want declined", acq)
	}
	if h.KVSlots().Len(0) != 129 || h.KVSlots().Len(1) != 129 {
		t.Fatalf("main slots mutated: len0=%d len1=%d", h.KVSlots().Len(0), h.KVSlots().Len(1))
	}
}
