package residency

import (
	"errors"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
)

// pagedFakeResident is a minimal paged KV resident implementing resident.Forward + resident.SubsystemProvider
// to test Host.AcquireIn, KVNoEvictHeadroom, SetKVSlotNoEvict, and Batcher.MarkSlot without a GPU.
type pagedFakeResident struct {
	NoopKV
	slots      int
	bound      int
	pool       kvmgr.BlockPool
	tabs       [][]int32
	busy       []bool
	noEvict    []bool
	ephem      []bool
	uses       []uint64
	tick       uint64
	evictions  []int
	canCopy    bool
	noEvictSet int
	noEvictClr int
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

func (f *pagedFakeResident) KVSlotterAvailable() bool { return f.slots > 1 }
func (f *pagedFakeResident) KVSlots() int             { return f.slots }
func (f *pagedFakeResident) UseKVSlot(i int) error {
	f.bound = i
	return nil
}
func (f *pagedFakeResident) SetKVSlotBusy(slot int, busy bool) {
	if slot >= 0 && slot < len(f.busy) {
		f.busy[slot] = busy
	}
}
func (f *pagedFakeResident) KVCopierAvailable() bool { return f.canCopy && f.slots > 1 }
func (f *pagedFakeResident) CopyKV(src, dst, start, end int) error {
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
func (f *pagedFakeResident) SetKVSlotNoEvict(slot int, on bool, ephemeral []bool) {
	if slot >= 0 && slot < len(f.noEvict) {
		f.noEvict[slot] = on
	}
	if on {
		f.noEvictSet++
		for i := range f.ephem {
			f.ephem[i] = i < len(ephemeral) && ephemeral[i]
		}
	} else {
		f.noEvictClr++
	}
}
func (f *pagedFakeResident) KVNoEvictHeadroom(slot, needRows, donorSlot, sharedRows int, ephemeral []bool) bool {
	needBlocks := kvmgr.BlocksFor(needRows)
	if donorSlot >= 0 && donorSlot < f.slots && donorSlot != slot {
		shared := 0
		for b := 0; b < sharedRows/kvmgr.BlockRows && b < len(f.tabs[donorSlot]); b++ {
			if f.tabs[donorSlot][b] != 0 {
				shared++
			}
		}
		needBlocks = max(0, needBlocks-shared)
	}
	avail := kvmgr.NoEvictAvailableBlocks(f.pool.Free(), f.slots,
		func(t int) bool { return t == slot || (!f.busy[t] && t < len(ephemeral) && ephemeral[t]) },
		func(t int) []int32 { return f.tabs[t] },
		f.pool.Refs)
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
	res.SetKVSlotNoEvict(1, true, []bool{false, true})
	bt.MarkSlot(1, true)
	bt.MarkSlot(1, false)
	if res.noEvict[1] {
		t.Fatalf("Batcher.MarkSlot(1, false) did not clear noEvict guard")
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
