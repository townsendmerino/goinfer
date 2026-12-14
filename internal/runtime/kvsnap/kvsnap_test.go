package kvsnap

import (
	"sync"
	"sync/atomic"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
)

type fixedSizeSnap struct {
	rows     int
	bytes    int64
	released int
}

func (f *fixedSizeSnap) Rows() int {
	if f.rows > 0 {
		return f.rows
	}
	return 64
}
func (f *fixedSizeSnap) Bytes() int64    { return f.bytes }
func (f *fixedSizeSnap) Serves(int) bool { return true }
func (f *fixedSizeSnap) Release()        { f.released++ }

func TestKVSnapStore_reserveHoldsTheBudget(t *testing.T) {
	const n = 1 << 20
	st := NewStore(n)
	var over atomic.Int64
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			for range 200000 {
				if st.Reserve(n, true) {
					st.mu.Lock()
					if st.used > st.budget {
						over.Add(1)
					}
					st.mu.Unlock()
					st.Release(n)
				}
			}
		})
	}
	wg.Wait()
	if c := over.Load(); c != 0 {
		t.Errorf("%d reservations charged past the budget", c)
	}
	if st.used != 0 {
		t.Errorf("%d bytes left charged", st.used)
	}
}

func TestKVSnapStore_noEvictionForWhatCannotFit(t *testing.T) {
	st := NewStore(100)
	st.Add(&Entry{Handle: &fixedSizeSnap{bytes: 40}}, nil, 0, 0)
	if !st.Reserve(40, false) {
		t.Fatal("the first reservation")
	}
	if st.Reserve(70, true) {
		t.Fatal("70 bytes fit beside 40 reserved under a budget of 100")
	}
	if len(st.list) != 1 || st.used != 80 {
		t.Errorf("after the refusal: %d snapshots held, %d bytes used; want the one snapshot, 80", len(st.list), st.used)
	}
	if !st.Reserve(60, true) {
		t.Fatal("60 bytes fit beside 40 reserved once the snapshot goes")
	}
	if len(st.list) != 0 || st.used != 100 {
		t.Errorf("after making room: %d snapshots held, %d bytes used", len(st.list), st.used)
	}
}

func TestKVSnapStore_removeLockedIdempotent(t *testing.T) {
	st := NewStore(1024)
	h := &fixedSizeSnap{rows: 4, bytes: 128}
	x := &Entry{Handle: h, IDs: []int{1, 2, 3, 4}}
	st.Add(x, nil, 0, 0)
	st.Drop(x)
	st.Drop(x)
	if st.used != 0 {
		t.Fatalf("used = %d, want 0", st.used)
	}
	if h.released != 1 {
		t.Fatalf("released = %d, want 1", h.released)
	}
}

func TestKVSnap_planAndRuns(t *testing.T) {
	q, ok := RecurrentCut(1200, 1196, 16)
	if !ok || q != 1152 {
		t.Fatalf("RecurrentCut(1200, 1196, 16) = (%d, %v), want (1152, true)", q, ok)
	}
	if !CutSegmentOK(256, 128, 16) || CutSegmentOK(130, 128, 16) {
		t.Fatal("CutSegmentOK segment tail bounds broken")
	}
	runs := []kvmgr.ClassRun{{Start: 0, Len: 128, Class: kvmgr.ClassFast}, {Start: 128, Len: 64, Class: kvmgr.ClassExact}}
	clipped := ClipRuns(runs, 96)
	if !ClassesEqual(clipped, []kvmgr.ClassRun{{Start: 0, Len: 96, Class: kvmgr.ClassFast}}) {
		t.Fatalf("ClipRuns = %+v", clipped)
	}
}

func TestKVSnapStore_evictsNonPreambleBeforePreambleAnchor(t *testing.T) {
	st := NewStore(100)
	preSnap := &fixedSizeSnap{rows: 64, bytes: 30}
	turn1Snap := &fixedSizeSnap{rows: 128, bytes: 35}
	turn2Snap := &fixedSizeSnap{rows: 192, bytes: 35}
	pre := &Entry{Handle: preSnap, IDs: make([]int, 64), Preamble: true}
	t1 := &Entry{Handle: turn1Snap, IDs: make([]int, 128)}
	t2 := &Entry{Handle: turn2Snap, IDs: make([]int, 192)}
	st.Add(pre, nil, 0, 0)
	st.Add(t1, nil, 0, 0)
	st.Add(t2, nil, 0, 0) // used = 100; LRU order: [t2, t1, pre]

	// Reserving 35 bytes must evict the oldest non-preamble entry (t1), keeping pre.
	if !st.Reserve(35, true) {
		t.Fatal("Reserve(35) failed under 100-byte budget")
	}
	if !st.Holds(pre) {
		t.Fatal("preamble anchor was evicted ahead of non-preamble turn snapshot")
	}
	if st.Holds(t1) || turn1Snap.released != 1 {
		t.Fatalf("oldest non-preamble entry t1 not evicted (holds=%v, released=%d)", st.Holds(t1), turn1Snap.released)
	}
	if !st.Holds(t2) {
		t.Fatal("newer non-preamble entry t2 was evicted unnecessarily")
	}
	t3Snap := &fixedSizeSnap{rows: 256, bytes: 35}
	t3 := &Entry{Handle: t3Snap, IDs: make([]int, 256)}
	st.Add(t3, nil, 0, 35) // used = 100; held: [t3, t2, pre]

	// When budget requires dropping everything including the preamble, preamble is still evicted and budget holds.
	if !st.Reserve(90, true) {
		t.Fatal("Reserve(90) failed under 100-byte budget")
	}
	if st.Holds(pre) || preSnap.released != 1 {
		t.Fatalf("preamble anchor not evicted when needed for budget (holds=%v, released=%d)", st.Holds(pre), preSnap.released)
	}
	if st.Stats().Used > st.Budget() {
		t.Fatalf("used %d exceeds budget %d", st.Stats().Used, st.Budget())
	}
	st.Release(90)
}

func TestKVSnapStore_checkAdmissionPreservesMsgBoundaryFrom(t *testing.T) {
	st := NewStore(1 << 20)
	root := kvmgr.Root{Model: "m"}
	ids := make([]int, 256)
	for i := range ids {
		ids[i] = i + 1
	}
	from := &Entry{Root: root, IDs: ids[:128], Handle: &fixedSizeSnap{rows: 128, bytes: 128}}
	st.Add(from, nil, 0, 0)

	// When from's row count equals the current turn's MsgBoundary (msgRows == 128), CheckAdmission must not replace it.
	replaced, ok := st.CheckAdmission(root, ids, 192, from, 128, 0, true)
	if !ok {
		t.Fatal("CheckAdmission declined deeper Keep snapshot")
	}
	if replaced != nil {
		t.Fatalf("CheckAdmission replaced msgRows anchor %d, want nil", replaced.Rows())
	}
}

// Preamble status does not exempt a snapshot from least-recently-used eviction: stale first-turn preambles of abandoned
// sessions go before the live conversation's most recent snapshot.
func TestKVSnapStore_evictsStalePreamblesBeforeTheLiveTurn(t *testing.T) {
	st := NewStore(100)
	root := kvmgr.Root{Model: "m"}
	var stale []*Entry
	var staleSnaps []*fixedSizeSnap
	for range 3 {
		f := &fixedSizeSnap{rows: 64, bytes: 25}
		x := &Entry{Root: root, Handle: f, IDs: make([]int, 64), Preamble: true}
		st.Add(x, nil, 0, 0)
		stale, staleSnaps = append(stale, x), append(staleSnaps, f)
	}
	liveSnap := &fixedSizeSnap{rows: 128, bytes: 20}
	live := &Entry{Root: root, Handle: liveSnap, IDs: make([]int, 128)}
	st.Add(live, nil, 0, 0) // used = 95; LRU order: [live, stale[2], stale[1], stale[0]]

	if !st.Reserve(10, true) {
		t.Fatal("Reserve(10) failed under a 100-byte budget")
	}
	if !st.Holds(live) || liveSnap.released != 0 {
		t.Fatalf("the most recently used snapshot was evicted (holds=%v, released=%d) ahead of stale preambles", st.Holds(live), liveSnap.released)
	}
	if st.Holds(stale[0]) || staleSnaps[0].released != 1 {
		t.Fatalf("the least recently used preamble was kept (holds=%v, released=%d)", st.Holds(stale[0]), staleSnaps[0].released)
	}
	if !st.Holds(stale[1]) || !st.Holds(stale[2]) {
		t.Fatal("more snapshots evicted than the reservation needed")
	}
	if used := st.Stats().Used; used > st.Budget() {
		t.Fatalf("used %d exceeds budget %d", used, st.Budget())
	}
}
