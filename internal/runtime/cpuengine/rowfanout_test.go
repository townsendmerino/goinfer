package cpuengine

import (
	"cmp"
	"runtime"
	"slices"
	"sync"
	"testing"

	"github.com/townsendmerino/goinfer/internal/testgate"
)

// TestParallelRows_coversEachRowOnce: above RowFanoutMinElems the rows are handed out in more than one range, the ranges cover
// [0, rows) exactly once whatever the row count, and below the threshold, with the fan-out off or on one CPU, fn gets [0, rows)
// in a single call.
func TestParallelRows_coversEachRowOnce(t *testing.T) {
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(4))
	type span struct{ lo, hi int }
	collect := func(rows, width int) []span {
		var mu sync.Mutex
		var got []span
		parallelRows(rows, width, func(lo, hi int) {
			mu.Lock()
			got = append(got, span{lo, hi})
			mu.Unlock()
		})
		slices.SortFunc(got, func(a, b span) int { return cmp.Compare(a.lo, b.lo) })
		return got
	}
	const width = 64
	need := RowFanoutMinElems / width
	for _, rows := range []int{need, need + 1, need + 7, 3 * need, 4096 + 5} {
		testgate.SetForTest(t, &ActivationFanoutEnabled, true)
		got := collect(rows, width)
		if len(got) < 2 {
			t.Fatalf("rows=%d: %d range(s) %v, want the rows split", rows, len(got), got)
		}
		pos := 0
		for _, s := range got {
			if s.lo != pos || s.hi <= s.lo {
				t.Fatalf("rows=%d: ranges %v leave a gap or overlap at %d", rows, got, pos)
			}
			pos = s.hi
		}
		if pos != rows {
			t.Fatalf("rows=%d: ranges end at %d", rows, pos)
		}
		testgate.SetForTest(t, &ActivationFanoutEnabled, false)
		if got := collect(rows, width); len(got) != 1 || got[0] != (span{0, rows}) {
			t.Fatalf("rows=%d with the fan-out off: ranges %v, want the single [0,%d)", rows, got, rows)
		}
	}
	testgate.SetForTest(t, &ActivationFanoutEnabled, true)
	for _, rows := range []int{0, 1, need - 1} {
		if got := collect(rows, width); len(got) != 1 || got[0] != (span{0, rows}) {
			t.Fatalf("rows=%d (%d elements, under %d): ranges %v, want the single [0,%d)", rows, rows*width, RowFanoutMinElems, got, rows)
		}
	}
	runtime.GOMAXPROCS(1)
	if got := collect(3*need, width); len(got) != 1 || got[0] != (span{0, 3 * need}) {
		t.Fatalf("on one CPU: ranges %v, want the single [0,%d)", got, 3*need)
	}
}
