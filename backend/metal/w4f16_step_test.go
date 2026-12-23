//go:build darwin

package metal

import (
	"slices"
	"testing"
)

// TestW4F16RowRun pins how a step's rows split over the shared reads: runs of w4f16RowsMax at most, and no run of one row.
func TestW4F16RowRun(t *testing.T) {
	want := map[int][]int{2: {2}, 3: {3}, 4: {4}, 5: {3, 2}, 6: {4, 2}, 7: {4, 3}, 8: {4, 4}}
	for B := 2; B <= batchMaxSeqs; B++ {
		var got []int
		for left := B; left > 0; left -= got[len(got)-1] {
			got = append(got, w4f16RowRun(left))
		}
		if !slices.Equal(got, want[B]) {
			t.Errorf("%d rows run as %v, want %v", B, got, want[B])
		}
	}
}
