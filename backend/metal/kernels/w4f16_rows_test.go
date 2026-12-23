package kernels

import (
	"slices"
	"testing"
)

// TestW4F16RowRun pins how a step's rows split over the shared reads: runs of W4F16RowsMax at most, and no run of one row.
func TestW4F16RowRun(t *testing.T) {
	const maxRows = 8 // the batched step's width
	want := map[int][]int{2: {2}, 3: {3}, 4: {4}, 5: {3, 2}, 6: {4, 2}, 7: {4, 3}, 8: {4, 4}}
	for B := 2; B <= maxRows; B++ {
		var got []int
		for left := B; left > 0; left -= got[len(got)-1] {
			got = append(got, W4F16RowRun(left))
		}
		if !slices.Equal(got, want[B]) {
			t.Errorf("%d rows run as %v, want %v", B, got, want[B])
		}
	}
}
