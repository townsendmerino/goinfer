package serveapp

import (
	"slices"
	"testing"
)

// TestStepSizesShown_boundedByHistogram: the shutdown stats print a batcher's fixed-length steps-by-size histogram up to
// the model's concurrency. -max-concurrent has no ceiling at the histogram's length, so the bound must come from the
// histogram, or a wide server panics on its way to the session checkpoint.
func TestStepSizesShown_boundedByHistogram(t *testing.T) {
	var hist [17]int
	for i := range hist {
		hist[i] = i
	}
	for _, c := range []struct{ concurrent, want int }{{0, 2}, {1, 2}, {3, 4}, {16, 17}, {17, 17}, {20, 17}} {
		got := stepSizesShown(hist[:], c.concurrent)
		if len(got) != c.want || !slices.Equal(got, hist[:c.want]) {
			t.Errorf("concurrent %d: shown %v, want the first %d sizes", c.concurrent, got, c.want)
		}
	}
}
