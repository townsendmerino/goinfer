package cpuengine

import (
	"testing"
)

// TestAddBias: the projection-bias add is a plain elementwise sum.
func TestAddBias(t *testing.T) {
	x := []float32{1, 2, 3, 4}
	AddBias(x, []float32{10, 20, 30, 40})
	want := []float32{11, 22, 33, 44}
	for i := range x {
		if x[i] != want[i] {
			t.Errorf("addBias[%d] = %v, want %v", i, x[i], want[i])
		}
	}
}
