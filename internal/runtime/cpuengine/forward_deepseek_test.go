package cpuengine

import (
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

func TestMLARope_interleavedMatchesReferenceAndZeroAllocs(t *testing.T) {
	for _, ropeDim := range []int{16, 64, 320} {
		const heads = 2
		invFreq := make([]float64, ropeDim/2)
		for i := range invFreq {
			invFreq[i] = 1.0 / float64(i+1)
		}
		vec := make([]float32, heads*ropeDim)
		for i := range vec {
			vec[i] = float32(i+1) * 0.25
		}
		got := slices.Clone(vec)
		MLARope(got, heads, ropeDim, 7, invFreq, 1.0, true)

		want := slices.Clone(vec)
		half := ropeDim / 2
		for hh := range heads {
			src := want[hh*ropeDim : (hh+1)*ropeDim]
			tmp := make([]float32, ropeDim)
			for i := range half {
				tmp[i] = src[2*i]
				tmp[half+i] = src[2*i+1]
			}
			copy(src, tmp)
		}
		rope.Apply(want, heads, ropeDim, 7, invFreq, 1.0)
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("ropeDim=%d idx %d: got %g, want %g", ropeDim, i, got[i], want[i])
			}
		}
		if ropeDim <= 256 {
			allocs := testing.AllocsPerRun(20, func() {
				MLARope(got, heads, ropeDim, 7, invFreq, 1.0, true)
			})
			if allocs != 0 {
				t.Fatalf("mlaRope(ropeDim=%d) allocs = %v, want 0", ropeDim, allocs)
			}
		}
	}
}
