package audio

import (
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"testing"
)

// serialAttendWindowed is attendWindowed's arithmetic on one core, window by window, head by head: the bits it must keep.
func serialAttendWindowed(q, k, v []float32, n, D, heads, window int, scale float32) []float32 {
	att, hd := make([]float32, n*D), D/heads
	for lo := 0; lo < n; lo += window {
		hi := min(lo+window, n)
		sc := make([]float32, hi-lo)
		for hh := range heads {
			off := hh * hd
			for i := lo; i < hi; i++ {
				mx := float32(math.Inf(-1))
				for j := lo; j < hi; j++ {
					var s float32
					for d := range hd {
						s += q[i*D+off+d] * k[j*D+off+d]
					}
					s *= scale
					sc[j-lo] = s
					mx = max(mx, s)
				}
				var sum float32
				for j := range sc {
					sc[j] = float32(math.Exp(float64(sc[j] - mx)))
					sum += sc[j]
				}
				for j := lo; j < hi; j++ {
					w := sc[j-lo] / sum
					for d := range hd {
						att[i*D+off+d] += w * v[j*D+off+d]
					}
				}
			}
		}
	}
	return att
}

// TestQwenASREncoder_coresKeepTheBits compares the operations spread over the cores (attendWindowed, geluInto, layerNormEps)
// with the same arithmetic on one core, bit for bit, at several core counts, window sizes and row counts.
func TestQwenASREncoder_coresKeepTheBits(t *testing.T) {
	const D, heads = 24, 3
	e := &QwenASREncoder{Cfg: QwenASRConfig{DModel: D, Heads: heads}}
	rng := rand.New(rand.NewPCG(51, 0))
	random := func(n int) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = float32(rng.NormFloat64()) * 2
		}
		return s
	}
	same := func(what string, got, want []float32) {
		t.Helper()
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("%s, value %d: %v, on one core %v", what, i, got[i], want[i])
			}
		}
	}
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(0))
	for _, procs := range []int{1, 3, 8} {
		runtime.GOMAXPROCS(procs)
		for _, n := range []int{1, 5, 104, 251} {
			q, k, v := random(n*D), random(n*D), random(n*D)
			for _, window := range []int{1, 7, 104, 1000} {
				att := random(n * D) // stale values the call must not keep
				e.attendWindowed(q, k, v, att, n, window, 0.35)
				same("attention", att, serialAttendWindowed(q, k, v, n, D, heads, window, 0.35))
			}

			w, b := random(D), random(D)
			got, want := slices.Clone(q), slices.Clone(q)
			layerNormEps(got, w, b, n, D, 1e-5)
			for r := range n {
				layerNormRows(want[r*D:(r+1)*D], w, b, 1, D, 1e-5)
			}
			same("LayerNorm", got, want)

			got, want = slices.Clone(q), slices.Clone(q)
			e.geluInto(got)
			for i := range want {
				want[i] = e.gelu(want[i])
			}
			same("GELU", got, want)
		}
	}
}
