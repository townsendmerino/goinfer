//go:build cuda

package towers

import (
	"math"
	"math/rand"
	"testing"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
)

// TestGEMMWideTakes is the shape rule at 40 multiprocessors, and at a count the device does not give.
func TestGEMMWideTakes(t *testing.T) {
	for _, c := range []struct {
		M, N, K, sms int
		want         bool
	}{
		{1500, 768, 768, 40, true}, {1500, 5120, 1280, 40, true}, {512, 768, 768, 40, true},
		{256, 1280, 1280, 40, false}, // 20 tiles
		{128, 768, 768, 40, false}, {1, 5120, 1280, 40, false},
		{3000, 768, 240, 40, false}, // a 24th row of wide tiles where the narrow kernel ends 47 tiles down
		{1500, 1088, 768, 40, false}, {1500, 768, 1176, 40, false},
		{1500, 768, 768, 0, false},
	} {
		if got := gemmWideTakes(c.M, c.N, c.K, c.sms); got != c.want {
			t.Errorf("%+v: %v", c, got)
		}
	}
}

// TestTowerGEMMWide_bitsMatchNarrow holds the wide kernel to the narrow plans' bit for bit, with and without the accumulate, over whole tiles, short last
// tiles and the encoder's shapes; and checks that gemm, gemmBias and gemmBiasAdd launch the wide kernel where gemmWideTakes says so, to the same bits.
func TestTowerGEMMWide_bitsMatchNarrow(t *testing.T) {
	o := newTestTower(t, 5120)
	rng := rand.New(rand.NewSource(50))
	fill := func(n int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(rng.NormFloat64())
		}
		return x
	}
	wide := uintptr(o.gemmWide.Ptr())
	taken := 0
	for _, s := range [][3]int{{128, 128, 16}, {256, 384, 64}, {65, 127, 48}, {1, 1, 16}, {129, 130, 32}, {3000, 768, 240}, {1500, 768, 768}, {1500, 3072, 768}, {1500, 5120, 1280}} {
		M, N, K := s[0], s[1], s[2]
		a, w, b, r := fill(M*K), fill(N*K), fill(N), fill(M*N)
		takes := gemmWideTakes(M, N, K, o.sms)
		if takes {
			taken++
		}
		for _, form := range []string{"gemm", "bias", "bias+add"} {
			direct, helper, want := make([]float32, M*N), make([]float32, M*N), make([]float32, M*N)
			var launched []uintptr
			if err := o.do(func() error {
				defer o.releaseScratch()
				ab, wb, bb, tmp := o.af(len(a)), o.af(len(w)), o.af(len(b)), o.af(len(r))
				d, h, ref := o.af(len(r)), o.af(len(r)), o.af(len(r))
				for _, u := range []struct {
					b Buffer
					x []float32
				}{{ab, a}, {wb, w}, {bb, b}, {d, r}, {h, r}, {ref, r}} {
					if err := gpu.Upload(u.b, u.x); err != nil {
						return err
					}
				}
				bias, plan := bb, o.vit.GEMMF32BiasPlan
				if form == "gemm" {
					bias = o.zeroBias
				} else if form == "bias+add" {
					plan = o.vit.GEMMF32BiasAddPlan
				}
				p, cfg := plan(M, N, K)
				o.launch(p, cfg, Arg(ab), Arg(wb), Arg(bias), Arg(ref), i32(int32(M)), i32(int32(N)), i32(int32(K)))
				o.gemmWideTo(ab, wb, bias, d, M, N, K, form == "bias+add")
				gpu.TraceForTest = func(e gpu.TraceEvent) {
					if e.Op == gpu.TraceLaunch {
						launched = append(launched, e.Pipe)
					}
				}
				defer func() { gpu.TraceForTest = nil }()
				switch form {
				case "gemm":
					o.gemm(ab, wb, h, M, N, K)
				case "bias":
					o.gemmBias(ab, wb, bb, h, M, N, K)
				default:
					o.gemmBiasAdd(ab, wb, bb, h, tmp, M, N, K)
				}
				if err := o.finish(); err != nil {
					return err
				}
				for _, c := range []struct {
					b Buffer
					x []float32
				}{{d, direct}, {h, helper}, {ref, want}} {
					if err := gpu.Download(c.b, c.x); err != nil {
						return err
					}
				}
				return nil
			}); err != nil {
				t.Fatal(err)
			}
			if len(launched) != 1 || (launched[0] == wide) != takes {
				t.Errorf("%v %s: the helper launched %x; the wide kernel is %x and takes the shape: %v", s, form, launched, wide, takes)
			}
			for name, got := range map[string][]float32{"kernel": direct, "helper": helper} {
				bad := 0
				for i := range got {
					if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
						bad++
					}
				}
				if bad > 0 {
					t.Errorf("%v %s: %d of %d outputs of the wide %s differ from the narrow kernel's", s, form, bad, len(got), name)
				}
			}
		}
	}
	if taken == 0 {
		t.Errorf("no shape took the wide kernel on this device (%d multiprocessors)", o.sms)
	}
}
