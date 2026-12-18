//go:build cuda

package towers

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/internal/audio"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

// The f16 projections of the Whisper encoder: the kernel against a host product at every edge of its tiles, and the whole tower on weights f16 holds against
// the f32 tower on the same weights. Needs a CUDA device; a compute 7.5 one runs the _sm75 build, a newer one the
// compute_80 build.

func toHalf(x []float32) []uint16 {
	h := make([]uint16, len(x))
	linalg.F32ToF16Slice(h, x)
	return h
}

func halfRounded(x []float32) []float32 {
	out := make([]float32, len(x))
	linalg.F16ToF32Slice(out, toHalf(x))
	return out
}

// halfEven is x rounded to f16 as the kernel rounds it, an exact tie to the even neighbour; linalg's conversion takes a tie up.
func halfEven(x []float32) []float32 {
	h := toHalf(x)
	for i, v := range x {
		if b := math.Float32bits(v); b&0x1fff == 0x1000 && b&0x7fffffff >= 0x38800000 && h[i]&1 == 1 {
			h[i]--
		}
	}
	out := make([]float32, len(x))
	linalg.F16ToF32Slice(out, h)
	return out
}

// audioCosines is the lowest per-position cosine between two [positions][d] outputs but for a fifteenth of them (the 100th of 1500), and the median. A value
// that is no number fails the test.
func audioCosines(t *testing.T, a, b []float32, d int) (low, mid float64) {
	t.Helper()
	isNaN := func(v float32) bool { return v != v }
	if slices.ContainsFunc(a, isNaN) || slices.ContainsFunc(b, isNaN) {
		t.Fatal("the encoder's output holds NaN")
	}
	var cs []float64
	for r := 0; r+d <= len(a); r += d {
		cs = append(cs, audioMinCosine(a[r:r+d], b[r:r+d], d))
	}
	slices.Sort(cs)
	return cs[len(cs)/15], cs[len(cs)/2]
}

func halfTestOps(t *testing.T) *towerOps {
	t.Helper()
	ops := newTestTower(t, 16)
	ok := false
	if err := ops.do(func() error { ok = ops.loadHalf(testPTX(), true); return nil }); err != nil {
		t.Fatal(err)
	}
	if !ok {
		t.Fatal("this device runs neither build of gemm_f16_tc80.cu, and it ran tower_base.ptx, which targets compute_75 too")
	}
	return ops
}

// TestUpHalf_chunks: weights longer than one chunk arrive whole, in order, at a length that ends inside a chunk.
func TestUpHalf_chunks(t *testing.T) {
	ops := halfTestOps(t)
	x := randEnc(2*halfChunk+7, 9)
	got := make([]uint16, len(x))
	if err := ops.do(func() error {
		b := ops.upHalf(x)
		defer ops.dev.ReleaseBuf(b)
		return gpu.Download(b, got)
	}); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, toHalf(x)) {
		t.Error("the uploaded f16 values are not the weights'")
	}
}

func TestGemmHalf_matchesHostProduct(t *testing.T) {
	ops := halfTestOps(t)
	for _, s := range [][3]int{{1, 1, 1}, {15, 7, 16}, {17, 9, 17}, {63, 65, 31}, {64, 64, 32}, {65, 63, 33}, {127, 129, 34}, {130, 70, 100}, {257, 128, 64}, {1500, 64, 96}} {
		M, N, K := s[0], s[1], s[2]
		a, w, bias, prior := randEnc(M*K, 1), halfRounded(randEnc(N*K, 2)), randEnc(N, 3), randEnc(M*N, 4)
		ah := halfEven(a)
		for _, tc := range []struct{ bias, add bool }{{false, false}, {true, false}, {true, true}} {
			got := make([]float32, M*N)
			if err := ops.do(func() error {
				defer ops.releaseScratch()
				ab, ob, bb := ops.af(len(a)), ops.af(M*N), Buffer{}
				wb := gpu.NewBufferOf(ops.dev, toHalf(w))
				defer ops.dev.ReleaseBuf(wb)
				if tc.bias {
					bb = ops.af(N)
					if e := gpu.Upload(bb, bias); e != nil {
						return e
					}
				}
				if e := gpu.Upload(ab, a); e != nil {
					return e
				}
				if e := gpu.Upload(ob, prior); e != nil {
					return e
				}
				ops.gemmHalfTo(ab, wb, bb, ob, M, N, K, tc.add)
				if e := ops.finish(); e != nil {
					return e
				}
				return gpu.Download(ob, got)
			}); err != nil {
				t.Fatal(err)
			}
			for m := range M {
				for n := range N {
					want, size := 0.0, 1.0
					for k := range K {
						p := float64(ah[m*K+k]) * float64(w[n*K+k])
						want += p
						size += math.Abs(p)
					}
					if tc.bias {
						want += float64(bias[n])
					}
					if tc.add {
						want += float64(prior[m*N+n])
					}
					if d := math.Abs(float64(got[m*N+n]) - want); !(d <= 1e-5*size) {
						t.Fatalf("%dx%dx%d bias %v add %v: [%d,%d] is %v, want %v", M, N, K, tc.bias, tc.add, m, n, got[m*N+n], want)
					}
				}
			}
		}
	}
}

// TestAttnHalf_matchesFloat64: the f16 attention against the float64 one on the same f16-rounded operands, then each defect planted in it.
func TestAttnHalf_matchesFloat64(t *testing.T) {
	ops := halfTestOps(t)
	const hd = 64
	for _, c := range []struct {
		T, nH  int
		amp    float64
		segs   []int
		defect int
	}{
		{1, 2, 1, nil, 0}, {7, 2, 1, nil, 0}, {63, 2, 2, nil, 0}, {64, 3, 2, nil, 0}, {65, 2, 2, nil, 0}, {300, 4, 2, []int{0, 120, 300}, 0}, {1500, 20, 1.5, nil, 0},
		{700, 4, 2.5, nil, 1}, {33, 3, 0.2, nil, 2}, {700, 4, 1.5, nil, 3},
	} {
		stride := c.nH * hd
		q, k, v := attnData(1, c.T*stride, c.amp), attnData(2, c.T*stride, c.amp), attnData(3, c.T*stride, 1)
		segs := c.segs
		if segs == nil {
			segs = []int{0, c.T}
		}
		worst := func(t *testing.T) float64 {
			got := runAttn(t, ops, q, k, v, c.T, c.nH, hd, 0.125, segs)
			w := 0.0
			for si := 1; si < len(segs); si++ {
				lo, hi := segs[si-1]*stride, segs[si]*stride
				n := segs[si] - segs[si-1]
				var rows []int
				for i := 0; i < n; i += 1 + n/70 {
					rows = append(rows, i)
				}
				rows = append(rows, n-1)
				w = math.Max(w, attnMaxErr(got[lo:hi], attnRef(halfEven(q[lo:hi]), halfEven(k[lo:hi]), halfEven(v[lo:hi]), n, c.nH, hd, 0.125, rows), stride))
			}
			return w
		}
		clean := worst(t)
		t.Logf("%d keys, %d heads: max error %.2e", c.T, c.nH, clean)
		if !(clean <= 1e-3) { // the probabilities' rounding to f16: at most 2^-11 of the largest value
			t.Errorf("%d keys, %d heads: max error %.3e against float64, want <= 1e-3", c.T, c.nH, clean)
		}
		if c.defect != 0 {
			t.Run(fmt.Sprintf("defect %d", c.defect), func(t *testing.T) {
				testgate.SetForTest(t, &towerAttnDefect, c.defect)
				bad := worst(t)
				t.Logf("max error %.2e", bad)
				if !(bad >= 1e-2) {
					t.Errorf("the planted defect leaves the error at %.3e: the test cannot see it", bad)
				}
			})
		}
	}
}

// TestAudioEncoder_halfMatchesF32: the fixture's weights rounded to f16 make the tower take the f16 path by itself, resident and streamed; the fixture's own
// weights, which f16 does not hold, leave it f32.
func TestAudioEncoder_halfMatchesF32(t *testing.T) {
	enc, err := audio.LoadWhisperEncoder("../../../../testdata/whisper-tiny-rand")
	if err != nil {
		t.Skipf("no tiny Whisper fixture: %v", err)
	}
	halfTestOps(t)
	w := enc.Weights()
	if halfHolds(w.Layers) {
		t.Fatal("f16 is said to hold the fixture's f32 weights exactly")
	}
	if w.StoredF16 {
		t.Fatal("the fixture's F32 file is said to store F16")
	}
	w.Layers, w.StoredF16 = slices.Clone(w.Layers), true
	for i := range w.Layers {
		l := &w.Layers[i]
		for _, p := range []*[]float32{&l.QW, &l.KW, &l.VW, &l.OW, &l.FC1W, &l.FC2W} {
			*p = halfRounded(*p)
		}
	}
	feats := audioRandFeats(enc.Cfg.MelBins, 3)
	run := func(streamed bool, ptx PTX, half bool, feats []float32) []float32 {
		t.Helper()
		tw, err := audioTowerFrom(w, streamed, ptx)
		if err != nil {
			t.Fatal(err)
		}
		defer tw.Close()
		if tw.half != half {
			t.Fatalf("the tower's f16 path is %v, want %v (%s)", tw.half, half, tw.Placement())
		}
		out, err := tw.Forward(feats)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	f32only := testPTX()
	f32only.GemmF16TC80, f32only.GemmF16SM75 = nil, nil
	want, got := run(false, f32only, false, feats), run(false, testPTX(), true, feats)
	// Attention makes a few positions of any Whisper encoder move far on a small change, so no fixed limit on the worst one holds. What f16 may cost is
	// what the f32 tower's own output moves when its input is changed by f16's rounding step, at the 100th worst position and in the middle.
	nudged := slices.Clone(feats)
	for i := range nudged {
		nudged[i] *= 1 + float32((i*7919)%3-1)/2048
	}
	f16Low, f16Mid := audioCosines(t, got, want, enc.Cfg.DModel)
	low, mid := audioCosines(t, run(false, f32only, false, nudged), want, enc.Cfg.DModel)
	t.Logf("f16: 100th worst %.8f, median %.8f; f32 on a nudged input: %.8f, %.8f", f16Low, f16Mid, low, mid)
	if !(1-f16Low <= 2*(1-low) && 1-f16Mid <= 2*(1-mid)) {
		t.Errorf("the f16 tower is further from the f32 one (%.8f, median %.8f) than twice what a nudged input moves it (%.8f, median %.8f)", f16Low, f16Mid, low, mid)
	}
	if slices.Equal(got, want) {
		t.Error("the f16 tower's output is the f32 tower's to the bit: the f16 kernel did not run")
	}
	if !slices.Equal(run(true, testPTX(), true, feats), got) {
		t.Error("the streamed f16 tower differs from the resident one")
	}
	// Values f16 holds in a file stored as another type: f16 where the compute_80 build runs, f32 on an older device.
	probe, tc80 := newTestTower(t, 16), false
	if err := probe.do(func() error { tc80 = probe.bindHalf(testPTX().GemmF16TC80); return nil }); err != nil {
		t.Fatal(err)
	}
	w.StoredF16 = false
	out := run(false, testPTX(), tc80, feats)
	if !tc80 && !slices.Equal(out, want) {
		t.Error("a checkpoint not stored as F16 does not give the f32 tower's bits on a device older than compute 8.0")
	}
}
