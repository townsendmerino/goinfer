//go:build cuda

package kernels

import (
	"context"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/aikit/v2/linalg"

	"github.com/townsendmerino/goinfer/backend/cuda/internal/launchgeom"
	"github.com/townsendmerino/goinfer/backend/cuda/internal/wpack"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

// BOUND for TestGemmMMA_vsExact (pre-registered before the kernel's first run). gemm_w4a8_mma and
// gemv_w4a8_rn compute the SAME int8 products against the SAME per-group f16 scales; the only difference is
// the association of the cross-group float sum (§4 L3). gemv_w4a8_rn folds one float FMA per WORD (K/8
// terms); gemm_w4a8_mma folds one per GROUP (K/32 terms), because its MMAs accumulate a group's 32 elements in
// int32 with no rounding. So the new kernel performs 4x fewer float roundings and the test only bounds the
// gap; it does not assume which is more accurate.
//
// THE NUMBER. Summing G terms in two orders differs by roughly eps * sqrt(G) * |result| (f32 eps = 2^-24),
// which is about 3e-6 at the largest production K (18944); the bar is 1e-5 of the OUTPUT SCALE, ~3x margin.
//
// RELATIVE TO max|dst| ACROSS THE OUTPUT, not to each element: a per-element bar can be unmeetable when an
// element cancels to near zero (docs/measurements/prefill-l2l3-phase1-2026-09-05.md §2.1), while the output
// scale cannot.
const gemmMMAMaxRelDelta = 1e-5

// TestGemmMMA_vsExact gates the L3 tensor-core GEMM against gemv_w4a8_rn — the exact path it is
// selected INSTEAD of — over the real production shapes of both bench models.
//
// Shapes are the ones prefill actually launches, not round numbers: S (1.5B) has hidden 1536 and
// inter 8960, so gate/up is N=8960 K=1536 and down is N=1536 K=8960, with the fused q/k/v at
// N=2048 (1536 + 2*256, nKV=2 hd=128). D7 (7B) has hidden 3584 and inter 18944. A kernel that is
// correct on powers of two and wrong on 8960 would ship.
func TestGemmMMA_vsExact(t *testing.T) {
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	dev, err := gc.GetDevice(0)
	if err != nil {
		t.Skipf("no device: %v", err)
	}
	cx, err := dev.Primary()
	if err != nil {
		t.Skipf("primary ctx: %v", err)
	}
	defer cx.Close()
	bg := context.Background()

	rnMod, err := cx.LoadModule(gemvRNPTX)
	if err != nil {
		t.Fatalf("rn module: %v", err)
	}
	fnRN, err := rnMod.Function("gemv_w4a8_rn")
	if err != nil {
		t.Fatalf("rn fn: %v", err)
	}
	mmMod, err := cx.LoadModule(gemmMMAPTX)
	if err != nil {
		t.Fatalf("mma module: %v", err)
	}
	fnMM, err := mmMod.Function("gemm_w4a8_mma")
	if err != nil {
		t.Fatalf("mma fn: %v", err)
	}
	stream := mustStream(t, cx)

	shapes := []struct {
		name string
		N, K int
	}{
		{"S/gate-up", 8960, 1536},
		{"S/down", 1536, 8960},
		{"S/fused-qkv", 2048, 1536},
		{"D7/gate-up", 18944, 3584},
		{"D7/down", 3584, 18944},
		{"odd-N", 1543, 1536}, // N not a multiple of the 64-wide block tile: the write guards
		// A last step partly filled (K%128 = 32, 64, 96), whose scales are not 8-byte aligned.
		{"k-tail 32", 1543, 1568}, {"k-tail 64", 1543, 1600}, {"k-tail 96", 1543, 1632}, {"k-32", 65, 32},
	}
	for _, sh := range shapes {
		t.Run(sh.name, func(t *testing.T) {
			N, K := sh.N, sh.K
			const group = 32
			kw, kg, kd4 := K/8, K/group, K/4
			wf := make([]float32, N*K)
			var s uint32 = 987654321
			for i := range wf {
				s = s*1664525 + 1013904223
				wf[i] = float32(int32(s>>8)%2000-1000) / 1000
			}
			wm := linalg.QuantizeInt4(wf, N, K, group)
			hw, _ := wpack.Pack(&wm)
			dW := mustAlloc[uint32](t, cx, len(hw.Wpk))
			dGs := mustAlloc[uint16](t, cx, len(hw.Ws16))
			dBias := mustAlloc[float32](t, cx, N)
			defer dW.Close()
			defer dGs.Close()
			defer dBias.Close()
			biasH := make([]float32, N)
			for i := range biasH {
				s = s*1664525 + 1013904223
				biasH[i] = float32(int32(s>>8)%200-100) / 1000
			}
			_ = copyHtoD(bg, dW, hw.Wpk)
			_ = copyHtoD(bg, dGs, hw.Ws16)
			_ = copyHtoD(bg, dBias, biasH)

			for _, M := range []int{16, 64, 100, 512} {
				Apk := make([]uint32, M*kd4)
				aSc := make([]float32, M)
				for m := range M {
					af := make([]float32, K)
					for i := range af {
						s = s*1664525 + 1013904223
						af[i] = float32(int32(s>>8)%2000-1000) / 800
					}
					q8, sc := linalg.QuantizeRowsInt8(af, 1, K)
					copy(Apk[m*kd4:(m+1)*kd4], wpack.PackI8(q8, 1, K))
					aSc[m] = sc[0]
				}
				dA := mustAlloc[uint32](t, cx, M*kd4)
				dAs := mustAlloc[float32](t, cx, M)
				dRN := mustAlloc[float32](t, cx, M*N)
				dMM := mustAlloc[float32](t, cx, M*N)
				_ = copyHtoD(bg, dA, Apk)
				_ = copyHtoD(bg, dAs, aSc)

				args := func(dst *gc.Buffer[float32]) []gc.KernelArg {
					return []gc.KernelArg{gc.Arg(dW), gc.Arg(dA), gc.Arg(dGs), gc.Arg(dAs), gc.Arg(dBias),
						gc.ArgValue(int32(N)), gc.ArgValue(int32(kw)), gc.ArgValue(int32(kg)),
						gc.ArgValue(int32(M)), gc.Arg(dst), gc.ArgValue(int32(0))}
				}
				if e := fnRN.LaunchOn(bg, stream, rnCfg(N), args(dRN)...); e != nil {
					t.Fatalf("rn launch: %v", e)
				}
				gx, gy := launchgeom.GemmMMAGrid(N, M)
				mmCfg := gc.LaunchConfig{GridX: gx, GridY: gy, GridZ: 1,
					BlockX: launchgeom.GemmMMAThreads, BlockY: 1, BlockZ: 1, SharedMemBytes: launchgeom.GemmMMAShmem()}
				if e := fnMM.LaunchOn(bg, stream, mmCfg, args(dMM)...); e != nil {
					t.Fatalf("mma launch: %v", e)
				}
				if e := stream.Synchronize(bg); e != nil {
					t.Fatalf("sync: %v", e)
				}
				ref := make([]float32, M*N)
				got := make([]float32, M*N)
				_ = gc.CopyDtoH(bg, ref, dRN)
				_ = gc.CopyDtoH(bg, got, dMM)

				var maxAbs, maxDiff float64
				var worstAt string
				for i := range ref {
					a := math.Abs(float64(ref[i]))
					if a > maxAbs {
						maxAbs = a
					}
					if d := math.Abs(float64(ref[i]) - float64(got[i])); d > maxDiff {
						maxDiff = d
						worstAt = "m=" + itoa(i/N) + " n=" + itoa(i%N)
					}
				}
				rel := maxDiff / maxAbs
				t.Logf("%s M=%-4d: max|delta|=%.3e  max|dst|=%.3e  rel=%.3e (%s)",
					sh.name, M, maxDiff, maxAbs, rel, worstAt)
				if rel > gemmMMAMaxRelDelta {
					t.Errorf("%s M=%d: relative delta %.3e at %s exceeds the pre-registered %.0e",
						sh.name, M, rel, worstAt, gemmMMAMaxRelDelta)
				}
				dA.Close()
				dAs.Close()
				dRN.Close()
				dMM.Close()
			}
		})
	}
}

// tc80Case is one int4 weight matrix and an M-row int8 activation panel on the device, built the way TestGemmMMA_vsExact builds
// its own, with gemv_w4a8_rn's argument list.
type tc80Case struct {
	N, K, M      int
	dW, dA       *gc.Buffer[uint32]
	dGs          *gc.Buffer[uint16]
	dBias, dAs   *gc.Buffer[float32]
	noBias       bool  // launch with a null bias pointer
	accum        int32 // launch's accum argument: 1 adds the result to what dst holds
	closeBuffers func()
}

func newTC80Case(t testing.TB, cx *gc.Context, N, K, M int, seed uint32) *tc80Case {
	t.Helper()
	bg := context.Background()
	s := seed
	next := func() float32 {
		s = s*1664525 + 1013904223
		return float32(int32(s>>8)%2000-1000) / 1000
	}
	wf := make([]float32, N*K)
	for i := range wf {
		wf[i] = next()
	}
	wm := linalg.QuantizeInt4(wf, N, K, 32)
	hw, _ := wpack.Pack(&wm)
	af := make([]float32, M*K)
	for i := range af {
		af[i] = next() * 1.25
	}
	q8, sc := linalg.QuantizeRowsInt8(af, M, K)
	apk := wpack.PackI8(q8, M, K)
	bias := make([]float32, N)
	for i := range bias {
		bias[i] = next() / 10
	}
	c := &tc80Case{N: N, K: K, M: M}
	c.dW = mustAlloc[uint32](t, cx, len(hw.Wpk))
	c.dGs = mustAlloc[uint16](t, cx, len(hw.Ws16))
	c.dBias = mustAlloc[float32](t, cx, N)
	c.dA = mustAlloc[uint32](t, cx, len(apk))
	c.dAs = mustAlloc[float32](t, cx, M)
	for _, e := range []error{copyHtoD(bg, c.dW, hw.Wpk), copyHtoD(bg, c.dGs, hw.Ws16), copyHtoD(bg, c.dBias, bias), copyHtoD(bg, c.dA, apk),
		copyHtoD(bg, c.dAs, sc)} {
		if e != nil {
			t.Fatalf("upload: %v", e)
		}
	}
	c.closeBuffers = func() { c.dW.Close(); c.dGs.Close(); c.dBias.Close(); c.dA.Close(); c.dAs.Close() }
	return c
}

// launch runs a w4a8 kernel with gemv_w4a8_rn's argument list (gemv_w4a8_rn, gemm_w4a8_mma, gemm_w4a8_tc80_bm*) into dst.
func (c *tc80Case) launch(bg context.Context, fn *gc.Function, st *gc.Stream, cfg gc.LaunchConfig, dst *gc.Buffer[float32]) error {
	bias := gc.Arg(c.dBias)
	if c.noBias {
		bias = gc.ArgDevicePtr(0)
	}
	return fn.LaunchOn(bg, st, cfg, gc.Arg(c.dW), gc.Arg(c.dA), gc.Arg(c.dGs), gc.Arg(c.dAs), bias,
		gc.ArgValue(int32(c.N)), gc.ArgValue(int32(c.K/8)), gc.ArgValue(int32(c.K/32)), gc.ArgValue(int32(c.M)),
		gc.Arg(dst), gc.ArgValue(c.accum))
}

func tc80Cfg(N, M int) gc.LaunchConfig {
	bm := launchgeom.GemmTC80Tile(M)
	gx, gy := launchgeom.GemmTC80Grid(N, M, bm)
	return gc.LaunchConfig{GridX: gx, GridY: gy, GridZ: 1, BlockX: launchgeom.GemmTC80Threads, BlockY: 1, BlockZ: 1}
}

func mmaCfg(N, M int) gc.LaunchConfig {
	gx, gy := launchgeom.GemmMMAGrid(N, M)
	return gc.LaunchConfig{GridX: gx, GridY: gy, GridZ: 1, BlockX: launchgeom.GemmMMAThreads, BlockY: 1, BlockZ: 1,
		SharedMemBytes: launchgeom.GemmMMAShmem()}
}

// tc80Kernels loads gemv_w4a8_rn, gemm_w4a8_mma and gemm_w4a8_tc80's module, or skips below sm_80, where that module does not load.
func tc80Kernels(t *testing.T) (cx *gc.Context, fnRN, fnMMA *gc.Function, mod *gc.Module) {
	t.Helper()
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	dev, err := gc.GetDevice(0)
	if err != nil {
		t.Skipf("no device: %v", err)
	}
	if cx, err = dev.Primary(); err != nil {
		t.Skipf("primary ctx: %v", err)
	}
	t.Cleanup(func() { cx.Close() })
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatalf("compute capability: %v", err)
	}
	if major < 8 {
		t.Skipf("gemm_w4a8_tc80 targets compute_80; this device is %d.%d", major, minor)
	}
	// From 8.0 the module must load: a failure here is a broken module, not a device that cannot take it.
	if mod, err = cx.LoadModule(gemmTC80PTX); err != nil {
		t.Fatalf("gemm_w4a8_tc80 does not load on a compute %d.%d device: %v", major, minor, err)
	}
	load := func(ptx []byte, name string) *gc.Function {
		m, err := cx.LoadModule(ptx)
		if err != nil {
			t.Fatalf("%s module: %v", name, err)
		}
		f, err := m.Function(name)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		return f
	}
	return cx, load(gemvRNPTX, "gemv_w4a8_rn"), load(gemmMMAPTX, "gemm_w4a8_mma"), mod
}

// TestGemmTC80_vsExact gates gemm_w4a8_tc80, gemm_w4a8_mma's sm_80 successor. Against gemv_w4a8_rn, the exact path, at
// TestGemmMMA_vsExact's bar; and against gemm_w4a8_mma BIT FOR BIT: the same int32 group dots folded by the same fmas in the
// same order, so the evidence the fast path already has is this kernel's too. Every token tile launchgeom.GemmTC80Tile picks
// is reached, at widths that fill a tile, leave one ragged (17, 49, 100) and span several (130), at an N that is not a
// multiple of the 64-row block, and at each K that leaves the kernel's 128-element k-tile partly filled (K%128 = 32, 64, 96),
// with and without a bias and with accum. Skipped below sm_80.
func TestGemmTC80_vsExact(t *testing.T) {
	cx, fnRN, fnMMA, mod := tc80Kernels(t)
	bg := context.Background()
	st := mustStream(t, cx)
	type shape struct {
		name string
		N, K int
	}
	all := []int{1, 16, 17, 32, 48, 49, 64, 100, 130}
	for _, sh := range []shape{{"gate-up", 17408, 5120}, {"down", 5120, 17408}, {"odd-N", 1543, 1536},
		{"k-tail 32", 1543, 1568}, {"k-tail 64", 1543, 1600}, {"k-tail 96", 1543, 1632}} {
		for _, M := range all {
			checkTC80(t, bg, cx, st, fnRN, fnMMA, mod, sh.name, sh.N, sh.K, M, false, 0)
		}
		t.Logf("%s N=%d K=%d: within %.0e of gemv_w4a8_rn at every tile, and gemm_w4a8_mma's bits from 16 rows", sh.name, sh.N, sh.K,
			gemmMMAMaxRelDelta)
	}
	for _, v := range []struct {
		name   string
		noBias bool
		accum  int32
	}{{"no bias", true, 0}, {"accum", false, 1}, {"no bias, accum", true, 1}} {
		for _, M := range []int{1, 17, 64, 130} {
			checkTC80(t, bg, cx, st, fnRN, fnMMA, mod, v.name, 1543, 1600, M, v.noBias, v.accum)
		}
		t.Logf("%s: within the bar of gemv_w4a8_rn and gemm_w4a8_mma's bits", v.name)
	}
}

// checkTC80 runs gemv_w4a8_rn, gemm_w4a8_tc80 at the tile launchgeom.GemmTC80Tile picks and (from 16 rows) gemm_w4a8_mma on one
// case, into outputs that start from the same values (they matter under accum), and holds tc80 to the exact path's bar and to
// gemm_w4a8_mma's bits. A copy that fails, an output that is not finite, or an all-zero reference fails the test: none may let the
// comparison pass by comparing nothing.
func checkTC80(t *testing.T, bg context.Context, cx *gc.Context, st *gc.Stream, fnRN, fnMMA *gc.Function, mod *gc.Module, name string,
	N, K, M int, noBias bool, accum int32) {
	t.Helper()
	bm := launchgeom.GemmTC80Tile(M)
	fn, err := mod.Function("gemm_w4a8_tc80_bm" + itoa(bm))
	if err != nil {
		t.Fatalf("bm%d: %v", bm, err)
	}
	c := newTC80Case(t, cx, N, K, M, 11)
	defer c.closeBuffers()
	c.noBias, c.accum = noBias, accum
	init := make([]float32, M*N)
	for i := range init {
		init[i] = float32(i%97)/97 - 0.5
	}
	dRN, dTC := mustAlloc[float32](t, cx, M*N), mustAlloc[float32](t, cx, M*N)
	defer func() { dRN.Close(); dTC.Close() }()
	outs := []*gc.Buffer[float32]{dRN, dTC}
	var dMMA *gc.Buffer[float32]
	if M >= 16 { // gemm_w4a8_mma serves from 16 rows
		dMMA = mustAlloc[float32](t, cx, M*N)
		defer dMMA.Close()
		outs = append(outs, dMMA)
	}
	for _, d := range outs {
		if e := copyHtoD(bg, d, init); e != nil {
			t.Fatalf("%s M=%d: upload: %v", name, M, e)
		}
	}
	if e := c.launch(bg, fnRN, st, rnCfg(N), dRN); e != nil {
		t.Fatalf("rn: %v", e)
	}
	if e := c.launch(bg, fn, st, tc80Cfg(N, M), dTC); e != nil {
		t.Fatalf("tc80: %v", e)
	}
	if M >= 16 {
		if e := c.launch(bg, fnMMA, st, mmaCfg(N, M), dMMA); e != nil {
			t.Fatalf("mma: %v", e)
		}
	}
	if e := st.Synchronize(bg); e != nil {
		t.Fatalf("sync: %v", e)
	}
	ref, got, old := make([]float32, M*N), make([]float32, M*N), make([]float32, M*N)
	for i, cp := range []struct {
		h []float32
		d *gc.Buffer[float32]
	}{{ref, dRN}, {got, dTC}, {old, dMMA}} {
		if i == 2 && dMMA == nil {
			break
		}
		if e := gc.CopyDtoH(bg, cp.h, cp.d); e != nil {
			t.Fatalf("%s M=%d: download: %v", name, M, e)
		}
	}
	var maxAbs, maxDiff float64
	bits := 0
	for i := range ref {
		r, g := float64(ref[i]), float64(got[i])
		if math.IsNaN(r) || math.IsInf(r, 0) || math.IsNaN(g) || math.IsInf(g, 0) {
			t.Fatalf("%s M=%d: output %d is not finite (gemv_w4a8_rn %v, tc80 %v)", name, M, i, ref[i], got[i])
		}
		maxAbs = math.Max(maxAbs, math.Abs(r))
		maxDiff = math.Max(maxDiff, math.Abs(r-g))
		if M >= 16 && math.Float32bits(old[i]) != math.Float32bits(got[i]) {
			bits++
		}
	}
	if maxAbs == 0 {
		t.Fatalf("%s M=%d: the exact path's output is all zero; the comparison would hold nothing", name, M)
	}
	if rel := maxDiff / maxAbs; !(rel <= gemmMMAMaxRelDelta) {
		t.Errorf("%s M=%d K=%d: %.3e of the output scale from gemv_w4a8_rn, over the %.0e bar", name, M, K, rel, gemmMMAMaxRelDelta)
	}
	if bits != 0 {
		t.Errorf("%s M=%d K=%d: %d of %d outputs differ from gemm_w4a8_mma's bits", name, M, K, bits, len(got))
	}
}

// TestGemmTC80_speed times gemv_w4a8_rn, gemm_w4a8_mma and gemm_w4a8_tc80 at a 27B hybrid model's projection shapes, a prefill pass
// of M rows each (GOINFER_GEMM_BENCH_M, default 48,128,256), in TOPS: 2*N*K*M over the kernel's time. A measurement, not a guard:
// run it under the timing lock on an otherwise idle device. Each timed launch reads its own copy of the weights, rotating through at
// least gemmBenchColdBytes of them, so the weights stream from memory as a prefill's do layer after layer instead of sitting in L2.
// The arms run interleaved, rn mma tc80 tc80 mma rn, and each shape's line records the box's load average and free memory at its
// start (a cell started under load is void, and re-run).
func TestGemmTC80_speed(t *testing.T) {
	testgate.RequireMeasure(t)
	cx, fnRN, fnMMA, mod := tc80Kernels(t)
	bg := context.Background()
	st := mustStream(t, cx)
	Ms := []int{48, 128, 256}
	if v := os.Getenv("GOINFER_GEMM_BENCH_M"); v != "" {
		Ms = Ms[:0]
		for _, f := range strings.Split(v, ",") {
			m, err := strconv.Atoi(strings.TrimSpace(f))
			if err != nil || m <= 0 {
				t.Fatalf("GOINFER_GEMM_BENCH_M=%q", v)
			}
			Ms = append(Ms, m)
		}
	}
	sync := func() {
		if e := st.Synchronize(bg); e != nil {
			t.Fatalf("sync: %v", e)
		}
	}
	for _, M := range Ms {
		fnTC, err := mod.Function("gemm_w4a8_tc80_bm" + itoa(launchgeom.GemmTC80Tile(M)))
		if err != nil {
			t.Fatal(err)
		}
		var tRN, tMMA, tTC time.Duration
		var ops float64
		for _, sh := range []struct {
			name string
			N, K int
		}{
			{"ffn gate/up", 17408, 5120},
			{"ffn down", 5120, 17408},
			{"deltanet qkv", 10240, 5120},
			{"deltanet z", 6144, 5120},
			{"out", 5120, 6144},
			{"attn q+gate", 12288, 5120},
			{"attn k / v", 1024, 5120},
		} {
			load := benchBoxState(cx)
			copies := max(2, (gemmBenchColdBytes+sh.N*sh.K/2-1)/(sh.N*sh.K/2))
			cases := make([]*tc80Case, copies)
			for i := range cases {
				cases[i] = newTC80Case(t, cx, sh.N, sh.K, M, uint32(7+i))
			}
			dst := mustAlloc[float32](t, cx, M*sh.N)
			time1 := func(fn *gc.Function, cfg gc.LaunchConfig) time.Duration {
				for i := range copies {
					if e := cases[i].launch(bg, fn, st, cfg, dst); e != nil {
						t.Fatalf("warm-up launch: %v", e)
					}
				}
				sync()
				reps := max(20, 2*copies)
				t0 := time.Now()
				for i := range reps {
					if e := cases[i%copies].launch(bg, fn, st, cfg, dst); e != nil {
						t.Fatalf("launch: %v", e)
					}
				}
				sync()
				return time.Since(t0) / time.Duration(reps)
			}
			rnA, mmaA, tcA := time1(fnRN, rnCfg(sh.N)), time1(fnMMA, mmaCfg(sh.N, M)), time1(fnTC, tc80Cfg(sh.N, M))
			tcB, mmaB, rnB := time1(fnTC, tc80Cfg(sh.N, M)), time1(fnMMA, mmaCfg(sh.N, M)), time1(fnRN, rnCfg(sh.N))
			rn, mma, tc := (rnA+rnB)/2, (mmaA+mmaB)/2, (tcA+tcB)/2
			o := 2 * float64(sh.N) * float64(sh.K) * float64(M)
			tops := func(d time.Duration) float64 { return o / d.Seconds() / 1e12 }
			t.Logf("%-14s N=%5d K=%5d M=%3d: rn %5.1f  mma %5.1f  tc80 %5.1f TOPS (tc80 passes %5.1f/%5.1f; %d weight copies; %s)", sh.name,
				sh.N, sh.K, M, tops(rn), tops(mma), tops(tc), tops(tcA), tops(tcB), copies, load)
			tRN, tMMA, tTC, ops = tRN+rn, tMMA+mma, tTC+tc, ops+o
			dst.Close()
			for _, c := range cases {
				c.closeBuffers()
			}
		}
		t.Logf("all seven, M=%d: rn %.1f  mma %.1f  tc80 %.1f TOPS", M, ops/tRN.Seconds()/1e12, ops/tMMA.Seconds()/1e12, ops/tTC.Seconds()/1e12)
	}
}

// gemmBenchColdBytes is how many bytes of weight copies TestGemmTC80_speed rotates through per shape: several times any L2 these
// kernels run beside, so no timed launch finds its weights cached.
const gemmBenchColdBytes = 256 << 20

// benchBoxState is the load average, free host memory and free device memory a timed cell starts under, for its record (""
// parts where /proc or the driver has none).
func benchBoxState(cx *gc.Context) string {
	gpu := ""
	if free, total, err := cx.MemInfo(); err == nil {
		gpu = fmt.Sprintf(", device %.1f of %.1f GiB free", float64(free)/(1<<30), float64(total)/(1<<30))
	}
	la, _ := os.ReadFile("/proc/loadavg")
	free := ""
	if mi, err := os.ReadFile("/proc/meminfo"); err == nil {
		for _, line := range strings.Split(string(mi), "\n") {
			if strings.HasPrefix(line, "MemAvailable:") {
				free = strings.Join(strings.Fields(line)[1:], " ")
			}
		}
	}
	f := strings.Fields(string(la))
	if len(f) > 0 {
		return "load " + f[0] + ", " + free + " available" + gpu
	}
	return free + " available" + gpu
}
