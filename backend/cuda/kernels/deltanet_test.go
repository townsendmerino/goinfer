//go:build cuda

package kernels

import (
	"context"
	"math"
	"math/rand"
	"slices"
	"testing"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/goinfer/internal/runtime/hybridattn"
)

// The whole Gated-DeltaNet mixer chain on CUDA vs the CPU reference, at REAL head geometry,
// driven for enough tokens that a drifting state shows.
//
// Five kernels run CHAINED — each consumes the previous one's real device output, not the CPU's —
// so this gates the composition the resident runner will execute rather than five isolated
// primitives. That is the A′ zero-copy post-mortem's lesson recorded verbatim in this package:
// "isolation proves the primitive, never the composition." Each stage is scored separately so a
// failure names the culprit instead of the chain.
//
// WHY THIS STARTS AT delta_conv AND THE WEBGPU TEST DID NOT. WebGPU's causal conv IS the Mamba-2 conv, already
// gated there. CUDA has no Mamba-2 conv kernel to reuse, so delta_conv is new code and has to be gated from
// its own input. That is why the capture hook grew a `mixed` slot.
//
// WHY COMPARE TO THE CPU AND NOT TO HF. The CPU recurrence is already gated against transformers'
// torch_recurrent_gated_delta_rule, so this makes the chain kernel ≡ CPU ≡ HF. A reference written
// here would be a second unvalidated implementation of the thing under test.
//
// WHY MANY STEPS. The conv ring and the matrix state both COMPOUND. A recurrence can agree at step
// 1 and be visibly wrong at step 50; a single-step check catches neither a ring-slide bug nor a
// state-decay bug.
func TestDeltaNetKernels_cpuParity(t *testing.T) {
	// Qwen3.8-27B's real DeltaNet geometry. `hidden` is small on purpose: it sizes only the
	// projections, which these kernels do not perform (they are ordinary GEMVs), while the head
	// dims size the recurrence, which they do.
	g := chainGeom{hk: 128, hv: 128, nk: 16, nv: 48, eps: 1e-5, betaScale: 1, gnormEps: 1e-5}
	checkChain(t, "qwen3.8-27b", runDeltaNetChain(t, g))
}

// Olmo Hybrid-7B's real DeltaNet geometry (hk 96 ≠ hv 192, nk = nv = 30), with both of its settings: the write gate widened
// to [0, 2) (NegEigval) and the output norm at 1e-5 beside the model's 1e-6 (ONormEps). The test requires the output norm's
// mean square within 10x of its epsilon, where 1e-5 against 1e-6 is visible at this test's bars; at larger magnitudes it is
// not. Each setting is then dropped on the kernel side, and the stage that reads it must go red.
func TestDeltaNetKernels_cpuParity_olmoHybrid(t *testing.T) {
	g := chainGeom{hk: 96, hv: 192, nk: 30, nv: 30, eps: 1e-6, negEigval: true, oNormEps: 1e-5, betaScale: 2, gnormEps: 1e-5}
	w := runDeltaNetChain(t, g)
	t.Logf("olmo-hybrid-7b: the output norm's input mean square, median over steps %.3g (the epsilon is 1e-5)", w.coreMS)
	if w.coreMS > 1e-4 || w.coreMS < 1e-6 {
		t.Errorf("the output norm's mean square %.3g is not within 10x of 1e-5: the epsilon plant below would test nothing", w.coreMS)
	}
	checkChain(t, "olmo-hybrid-7b", w)

	for _, pl := range []struct {
		name  string
		g     chainGeom
		stage string
	}{
		{"NegEigval dropped (beta scale 1)", func() chainGeom { h := g; h.betaScale = 1; return h }(), "delta_gates"},
		{"ONormEps dropped (the norm at 1e-6)", func() chainGeom { h := g; h.gnormEps = 1e-6; return h }(), "delta_gnorm"},
	} {
		pw := runDeltaNetChain(t, pl.g)
		for _, st := range pw.stages {
			if st.name == pl.stage {
				red := st.cos < chainCosBar || st.rel > chainRelBar
				t.Logf("plant %q: %s worst cosine=%.9f worst maxAbs/rms=%.3g, red=%v", pl.name, st.name, st.cos, st.rel, red)
				if !red {
					t.Errorf("plant %q is not red on %s: the chain cannot see that setting", pl.name, pl.stage)
				}
			}
		}
	}
}

// The chain's bars. f32 vs f32 on the same summation order: the only legitimate differences are the CPU's float64 norm
// accumulators and the fast-math intrinsics (__expf/__logf) the kernels use where the CPU calls libm. The plan's kill criterion
// says a recurrence that drifts is worse than no kernel — do NOT loosen these without finding why.
const chainCosBar, chainRelBar = 0.999999, 1e-3

// chainGeom is one run of the DeltaNet chain: the CPU reference's geometry and settings (eps, negEigval, oNormEps), and the two
// kernel arguments that carry those settings on the device (betaScale, gnormEps), which a plant sets apart from the reference.
type chainGeom struct {
	hk, hv, nk, nv      int
	eps                 float64
	negEigval           bool
	oNormEps            float64
	betaScale, gnormEps float32
}

type chainStage struct {
	name string
	cos  float64
	rel  float64
}

type chainResult struct {
	stages []chainStage
	coreMS float64 // the median over steps of the output norm's input mean square
}

func checkChain(t *testing.T, label string, w chainResult) {
	t.Helper()
	for _, st := range w.stages {
		t.Logf("  %s %-11s worst cosine=%.9f worst maxAbs/rms=%.3g", label, st.name, st.cos, st.rel)
		if st.cos < chainCosBar || st.rel > chainRelBar {
			t.Errorf("%s: %s drifts from the CPU reference: worst cosine=%.9f worst maxAbs/rms=%.3g", label, st.name, st.cos, st.rel)
		}
	}
}

func runDeltaNetChain(t *testing.T, g chainGeom) chainResult {
	t.Helper()
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit failed (no driver): %v", err)
	}
	dev, err := gc.GetDevice(0)
	if err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	cctx, err := dev.Primary()
	if err != nil {
		t.Skipf("no primary context: %v", err)
	}
	defer cctx.Close()
	bg := context.Background()
	mod, err := cctx.LoadModule(deltaNetPTX)
	if err != nil {
		t.Fatalf("JIT deltanet.ptx: %v", err)
	}
	fn := func(name string) *gc.Function {
		f, e := mod.Function(name)
		if e != nil {
			t.Fatalf("Function(%s): %v", name, e)
		}
		return f
	}
	kConv, kGates := fn("delta_conv"), fn("delta_gates")
	kNorm, kRule, kGNorm := fn("delta_norm"), fn("delta_rule"), fn("delta_gnorm")

	hk, hv, nk, nv := g.hk, g.hv, g.nk, g.nv
	rep := nv / nk
	const (
		convK  = 4
		hidden = 64
		steps  = 64
	)
	keyDim, valueDim := nk*hk, nv*hv
	convDim := 2*keyDim + valueDim
	qScale := float32(1 / math.Sqrt(float64(hk)))

	rng := rand.New(rand.NewSource(11))
	rnd := func(n int, scale float64) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = float32(rng.NormFloat64() * scale)
		}
		return s
	}
	// CPU side: a whole DeltaNet layer, so the values reaching the kernels are the reference's own.
	convW, dtBias := rnd(convDim*convK, 0.5), rnd(nv, 0.1)
	negExpA, normW := negExpRef(rnd(nv, 0.5)), rnd(hv, 0.1)
	cw, cst := hybridattn.NewDeltaNet(convK, hk, hv, nk, nv, hidden,
		rnd(convDim*hidden, 0.05), rnd(valueDim*hidden, 0.05), rnd(nv*hidden, 0.05), rnd(nv*hidden, 0.05),
		convW, dtBias, negExpA, normW, rnd(hidden*valueDim, 0.05))
	cw.Params.NegEigval, cw.Params.ONormEps = g.negEigval, g.oNormEps

	var capMixed, capConv, capGateIn, capBG, capPre, capGated, capZ []float32
	hybridattn.SetDeltaCapHook(func(mixed, conv, gateIn, bg, pre, gated, z []float32) {
		capMixed, capConv, capGateIn, capBG, capPre, capGated, capZ = mixed, conv, gateIn, bg, pre, gated, z
	})
	defer hybridattn.SetDeltaCapHook(nil)

	// Device buffers persist across steps exactly as the resident runner would hold them — which
	// is what makes this a drift test rather than 64 independent single-step checks.
	alloc := func(n int) *gc.Buffer[float32] {
		b, e := allocBuffer[float32](cctx, n)
		if e != nil {
			t.Fatalf("Alloc(%d): %v", n, e)
		}
		return b
	}
	up := func(v []float32) *gc.Buffer[float32] {
		b := alloc(len(v))
		if e := copyHtoD(bg, b, v); e != nil {
			t.Fatalf("H2D: %v", e)
		}
		return b
	}
	dMixed, dConv := alloc(convDim), alloc(convDim)
	dConvW, dWin := up(convW), up(make([]float32, (convK-1)*convDim)) // zeroed ring, like hybridattn.NewDeltaState
	dBt, dAt := alloc(nv), alloc(nv)
	dDt, dNegA, dNormW := up(dtBias), up(negExpA), up(normW)
	dHeadP := alloc(nv * 2)
	dQn, dKn := alloc(keyDim), alloc(keyDim)
	dState := up(make([]float32, nv*hv*hk)) // zeroed, like hybridattn.NewDeltaState
	dCore, dZ, dGated := alloc(valueDim), alloc(valueDim), alloc(valueDim)
	for _, b := range []*gc.Buffer[float32]{dMixed, dConv, dConvW, dWin, dBt, dAt, dDt, dNegA,
		dNormW, dHeadP, dQn, dKn, dState, dCore, dZ, dGated} {
		defer b.Close()
	}
	stream, err := cctx.NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	down := func(b *gc.Buffer[float32], n int) []float32 {
		out := make([]float32, n)
		if e := gc.CopyDtoH(bg, out, b); e != nil {
			t.Fatalf("D2H: %v", e)
		}
		return out
	}

	worst := []chainStage{{name: "delta_conv", cos: 1}, {name: "delta_gates", cos: 1},
		{name: "delta_rule", cos: 1}, {name: "delta_gnorm", cos: 1}}
	var coreMS []float64

	for step := range steps {
		hybridattn.DeltaNetStep(rnd(hidden, 1.0), cw, hidden, g.eps, cst)
		if capPre == nil {
			t.Fatal("capture hook never fired — the gate would be vacuous")
		}
		for _, c := range []struct {
			dst *gc.Buffer[float32]
			src []float32
		}{{dMixed, capMixed}, {dBt, capGateIn[:nv]}, {dAt, capGateIn[nv:]}, {dZ, capZ}} {
			if e := copyHtoD(bg, c.dst, c.src); e != nil {
				t.Fatalf("H2D step %d: %v", step, e)
			}
		}
		launch := func(f *gc.Function, cfg gc.LaunchConfig, args ...gc.KernelArg) {
			if e := f.LaunchOn(bg, stream, cfg, args...); e != nil {
				t.Fatalf("launch step %d: %v", step, e)
			}
		}
		launch(kConv, gc.LaunchConfig1D(convDim, 256),
			gc.Arg(dMixed), gc.Arg(dConvW), gc.Arg(dWin), gc.Arg(dConv),
			gc.ArgValue(int32(convDim)), gc.ArgValue(int32(convK)))
		launch(kGates, gc.LaunchConfig1D(nv, 64),
			gc.Arg(dBt), gc.Arg(dAt), gc.Arg(dDt), gc.Arg(dNegA), gc.Arg(dHeadP), gc.ArgValue(int32(nv)), gc.ArgValue(g.betaScale))
		launch(kNorm, gc.LaunchConfig{GridX: uint32(nk), GridY: 1, GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1, SharedMemBytes: 2 * 128 * 4},
			gc.Arg(dConv), gc.Arg(dQn), gc.Arg(dKn),
			gc.ArgValue(int32(nk)), gc.ArgValue(int32(hk)), gc.ArgValue(int32(keyDim)), gc.ArgValue(qScale))
		launch(kRule, deltaRuleCfg(nv, hk, hv),
			gc.Arg(dQn), gc.Arg(dKn), gc.Arg(dConv), gc.Arg(dHeadP), gc.Arg(dState), gc.Arg(dCore),
			gc.ArgValue(int32(nv)), gc.ArgValue(int32(hk)), gc.ArgValue(int32(hv)),
			gc.ArgValue(int32(rep)), gc.ArgValue(int32(2*keyDim)))
		launch(kGNorm, gc.LaunchConfig{GridX: uint32(nv), GridY: 1, GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1, SharedMemBytes: 128 * 4},
			gc.Arg(dCore), gc.Arg(dZ), gc.Arg(dNormW), gc.Arg(dGated),
			gc.ArgValue(int32(nv)), gc.ArgValue(int32(hv)), gc.ArgValue(g.gnormEps))
		if e := stream.Synchronize(bg); e != nil {
			t.Fatalf("sync step %d: %v", step, e)
		}

		var ms float64
		for _, v := range capPre {
			ms += float64(v) * float64(v)
		}
		coreMS = append(coreMS, ms/float64(len(capPre)))

		for i, c := range []struct {
			want []float32
			got  []float32
		}{
			{capConv, down(dConv, convDim)},
			{capBG, down(dHeadP, nv*2)},
			{capPre, down(dCore, valueDim)},
			{capGated, down(dGated, valueDim)},
		} {
			cos, maxAbs := cosF32(c.want, c.got)
			var ss float64
			for _, v := range c.want {
				ss += float64(v) * float64(v)
			}
			// Relative to RMS, not absolute: |core| grows with the state, so a fixed absolute
			// bound would tighten silently over the run.
			rel := maxAbs / math.Sqrt(ss/float64(len(c.want)))
			if cos < worst[i].cos {
				worst[i].cos = cos
			}
			if rel > worst[i].rel {
				worst[i].rel = rel
			}
		}
	}
	slices.Sort(coreMS)
	t.Logf("DeltaNet mixer chain vs CPU on CUDA, %d steps at REAL geometry (nk=%d nv=%d hk=%d hv=%d, beta scale %g, norm eps %g):",
		steps, nk, nv, hk, hv, g.betaScale, g.gnormEps)
	return chainResult{stages: worst, coreMS: coreMS[len(coreMS)/2]}
}

// deltaRuleCfg is the launch dnetParams.ruleCfg gives delta_rule: a block holds consecutive state rows of one value head.
func deltaRuleCfg(nv, hk, hv int) gc.LaunchConfig {
	rows := min(hv&-hv, 32)
	cfg := gc.LaunchConfig1D(nv*hv, rows)
	cfg.SharedMemBytes = uint32(4 * (rows*(hk+1) + 2*hk))
	return cfg
}

// delta_rule, run once a step, leaves the same bits as delta_rule_rows scanning the same steps in one launch: the state a
// prompt's prefill hands to decode is the state decode would have made. The shapes are the real models' (16, 32 and 48 value
// heads of 128x128, Olmo Hybrid's 96x192) and the tiny fixtures' (a value head dim under a warp).
func TestDeltaRule_equalsRowsScan(t *testing.T) {
	dev, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	cx, bg := dev.Context(), context.Background()
	mod, err := cx.LoadModule(deltaNetPTX)
	if err != nil {
		t.Fatalf("JIT deltanet.ptx: %v", err)
	}
	one, err := mod.Function("delta_rule")
	if err != nil {
		t.Fatal(err)
	}
	scan, err := mod.Function("delta_rule_rows")
	if err != nil {
		t.Fatal(err)
	}
	stream := mustStream(t, cx)
	rng := rand.New(rand.NewSource(53))
	const M = 5
	for _, sh := range []struct{ nk, nv, hk, hv int }{
		{16, 16, 128, 128}, {16, 32, 128, 128}, {16, 48, 128, 128}, {30, 30, 96, 192}, {2, 4, 16, 16}, {4, 4, 8, 16}, {2, 4, 8, 8},
	} {
		keyDim, valueDim, rep := sh.nk*sh.hk, sh.nv*sh.hv, sh.nv/sh.nk
		convDim, nState := 2*keyDim+valueDim, valueDim*sh.hk
		rnd := func(n int, scale float64) []float32 {
			v := make([]float32, n)
			for i := range v {
				v[i] = float32(rng.NormFloat64() * scale)
			}
			return v
		}
		up := func(v []float32) *gc.Buffer[float32] {
			b := mustAlloc[float32](t, cx, len(v))
			if e := copyHtoD(bg, b, v); e != nil {
				t.Fatal(e)
			}
			return b
		}
		unit := 1 / math.Sqrt(float64(sh.hk))
		q, k, v := rnd(M*keyDim, unit), rnd(M*keyDim, unit), rnd(M*convDim, 1)
		headP, st0 := make([]float32, M*sh.nv*2), rnd(nState, 0.1)
		for i := 0; i < len(headP); i += 2 {
			headP[i], headP[i+1] = float32(rng.Float64()), float32(0.5+0.5*rng.Float64())
		}
		ints := func(vs ...int) (a []gc.KernelArg) {
			for _, x := range vs {
				a = append(a, gc.ArgValue(int32(x)))
			}
			return a
		}
		run := func(f *gc.Function, cfg gc.LaunchConfig, bufs []*gc.Buffer[float32], tail []gc.KernelArg) {
			var a []gc.KernelArg
			for _, b := range bufs {
				a = append(a, gc.Arg(b))
			}
			if e := f.LaunchOn(bg, stream, cfg, append(a, tail...)...); e != nil {
				t.Fatal(e)
			}
			if e := stream.Synchronize(bg); e != nil {
				t.Fatal(e)
			}
		}
		down := func(b *gc.Buffer[float32], n int) []float32 {
			out := make([]float32, n)
			if e := gc.CopyDtoH(bg, out, b); e != nil {
				t.Fatal(e)
			}
			return out
		}
		sRows, yRows := up(st0), mustAlloc[float32](t, cx, M*valueDim)
		run(scan, gc.LaunchConfig1D(valueDim, 128), []*gc.Buffer[float32]{up(q), up(k), up(v), up(headP), sRows, yRows},
			ints(sh.nv, sh.hk, sh.hv, rep, 2*keyDim, keyDim, convDim, M))
		wantY := down(yRows, M*valueDim)

		sOne, yOne := up(st0), mustAlloc[float32](t, cx, valueDim)
		for m := range M {
			run(one, deltaRuleCfg(sh.nv, sh.hk, sh.hv), []*gc.Buffer[float32]{up(q[m*keyDim : (m+1)*keyDim]), up(k[m*keyDim : (m+1)*keyDim]),
				up(v[m*convDim : (m+1)*convDim]), up(headP[m*sh.nv*2 : (m+1)*sh.nv*2]), sOne, yOne},
				ints(sh.nv, sh.hk, sh.hv, rep, 2*keyDim))
			if i, ok := firstBitDiff(wantY[m*valueDim:(m+1)*valueDim], down(yOne, valueDim)); !ok {
				t.Errorf("%+v step %d: output %d differs from delta_rule_rows", sh, m, i)
			}
		}
		if i, ok := firstBitDiff(down(sRows, nState), down(sOne, nState)); !ok {
			t.Errorf("%+v: state %d differs from delta_rule_rows after %d steps", sh, i, M)
		}
	}
}

// firstBitDiff reports whether two equal-length vectors hold the same bits, and where they first do not.
func firstBitDiff(a, b []float32) (int, bool) {
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return i, false
		}
	}
	return 0, true
}

// negExpRef mirrors hybridattn.NegExpAFromLog: the CPU weights store −exp(A_log), precomputed at load.
func negExpRef(aLog []float32) []float32 {
	out := make([]float32, len(aLog))
	for i, v := range aLog {
		out[i] = float32(-math.Exp(float64(v)))
	}
	return out
}

func cosF32(a, b []float32) (cos, maxAbs float64) {
	var dot, na, nb float64
	for i := range a {
		x, y := float64(a[i]), float64(b[i])
		dot += x * y
		na += x * x
		nb += y * y
		if d := math.Abs(x - y); d > maxAbs {
			maxAbs = d
		}
	}
	if na == 0 || nb == 0 {
		return 1, maxAbs
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb)), maxAbs
}

// delta_norm on its own, including the degenerate head the chain test cannot reach: a head whose
// conv output is exactly zero. silu(0) is 0, so an all-zero head is reachable, and there the two
// plausible spellings of the norm diverge completely rather than subtly — rsqrtf(0) is +inf and
// poisons every downstream state entry with NaN, while the reference's sqrt(1/(0+1e-6)) is a
// finite 1000 applied to a zero vector.
//
// This exists because the same mutation was tried on the WebGPU side and the drift test did NOT
// catch it: at ordinary magnitudes 1e-6 is far below f32 resolution. Carrying the epsilon in a
// kernel comment without a test that fails when it is removed is a claim, not a guarantee.
func TestDeltaNorm_zeroHead(t *testing.T) {
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit failed: %v", err)
	}
	dev, err := gc.GetDevice(0)
	if err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	cctx, err := dev.Primary()
	if err != nil {
		t.Skipf("no primary context: %v", err)
	}
	defer cctx.Close()
	bg := context.Background()
	mod, err := cctx.LoadModule(deltaNetPTX)
	if err != nil {
		t.Fatalf("JIT: %v", err)
	}
	kNorm, err := mod.Function("delta_norm")
	if err != nil {
		t.Fatalf("Function: %v", err)
	}

	const nk, hk = 16, 128
	const keyDim = nk * hk
	qScale := float32(1 / math.Sqrt(float64(hk)))
	rng := rand.New(rand.NewSource(7))
	conv := make([]float32, 2*keyDim)
	for i := range conv {
		conv[i] = float32(rng.NormFloat64())
	}
	for i := range hk { // head 0's q all zero (the +inf case); head 1's k denormal-small
		conv[i] = 0
		conv[keyDim+hk+i] = 1e-7
	}

	dConv, e1 := allocBuffer[float32](cctx, len(conv))
	dQn, e2 := allocBuffer[float32](cctx, keyDim)
	dKn, e3 := allocBuffer[float32](cctx, keyDim)
	if e1 != nil || e2 != nil || e3 != nil {
		t.Fatalf("alloc: %v %v %v", e1, e2, e3)
	}
	defer dConv.Close()
	defer dQn.Close()
	defer dKn.Close()
	if err := copyHtoD(bg, dConv, conv); err != nil {
		t.Fatalf("H2D: %v", err)
	}
	stream, err := cctx.NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	cfg := gc.LaunchConfig{GridX: nk, GridY: 1, GridZ: 1, BlockX: 128, BlockY: 1, BlockZ: 1, SharedMemBytes: 2 * 128 * 4}
	if err := kNorm.LaunchOn(bg, stream, cfg, gc.Arg(dConv), gc.Arg(dQn), gc.Arg(dKn),
		gc.ArgValue(int32(nk)), gc.ArgValue(int32(hk)), gc.ArgValue(int32(keyDim)), gc.ArgValue(qScale)); err != nil {
		t.Fatalf("launch: %v", err)
	}
	if err := stream.Synchronize(bg); err != nil {
		t.Fatalf("sync: %v", err)
	}
	gotQ, gotK := make([]float32, keyDim), make([]float32, keyDim)
	if e := gc.CopyDtoH(bg, gotQ, dQn); e != nil {
		t.Fatalf("D2H: %v", e)
	}
	if e := gc.CopyDtoH(bg, gotK, dKn); e != nil {
		t.Fatalf("D2H: %v", e)
	}

	for _, c := range []struct {
		name  string
		got   []float32
		off   int
		scale float32
	}{{"q", gotQ, 0, qScale}, {"k", gotK, keyDim, 1}} {
		for h := range nk {
			seg := c.got[h*hk : (h+1)*hk]
			for i, v := range seg {
				if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
					t.Fatalf("%s head %d element %d is %v — the epsilon is not doing its job", c.name, h, i, v)
				}
			}
			// Against the CPU normalizer itself, not a reimplementation of it.
			want := hybridattn.L2NormScaled(conv[c.off+h*hk:c.off+(h+1)*hk], c.scale)
			cos, maxAbs := cosF32(want, seg)
			if h == 0 && c.name == "q" { // the zero head: cosine is undefined, absolute is what matters
				if maxAbs > 1e-6 {
					t.Errorf("zero head: want all-zero output, maxAbs=%.3g", maxAbs)
				}
				continue
			}
			if cos < 0.999999 || maxAbs > 1e-5 {
				t.Errorf("%s head %d: cosine=%.9f maxAbs=%.3g", c.name, h, cos, maxAbs)
			}
		}
	}
	t.Logf("delta_norm vs L2NormScaled over %d heads incl. a zero head and a 1e-7 head: clean", nk)
}
