//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"fmt"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestQ4K_phi3ResidentMatchesCPU: Phi-3
// at --quant q4k on CUDA, at the DEFAULT resident context (the capacity criterion: int8int8 does not
// fit there on the 8 GB card), with gemv_q4k_g32 actually bound, against the CPU q4k path on the H2
// resident test's 141-token filler prompt. The registered bars are relative:
//   - agreement: per-position logit cosine against CPU q4k, median ≥ 0.999;
//   - quality: p10 against f32 no more than 0.01 below CPU q4k's own on the same prompt.
//
// It runs the int8 lane (decoder.SetKQuantNativeOffForTest): the CPU q4k reference keeps the int8 copies of the Q5_K and Q6_K
// tensors, so only that lane can meet the agreement bar. The native lane fails the quality bar on this repeated filler (an open item); its gates are TestKSO1C_realPhi3NonInferiority, TestKSO1C_towardTheFile and,
// for long context, TestKSO1C_longContextQuality.
func TestQ4K_phi3ResidentMatchesCPU(t *testing.T) {
	path := os.Getenv("GOINFER_PHI3_MINI_GGUF")
	if path == "" {
		t.Skip("set GOINFER_PHI3_MINI_GGUF")
	}
	tk, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	tmpl, err := chat.Detect(chat.Meta{ChatTemplate: tk.ChatTemplate(), HasToken: tk.Has})
	if err != nil {
		t.Fatal(err)
	}
	text := strings.Repeat("the ", 110) + "\n\nThe text above is only filler. Now write a long, detailed essay about the history of the printing press."
	ids, err := tk.EncodeSegments(tmpl.RenderSegments("", []chat.Turn{{Role: "user", Content: text}}), false)
	if err != nil {
		t.Fatal(err)
	}

	gm, err := func() (*decoder.Model, error) {
		decoder.SetKQuantNativeOffForTest(true)
		defer decoder.SetKQuantNativeOffForTest(false)
		return decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "q4k"})
	}()
	if err != nil {
		t.Fatalf("cuda load: %v", err)
	}
	defer gm.Close()
	rf := gm.ResidentForwardForTest()
	if rf == nil {
		t.Fatalf("q4k did not build resident at the default context: %s", gm.ResidentDecline())
	}
	r, ok := rf.(*cudaResident)
	if !ok || !r.actG32 || r.gemvQ4K == (Pipeline{}) {
		t.Fatal("resident engaged without per-32 activations and gemv_q4k_g32")
	}
	nQ4K := 0
	for _, Ly := range r.layers {
		for _, w := range []cudaWQ{Ly.q, Ly.k, Ly.v, Ly.o, Ly.g, Ly.u, Ly.d} {
			if w.kind == "q4k" {
				nQ4K++
			}
			if w.kind == "q5k" || w.kind == "q6k" {
				t.Fatalf("a %s weight is bound: the test must run the int8 lane", w.kind)
			}
		}
	}
	if r.lmW.kind == "q5k" || r.lmW.kind == "q6k" {
		t.Fatalf("the head is %s: the test must run the int8 lane", r.lmW.kind)
	}
	if nQ4K == 0 {
		t.Fatal("no projection is on the q4k kernel: the test would measure int8 only")
	}
	t.Logf("resident: context %d positions, %d projections on gemv_q4k_g32, fused per-32: %v", r.ctxCap, nQ4K, r.fuseG32)
	var gl [][]float32
	for p, id := range ids {
		lg, err := rf.Forward(gm.EmbedResidentForTest(id), p)
		if err != nil {
			t.Fatalf("resident forward pos %d: %v", p, err)
		}
		gl = append(gl, slices.Clone(lg))
	}

	cpuLogits := func(opts decoder.Options) [][]float32 {
		m, err := decoder.Load(path, opts)
		if err != nil {
			t.Fatalf("cpu load %+v: %v", opts, err)
		}
		defer m.Close()
		c := m.NewCache(len(ids) + 1)
		out := make([][]float32, len(ids))
		for p, id := range ids {
			lg, err := m.ForwardForTest(id, c)
			if err != nil {
				t.Fatal(err)
			}
			out[p] = slices.Clone(lg)
		}
		return out
	}
	stats := func(name string, a, ref [][]float32) (p10, median float64) {
		cs := make([]float64, len(ids))
		for p := range ids {
			cs[p] = cosine64(a[p], ref[p])
		}
		slices.Sort(cs)
		t.Logf("%s: %d positions, cosine min %.6f p10 %.6f median %.6f", name, len(ids), cs[0], cs[len(cs)/10], cs[len(cs)/2])
		return cs[len(cs)/10], cs[len(cs)/2]
	}
	cpuQ4K, f32 := cpuLogits(decoder.Options{Quant: "q4k"}), cpuLogits(decoder.Options{})
	_, agree := stats("cuda q4k vs cpu q4k", gl, cpuQ4K)
	cudaQ, _ := stats("cuda q4k vs cpu f32", gl, f32)
	cpuQ, _ := stats("cpu q4k vs cpu f32 (same prompt, the baseline)", cpuQ4K, f32)
	if agree < 0.999 {
		t.Errorf("CUDA q4k vs CPU q4k: median cosine %.6f, want >= 0.999", agree)
	}
	if cudaQ < cpuQ-0.01 {
		t.Errorf("CUDA q4k quality p10 %.4f is more than 0.01 below the CPU q4k path's %.4f", cudaQ, cpuQ)
	}
}

// TestQ4KFastPrefill_phi3FidelityAndSpeed compares the fast prefill levers (attn_fused_hd96 and gemm_g32_mma) against the
// exact path on Phi-3-mini at q4k (hd=96, Q4_K/Q5_K/Q6_K): last-row logits cosine (a NaN or Inf fails), argmax agreement
// and 32-token greedy decode agreement (reported), then matched A B B A prefill timings. Speed is asserted at N=512 only
// (9 of 10 pairs faster); N=3900 runs 2 pairs and is reported, not asserted.
func TestQ4KFastPrefill_phi3FidelityAndSpeed(t *testing.T) {
	testgate.RequireHeavy(t)
	path := os.Getenv("GOINFER_PHI3_MINI_GGUF")
	if path == "" {
		t.Skip("set GOINFER_PHI3_MINI_GGUF")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no Phi-3 checkpoint at %s", path)
	}
	g := loadQ4KFastRig(t, path)
	promptFiles := g.promptFiles
	g.fidelity([]q4kFidCell{
		{K: 512, nPrompts: min(5, len(promptFiles)), decSteps: 32},
		{K: 3900, nPrompts: min(2, len(promptFiles)), decSteps: 32},
	}, false)

	for _, tc := range []struct {
		K      int
		pairs  int
		assert bool // false: timings are reported only (too few pairs for the 9-of-10 rule)
	}{
		{512, 10, true},
		{3900, 2, false},
	} {
		ids := decoder.PrefillGateProseIDsForTest(t, g.tk, promptFiles[0], tc.K)[:tc.K]
		g.run(ids, false, false, 0)
		g.run(ids, true, true, 0)

		exactTimes := make([]time.Duration, tc.pairs)
		fastTimes := make([]time.Duration, tc.pairs)
		ratios := make([]float64, tc.pairs)
		faster := 0
		for p := range tc.pairs {
			if p%2 == 0 {
				_, _, exactTimes[p], _, _ = g.run(ids, false, false, 0)
				_, _, fastTimes[p], _, _ = g.run(ids, true, true, 0)
			} else {
				_, _, fastTimes[p], _, _ = g.run(ids, true, true, 0)
				_, _, exactTimes[p], _, _ = g.run(ids, false, false, 0)
			}
			ratios[p] = float64(exactTimes[p]) / float64(fastTimes[p])
			if fastTimes[p] < exactTimes[p] {
				faster++
			}
		}
		medDur := func(ds []time.Duration) time.Duration {
			fs := make([]float64, len(ds))
			for i, d := range ds {
				fs[i] = float64(d)
			}
			return time.Duration(midMedian(fs))
		}
		medE, medF, medR := medDur(exactTimes), medDur(fastTimes), midMedian(ratios)
		t.Logf("ABBA K=%d (%d pairs): exact_med=%v fast_med=%v speedup_med=%.2fx faster=%d/%d (fast_tok_s=%.1f)",
			tc.K, tc.pairs, medE, medF, medR, faster, tc.pairs, float64(tc.K)/medF.Seconds())
		if tc.assert && faster < 9*tc.pairs/10 {
			t.Errorf("K=%d: only %d/%d pairs faster (want >= 9/10)", tc.K, faster, tc.pairs)
		}
	}
}

// TestQ4KFastPrefill_modelFidelity applies the Phi-3 test's fidelity bar to any q4k GGUF: GOINFER_Q4K_FIDELITY_GGUF names
// the model and GOINFER_Q4K_FIDELITY_DEPTHS the prompt depths (comma-separated; "max" is the loaded resident context less
// the decode steps; default "512,1024,max"; "plan" only loads and logs the resident plan). A depth may carry a prompt count
// and a do-nothing-arm count, "K:prompts:null"; by default a cell runs the first five prompts of the prefill gate's set and
// the do-nothing arm on each. Beside the bar it reports that do-nothing arm, the exact path repeated against itself, and
// for a cell that misses the bar it re-runs every prompt with each lever alone so the record can say which lever carries it.
func TestQ4KFastPrefill_modelFidelity(t *testing.T) {
	testgate.RequireHeavy(t)
	path := os.Getenv("GOINFER_Q4K_FIDELITY_GGUF")
	if path == "" {
		t.Skip("set GOINFER_Q4K_FIDELITY_GGUF")
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatalf("no checkpoint at %s", path)
	}
	g := loadQ4KFastRig(t, path)
	t.Logf("PLAN %s: resident context %d positions; %s", path, g.rf.ctxCap, g.m.ResidentContextNote())
	depths := os.Getenv("GOINFER_Q4K_FIDELITY_DEPTHS")
	if depths == "" {
		depths = "512,1024,max"
	}
	if depths == "plan" {
		return
	}
	const decSteps = 32
	var cells []q4kFidCell
	for _, d := range strings.Split(depths, ",") {
		f := strings.Split(strings.TrimSpace(d), ":")
		k, nP := g.rf.ctxCap-decSteps, min(5, len(g.promptFiles))
		if f[0] != "max" {
			if _, err := fmt.Sscan(f[0], &k); err != nil {
				t.Fatalf("GOINFER_Q4K_FIDELITY_DEPTHS: %q: %v", d, err)
			}
		}
		if len(f) > 1 {
			if _, err := fmt.Sscan(f[1], &nP); err != nil || nP < 1 || nP > len(g.promptFiles) {
				t.Fatalf("GOINFER_Q4K_FIDELITY_DEPTHS: %q: prompt count %q", d, f[1])
			}
		}
		nNull := nP
		if len(f) > 2 {
			if _, err := fmt.Sscan(f[2], &nNull); err != nil || nNull < 0 || nNull > nP {
				t.Fatalf("GOINFER_Q4K_FIDELITY_DEPTHS: %q: do-nothing count %q", d, f[2])
			}
		}
		if k+decSteps > g.rf.ctxCap {
			t.Fatalf("depth %d + %d decode steps exceeds the resident context %d", k, decSteps, g.rf.ctxCap)
		}
		cells = append(cells, q4kFidCell{K: k, nPrompts: nP, nNull: nNull, decSteps: decSteps})
	}
	g.fidelity(cells, true)
}

// q4kFastRig is a q4k GGUF loaded resident on CUDA with the fast prefill levers on, shared by the fast-prefill fidelity
// tests.
type q4kFastRig struct {
	t           *testing.T
	m           *decoder.Model
	rf          *cudaResident
	tk          *tokenizer.Tokenizer
	promptFiles []string
}

func loadQ4KFastRig(t *testing.T, path string) *q4kFastRig {
	t.Setenv("GOINFER_CUDA_FAST_PREFILL", "q4k")
	m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "q4k"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	t.Cleanup(func() { m.Close() })
	rf, ok := m.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Fatalf("cuda resident did not engage: %s", m.ResidentDecline())
	}
	if !rf.actG32 {
		t.Fatal("expected actG32 at q4k")
	}
	if err := rf.SetFastPrefillForTest(true, true); err != nil {
		t.Fatalf("SetFastPrefillForTest: %v", err)
	}
	tk, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatalf("tokenizer: %v", err)
	}
	_, promptFiles := decoder.PrefillGatePromptSet()
	if len(promptFiles) == 0 {
		t.Fatal("empty PrefillGatePromptSet")
	}
	return &q4kFastRig{t: t, m: m, rf: rf, tk: tk, promptFiles: promptFiles}
}

// run prefills ids with the given levers and greedy-decodes decodeSteps tokens after it. It returns the last-row logits,
// the decoded tokens, the prefill wall time, and the fast attention and fast GEMM launches the prefill made.
func (g *q4kFastRig) run(ids []int, attn, gemm bool, decodeSteps int) ([]float32, []int, time.Duration, int, int) {
	t, rf, m := g.t, g.rf, g.m
	if err := rf.SetFastPrefillForTest(attn, gemm); err != nil {
		t.Fatalf("SetFastPrefillForTest(%v,%v): %v", attn, gemm, err)
	}
	embs := make([][]float32, len(ids))
	for i, id := range ids {
		embs[i] = m.EmbedResidentForTest(id)
	}
	rf.fastAttnLaunches, rf.fastGemmLaunches = 0, 0
	t0 := time.Now()
	logits, err := rf.PrefillLast(context.Background(), embs, 0)
	dur := time.Since(t0)
	if err != nil {
		t.Fatalf("PrefillLast(N=%d, attn=%v, gemm=%v): %v", len(ids), attn, gemm, err)
	}
	fa, fg := rf.fastAttnLaunches, rf.fastGemmLaunches
	toks := make([]int, 0, decodeSteps)
	if decodeSteps > 0 {
		next := argmaxF32(logits)
		toks = append(toks, next)
		pos := len(ids)
		for step := 1; step < decodeSteps; step++ {
			lg, err := rf.Forward(m.EmbedResidentForTest(next), pos)
			if err != nil {
				t.Fatalf("Forward(pos=%d): %v", pos, err)
			}
			next = argmaxF32(lg)
			toks = append(toks, next)
			pos++
		}
	}
	return slices.Clone(logits), toks, dur, fa, fg
}

// q4kFidCell is one fidelity cell: nPrompts prompts of the prefill gate's set at K tokens, decSteps greedy steps after.
// With fidelity's extra arms, the first nNull prompts also run the do-nothing arm.
type q4kFidCell struct {
	K, nPrompts, nNull, decSteps int
}

// q4kFidArm is one arm's result on one prompt against the exact arm.
type q4kFidArm struct {
	cos, maxAbs        float64
	finite, argMatch   bool
	match, n, firstDiv int
	fastAttn, fastGemm int
	exactArg, armArg   int
}

// compare scores the arm (attn, gemm) on ids against the exact arm's logits and tokens.
func (g *q4kFastRig) compare(ids []int, attn, gemm bool, decSteps int, exact []float32, exactToks []int) q4kFidArm {
	lg, toks, _, fa, fgm := g.run(ids, attn, gemm, decSteps)
	a := q4kFidArm{fastAttn: fa, fastGemm: fgm, firstDiv: -1, n: len(exactToks)}
	var dot, na, nb float64
	for i := range exact {
		fa, fb := float64(exact[i]), float64(lg[i])
		if d := math.Abs(fa - fb); d > a.maxAbs {
			a.maxAbs = d
		}
		dot += fa * fb
		na += fa * fa
		nb += fb * fb
	}
	a.cos = dot / (math.Sqrt(na) * math.Sqrt(nb))
	a.finite = finiteLogits(exact) && finiteLogits(lg) && !math.IsNaN(a.cos) && !math.IsInf(a.cos, 0)
	a.exactArg, a.armArg = argmaxF32(exact), argmaxF32(lg)
	a.argMatch = a.exactArg == a.armArg
	for s := range exactToks {
		if exactToks[s] == toks[s] {
			a.match++
		} else if a.firstDiv < 0 {
			a.firstDiv = s
		}
	}
	return a
}

// fidelity runs each cell and applies the bar: every prompt's fast-arm last-row cosine against the exact arm at least 0.999
// and finite, and its argmax equal to the exact arm's. Decode agreement is reported, not asserted. extra adds the do-nothing
// arm (exact repeated) on every prompt and, for a cell that misses the bar, an attention-only and a GEMM-only arm on every
// prompt of that cell.
func (g *q4kFastRig) fidelity(cells []q4kFidCell, extra bool) {
	t := g.t
	for _, cell := range cells {
		minCos := 1.0
		var worstMaxAbs float64
		argAgree, tokAgree, tokTotal, nonFinite := 0, 0, 0, 0
		exacts := make([][]float32, cell.nPrompts)
		exactToks := make([][]int, cell.nPrompts)
		for pi := range cell.nPrompts {
			ids := decoder.PrefillGateProseIDsForTest(t, g.tk, g.promptFiles[pi], cell.K)[:cell.K]
			eL, eT, eDur, eFA, eFG := g.run(ids, false, false, cell.decSteps)
			if eFA != 0 || eFG != 0 {
				t.Fatalf("exact arm launched fast kernels: fastAttn=%d fastGemm=%d", eFA, eFG)
			}
			exacts[pi], exactToks[pi] = eL, eT
			if extra && pi < cell.nNull {
				z := g.compare(ids, false, false, cell.decSteps, eL, eT)
				fmt.Printf("NULLARM K=%d prompt=%d: exact vs exact cos=%.8f maxAbs=%.4e argmax=%v decode=%d/%d (exact prefill %v)\n",
					cell.K, pi, z.cos, z.maxAbs, z.argMatch, z.match, z.n, eDur)
			}
			a := g.compare(ids, true, true, cell.decSteps, eL, eT)
			if a.fastAttn == 0 || a.fastGemm == 0 {
				t.Fatalf("fast arm did not launch both levers at K=%d: fastAttn=%d fastGemm=%d", cell.K, a.fastAttn, a.fastGemm)
			}
			if !a.finite {
				// min(minCos, NaN) compares false against the bar, so a non-finite result is failed here, by name.
				t.Errorf("K=%d prompt %d: non-finite logits or cosine (cos=%v)", cell.K, pi, a.cos)
				nonFinite++
				continue
			}
			minCos = min(minCos, a.cos)
			worstMaxAbs = max(worstMaxAbs, a.maxAbs)
			if a.argMatch {
				argAgree++
			}
			tokAgree += a.match
			tokTotal += a.n
			fmt.Printf("FIDELITY K=%d prompt=%d: cos=%.8f maxAbs=%.4e argmax=%d/%d match=%v decode=%d/%d firstDiv=%d (fastAttn=%d fastGemm=%d)\n",
				cell.K, pi, a.cos, a.maxAbs, a.exactArg, a.armArg, a.argMatch, a.match, a.n, a.firstDiv, a.fastAttn, a.fastGemm)
		}
		t.Logf("FIDELITY SUMMARY K=%d: prompts=%d minCos=%.8f worstMaxAbs=%.4e argmax=%d/%d decode%d=%d/%d",
			cell.K, cell.nPrompts, minCos, worstMaxAbs, argAgree, cell.nPrompts, cell.decSteps, tokAgree, tokTotal)
		failed := nonFinite > 0
		if minCos < 0.999 {
			t.Errorf("K=%d fidelity minCos=%.8f < 0.999", cell.K, minCos)
			failed = true
		}
		if argAgree < cell.nPrompts-nonFinite {
			t.Errorf("K=%d fidelity argmax=%d/%d (want %d/%d)", cell.K, argAgree, cell.nPrompts, cell.nPrompts, cell.nPrompts)
			failed = true
		}
		if !extra || !failed {
			continue
		}
		for pi := range cell.nPrompts {
			ids := decoder.PrefillGateProseIDsForTest(t, g.tk, g.promptFiles[pi], cell.K)[:cell.K]
			for _, lv := range []struct {
				name       string
				attn, gemm bool
			}{{"attn-only", true, false}, {"gemm-only", false, true}} {
				a := g.compare(ids, lv.attn, lv.gemm, cell.decSteps, exacts[pi], exactToks[pi])
				fmt.Printf("SPLIT K=%d prompt=%d %s: cos=%.8f maxAbs=%.4e finite=%v argmax=%d/%d match=%v decode=%d/%d firstDiv=%d (fastAttn=%d fastGemm=%d)\n",
					cell.K, pi, lv.name, a.cos, a.maxAbs, a.finite, a.exactArg, a.armArg, a.argMatch, a.match, a.n, a.firstDiv, a.fastAttn, a.fastGemm)
			}
		}
	}
}

// finiteLogits reports whether every element of v is neither NaN nor ±Inf.
func finiteLogits(v []float32) bool {
	for _, x := range v {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			return false
		}
	}
	return true
}

// midMedian is the middle value of fs, or the mean of the two middle values for an even count. fs is not modified.
func midMedian(fs []float64) float64 {
	c := slices.Sorted(slices.Values(fs))
	n := len(c)
	if n%2 == 1 {
		return c[n/2]
	}
	return (c[n/2-1] + c[n/2]) / 2
}

// TestFastPrefillQ4K_phi3LoadDefault loads Phi-3 mini at q4k and checks the resident each load builds: by default, and
// with decoder.Options.FastPrefillQ4K (--fast-prefill-q4k, accepted and inert), the fast levers serve above the floor;
// with decoder.Options.ExactPrefill (--exact-prefill) the model's prefill is exact (FastPrefillFloor 0, gemm_g32_mma not
// loaded).
func TestFastPrefillQ4K_phi3LoadDefault(t *testing.T) {
	path := os.Getenv("GOINFER_PHI3_MINI_GGUF")
	if path == "" {
		t.Skip("set GOINFER_PHI3_MINI_GGUF")
	}
	t.Setenv("GOINFER_CUDA_FAST_PREFILL", "")
	for _, tc := range []struct {
		name     string
		opts     decoder.Options
		wantFast bool
	}{
		{"default", decoder.Options{}, true},
		{"--fast-prefill-q4k", decoder.Options{FastPrefillQ4K: true}, true},
		{"--exact-prefill", decoder.Options{ExactPrefill: true}, false},
	} {
		tc.opts.Backend, tc.opts.Quant = "cuda", "q4k"
		m, err := decoder.Load(path, tc.opts)
		if err != nil {
			t.Fatalf("%s: load: %v", tc.name, err)
		}
		r, ok := m.ResidentForwardForTest().(*cudaResident)
		if !ok || !r.actG32 {
			m.Close()
			t.Fatalf("%s: no actG32 CUDA resident", tc.name)
		}
		floor, loaded, note := r.FastPrefillFloor(), r.gemmG32MMALoaded(), r.fusedAttnNote()
		m.Close()
		t.Logf("%s: FastPrefillFloor=%d gemm_g32_mma loaded=%v note=%q", tc.name, floor, loaded, note)
		if tc.wantFast && (floor == 0 || !loaded) {
			t.Errorf("%s: FastPrefillFloor=%d, gemm_g32_mma loaded=%v; want the fast levers", tc.name, floor, loaded)
		}
		if !tc.wantFast && (floor != 0 || loaded) {
			t.Errorf("%s: FastPrefillFloor=%d, gemm_g32_mma loaded=%v; want the exact path", tc.name, floor, loaded)
		}
	}
}
