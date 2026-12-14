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

// TestPF7_Phi3FastPrefillFidelityAndSpeed measures fidelity (logits cosine, argmax agreement,
// 32-token greedy decode continuity) and matched A B B A prefill speed on Phi-3-mini q4k
// (hd=96, Q4_K/Q5_K/Q6_K) for the fast prefill levers (attn_fused_hd96 + gemm_g32_mma) vs exact.
func TestPF7_Phi3FastPrefillFidelityAndSpeed(t *testing.T) {
	testgate.RequireHeavy(t)
	path := os.Getenv("GOINFER_PHI3_MINI_GGUF")
	if path == "" {
		t.Skip("set GOINFER_PHI3_MINI_GGUF")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no Phi-3 checkpoint at %s", path)
	}
	t.Setenv("GOINFER_CUDA_FAST_PREFILL", "1")
	m, err := decoder.Load(path, decoder.Options{Backend: "cuda", Quant: "q4k"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	rf, ok := m.ResidentForwardForTest().(*cudaResident)
	if !ok {
		t.Fatal("cuda resident did not engage")
	}
	if !rf.actG32 {
		t.Fatal("expected actG32 on Phi-3 q4k")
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

	argmax := func(v []float32) int {
		best := 0
		for i := 1; i < len(v); i++ {
			if v[i] > v[best] {
				best = i
			}
		}
		return best
	}
	cosSim := func(a, b []float32) (cos, maxAbs float64) {
		var dot, na, nb float64
		for i := range a {
			fa, fb := float64(a[i]), float64(b[i])
			if d := math.Abs(fa - fb); d > maxAbs {
				maxAbs = d
			}
			dot += fa * fb
			na += fa * fa
			nb += fb * fb
		}
		return dot / (math.Sqrt(na) * math.Sqrt(nb)), maxAbs
	}
	runPrefillAndDecode := func(ids []int, attn, gemm bool, decodeSteps int) ([]float32, []int, time.Duration, int, int) {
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
			next := argmax(logits)
			toks = append(toks, next)
			pos := len(ids)
			for step := 1; step < decodeSteps; step++ {
				lg, err := rf.Forward(m.EmbedResidentForTest(next), pos)
				if err != nil {
					t.Fatalf("Forward(pos=%d): %v", pos, err)
				}
				next = argmax(lg)
				toks = append(toks, next)
				pos++
			}
		}
		return slices.Clone(logits), toks, dur, fa, fg
	}

	for _, cell := range []struct {
		K        int
		nPrompts int
		decSteps int
	}{
		{512, min(5, len(promptFiles)), 32},
		{3900, min(2, len(promptFiles)), 32},
	} {
		minCos := 1.0
		var worstMaxAbs float64
		argAgree, tokAgree, tokTotal := 0, 0, 0
		for pi := range cell.nPrompts {
			ids := decoder.PrefillGateProseIDsForTest(t, tk, promptFiles[pi], cell.K)[:cell.K]
			exactLogits, exactToks, _, eFA, eFG := runPrefillAndDecode(ids, false, false, cell.decSteps)
			if eFA != 0 || eFG != 0 {
				t.Fatalf("exact arm launched fast kernels: fastAttn=%d fastGemm=%d", eFA, eFG)
			}
			fastLogits, fastToks, _, fFA, fFG := runPrefillAndDecode(ids, true, true, cell.decSteps)
			if fFA == 0 || fFG == 0 {
				t.Fatalf("fast arm did not launch both levers at K=%d: fastAttn=%d fastGemm=%d", cell.K, fFA, fFG)
			}
			cos, maxAbs := cosSim(exactLogits, fastLogits)
			minCos = min(minCos, cos)
			worstMaxAbs = max(worstMaxAbs, maxAbs)
			eArg, fArg := argmax(exactLogits), argmax(fastLogits)
			if eArg == fArg {
				argAgree++
			}
			firstDiv, matchCount := -1, 0
			for s := range exactToks {
				tokTotal++
				if exactToks[s] == fastToks[s] {
					tokAgree++
					matchCount++
				} else if firstDiv < 0 {
					firstDiv = s
				}
			}
			fmt.Printf("FIDELITY K=%d prompt=%d: cos=%.8f maxAbs=%.4e argmax=%d/%d match=%v decode=%d/%d firstDiv=%d (fastAttn=%d fastGemm=%d)\n",
				cell.K, pi, cos, maxAbs, eArg, fArg, eArg == fArg, matchCount, len(exactToks), firstDiv, fFA, fFG)
		}
		t.Logf("FIDELITY SUMMARY K=%d: prompts=%d minCos=%.8f worstMaxAbs=%.4e argmax=%d/%d decode32=%d/%d",
			cell.K, cell.nPrompts, minCos, worstMaxAbs, argAgree, cell.nPrompts, tokAgree, tokTotal)
		if minCos < 0.999 {
			t.Errorf("K=%d fidelity minCos=%.8f < 0.999", cell.K, minCos)
		}
		if argAgree < cell.nPrompts {
			t.Errorf("K=%d fidelity argmax=%d/%d (want %d/%d)", cell.K, argAgree, cell.nPrompts, cell.nPrompts, cell.nPrompts)
		}
	}

	for _, tc := range []struct {
		K     int
		pairs int
	}{
		{512, 10},
		{3900, 2},
	} {
		ids := decoder.PrefillGateProseIDsForTest(t, tk, promptFiles[0], tc.K)[:tc.K]
		runPrefillAndDecode(ids, false, false, 0)
		runPrefillAndDecode(ids, true, true, 0)

		exactTimes := make([]time.Duration, tc.pairs)
		fastTimes := make([]time.Duration, tc.pairs)
		ratios := make([]float64, tc.pairs)
		faster := 0
		for p := range tc.pairs {
			if p%2 == 0 {
				_, _, exactTimes[p], _, _ = runPrefillAndDecode(ids, false, false, 0)
				_, _, fastTimes[p], _, _ = runPrefillAndDecode(ids, true, true, 0)
			} else {
				_, _, fastTimes[p], _, _ = runPrefillAndDecode(ids, true, true, 0)
				_, _, exactTimes[p], _, _ = runPrefillAndDecode(ids, false, false, 0)
			}
			ratios[p] = float64(exactTimes[p]) / float64(fastTimes[p])
			if fastTimes[p] < exactTimes[p] {
				faster++
			}
		}
		sortDur := func(ds []time.Duration) time.Duration {
			c := slices.Clone(ds)
			slices.Sort(c)
			return c[len(c)/2]
		}
		sortF := func(fs []float64) float64 {
			c := slices.Clone(fs)
			slices.Sort(c)
			return c[len(c)/2]
		}
		medE, medF, medR := sortDur(exactTimes), sortDur(fastTimes), sortF(ratios)
		t.Logf("ABBA K=%d (%d pairs): exact_med=%v fast_med=%v speedup_med=%.2fx faster=%d/%d (fast_tok_s=%.1f)",
			tc.K, tc.pairs, medE, medF, medR, faster, tc.pairs, float64(tc.K)/medF.Seconds())
		if tc.pairs >= 10 && faster < 9 {
			t.Errorf("K=%d: only %d/%d pairs faster (want >= 9/10)", tc.K, faster, tc.pairs)
		}
	}
}
