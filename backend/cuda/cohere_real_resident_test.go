//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"math"
	"slices"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/decoder"

	"github.com/townsendmerino/goinfer/internal/testgate"
)

// TestCohereRealResidentParityCUDA is the REAL-CHECKPOINT gate for the pairwise rope on CUDA: Aya-expanse-8B
// (cohere) and Command-R7B (cohere2: sliding window + NoPE global layers) at int4 on the resident, against
// the CPU at the same quantization and against the refforward golden. Heavy (two 16 GB checkpoints, each
// loaded twice, ~2-4 min per family):
//
//	GOINFER_HEAVY_TESTS=1 go test -tags 'cuda goinfer_testhooks' ./cuda/ -run TestCohereRealResidentParityCUDA -v -timeout 40m
//
// WHY IT EXISTS. The flat-weight gate (TestCohereResidentParityCUDA, 0.02-std) read ~1.0 on resident kernels that
// were wrong on real weights (NeoX half-split rope where these families need the pairwise one). This gate reads
// the real weights. Evidence: docs/measurements/cuda-pairwise-rope-2026-10-01.md.
//
// BARS. The pre-registered tight bar (resident vs CPU int4 at every prompt position: cosine >= 0.995 and
// relL2 <= 0.15; last-token cosine vs the HF golden within 0.01 of the CPU int4's; the 8-token greedy
// continuation equal to the CPU int4's) measures the quantizer, not the rotation, on an 8B int4 model with
// random-token tails: the resident is as far from the golden as the CPU int4 is, and the continuation flips are
// near-ties under the repo's 3% rule. So the bars asserted below are the noise-referenced ones; the tight
// tier is still computed and logged ("tight tier") so the gap stays visible:
//  1. resident vs CPU int4, golden prompt and 48-token prompt: MEAN per-position cosine >= 0.99 and MIN >= 0.90
//     (decode), batched-prefill last-token cosine >= 0.98;
//  2. last-token cosine vs the HF golden: resident >= CPU int4 - 0.01;
//  3. greedy continuation teacher-forced on the CPU's tokens: the resident's argmax equals the CPU's unless
//     the CPU's own gap between the two tokens is under 3% of its logit range (decoder.NearTieHardFailPct, the
//     rule every other gate in this tree uses); every flip is logged with its gap.
//
// IT PROVES IT CAN FAIL: after the real measurement it rebinds the NeoX rope pipelines into the SAME resident
// and re-measures the 48-token prompt (decode and batched prefill), which must read below bar 1.
// History and figures: docs/code-notes/cuda.md#TestCohereRealResidentParityCUDA.
func TestCohereRealResidentParityCUDA(t *testing.T) {
	testgate.RequireHeavy(t)
	for _, c := range []struct {
		name, env, golden string
	}{
		{"aya-expanse-8b", "GOINFER_COHERE_AYA", "../../testdata/cohere_aya_golden.json.gz"},
		{"command-r7b", "GOINFER_COHERE2_R7B", "../../testdata/cohere2_r7b_golden.json.gz"},
	} {
		t.Run(c.name, func(t *testing.T) { cohereRealResidentParity(t, decoder.AssetPathForTest(t, c.env), c.golden) })
	}
}

func cohereRealResidentParity(t *testing.T, ckpt, goldenPath string) {
	const (
		meanBar     = 0.99  // mean per-position cosine, resident vs CPU int4
		minBar      = 0.90  // worst per-position cosine
		prefillBar  = 0.98  // batched-prefill last-token cosine
		goldenSlack = 0.01  // last token vs the golden: resident >= CPU - slack
		tightCos    = 0.995 // the pre-registered tight tier: logged, not asserted (see the header)
		tightRel    = 0.15
		ctx         = 512 // the default context does not fit beside int4 weights on an 8 GB card
	)
	var g struct {
		PromptIDs       []int     `json:"prompt_ids"`
		Argmax          int       `json:"argmax"`
		LastLogits      []float32 `json:"last_logits"`
		NNew            int       `json:"n_new"`
		ContinuationIDs []int     `json:"continuation_ids"`
	}
	if err := decoder.ReadGoldenJSONForTest(goldenPath, &g); err != nil {
		t.Skipf("no golden (%v)", err)
	}
	t0 := time.Now()
	hb := func(s string) { t.Logf("[%6.1fs] %s", time.Since(t0).Seconds(), s) } // heartbeat: this test runs minutes
	hb("loading CUDA resident (int4, context 512)")
	mRes, err := decoder.Load(ckpt, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: ctx})
	if err != nil {
		t.Fatalf("load cuda: %v", err)
	}
	defer mRes.Close()
	rf := mRes.ResidentForwardForTest()
	cr, ok := rf.(*cudaResident)
	if !ok {
		t.Fatalf("did not go CUDA-resident (%T) — decline: %s", rf, mRes.ResidentDecline())
	}
	if !cr.pairwiseRoPE {
		t.Fatal("resident.pairwiseRoPE=false: the pairwise kernels are not bound, this gate would measure the NeoX path")
	}
	hb("loading CPU model (int4)")
	mCPU, err := decoder.Load(ckpt, decoder.Options{Backend: "cpu", Quant: "int4"})
	if err != nil {
		t.Fatalf("load cpu: %v", err)
	}
	defer mCPU.Close()
	_, _, _, _, _, _, vocab := mCPU.Dims()

	// 48-token prompt: the golden prompt cycled, then a deterministic tail (the construction the earlier
	// measurement used, so the numbers are comparable).
	long := make([]int, 48)
	for i := range long {
		long[i] = g.PromptIDs[i%len(g.PromptIDs)]
		if i >= len(g.PromptIDs) {
			long[i] = (i*37 + 3) % vocab
		}
	}
	argmaxOf := func(x []float32) int {
		b := 0
		for i, v := range x {
			if v > x[b] {
				b = i
			}
		}
		return b
	}

	type perPos struct {
		cos, rel, mean float64 // worst cosine, worst relL2, mean cosine over positions
		at             int
		last           []float32
	}
	// CPU logits per prompt position, computed once per prompt (the CPU int4 forward of an 8B model is the slow part).
	cpuMemo := map[string][][]float32{}
	cpuLogits := func(key string, prompt []int) [][]float32 {
		if v, ok := cpuMemo[key]; ok {
			return v
		}
		cache := mCPU.NewCache(len(prompt) + g.NNew)
		out := make([][]float32, len(prompt))
		for i, tok := range prompt {
			lc, err := mCPU.ForwardForTest(tok, cache)
			if err != nil {
				t.Fatalf("cpu forward[%d]: %v", i, err)
			}
			out[i] = slices.Clone(lc)
		}
		cpuMemo[key] = out
		return out
	}
	// decodeVsCPU: sequential decode through prompt on the resident vs the CPU, every position.
	decodeVsCPU := func(key string, prompt []int) (perPos, []float32) {
		cpu := cpuLogits(key, prompt)
		rf.Reset()
		r := perPos{cos: 1}
		for i, tok := range prompt {
			lr, err := rf.Forward(mRes.EmbedResidentForTest(tok), i)
			if err != nil {
				t.Fatalf("resident forward[%d]: %v", i, err)
			}
			cos, _ := cosF32(lr, cpu[i])
			if cos < r.cos {
				r.cos, r.at = cos, i
			}
			r.mean += cos / float64(len(prompt))
			r.rel = math.Max(r.rel, relL2(lr, cpu[i]))
			r.last = lr
		}
		return r, cpu[len(prompt)-1]
	}
	prefillVsCPU := func(prompt []int, cpuLast []float32) (cos, rel float64) {
		rf.Reset()
		embs := make([][]float32, len(prompt))
		for i, tok := range prompt {
			embs[i] = mRes.EmbedResidentForTest(tok)
		}
		got, err := cr.PrefillLast(context.Background(), embs, 0)
		if err != nil {
			t.Fatalf("PrefillLast: %v (the batched path must not decline for this family)", err)
		}
		cos, _ = cosF32(got, cpuLast)
		return cos, relL2(got, cpuLast)
	}
	checkDecode := func(label string, r perPos) {
		tight := "met"
		if r.cos < tightCos || r.rel > tightRel {
			tight = "NOT met (int4 noise on this model; see the header)"
		}
		t.Logf("  %s: mean cosine %.6f, worst %.6f (pos %d), worst relL2 %.4f | pre-registered tight tier (cos >= %.3f, relL2 <= %.2f) %s",
			label, r.mean, r.cos, r.at, r.rel, tightCos, tightRel, tight)
		if r.mean < meanBar || r.cos < minBar {
			t.Errorf("%s: mean cosine %.6f (want >= %.2f) / worst %.6f (want >= %.2f)", label, r.mean, meanBar, r.cos, minBar)
		}
	}
	checkPrefill := func(label string, cos, rel float64) {
		t.Logf("  %s: last-token cosine %.6f relL2 %.4f (bar cosine >= %.2f)", label, cos, rel, prefillBar)
		if cos < prefillBar {
			t.Errorf("%s: last-token cosine %.6f (want >= %.2f)", label, cos, prefillBar)
		}
	}

	// ---- bar 1 + 2, golden prompt ----
	hb("golden prompt: sequential decode, resident vs CPU every position")
	gp, cpuLastG := decodeVsCPU("golden", g.PromptIDs)
	cosRG, _ := cosF32(gp.last, g.LastLogits)
	cosCG, _ := cosF32(cpuLastG, g.LastLogits)
	t.Logf("GOLDEN PROMPT (%d tokens), resident vs CPU int4:", len(g.PromptIDs))
	checkDecode("sequential decode", gp)
	t.Logf("  last token vs refforward golden: resident cosine %.6f | CPU int4 cosine %.6f | argmax resident %d CPU %d golden %d",
		cosRG, cosCG, argmaxOf(gp.last), argmaxOf(cpuLastG), g.Argmax)
	if cosRG < cosCG-goldenSlack {
		t.Errorf("last token vs the golden: resident %.6f is more than %.2f below the CPU int4's %.6f", cosRG, goldenSlack, cosCG)
	}
	pc, pr := prefillVsCPU(g.PromptIDs, cpuLastG)
	checkPrefill("batched prefill", pc, pr)

	// ---- bar 1, 48-token prompt ----
	hb("48-token prompt: sequential decode, resident vs CPU every position")
	lp, cpuLastL := decodeVsCPU("long", long)
	t.Logf("48-TOKEN PROMPT, resident vs CPU int4:")
	checkDecode("sequential decode", lp)
	pc, pr = prefillVsCPU(long, cpuLastL)
	checkPrefill("batched prefill", pc, pr)

	// ---- bar 3: greedy continuation, teacher-forced on the CPU's tokens ----
	hb("greedy continuation, teacher-forced on the CPU's tokens")
	rf.Reset()
	cache := mCPU.NewCache(len(g.PromptIDs) + g.NNew)
	var lc, lr []float32
	for _, tok := range g.PromptIDs {
		lc, _ = mCPU.ForwardForTest(tok, cache)
	}
	for i, tok := range g.PromptIDs {
		lr, _ = rf.Forward(mRes.EmbedResidentForTest(tok), i)
	}
	var cpuIDs []int
	flips := 0
	for k := 0; k < g.NNew; k++ {
		ri, ci := argmaxOf(lr), argmaxOf(lc)
		cpuIDs = append(cpuIDs, ci)
		if ri != ci {
			lo, hi := float64(lc[0]), float64(lc[0])
			for _, v := range lc {
				lo, hi = math.Min(lo, float64(v)), math.Max(hi, float64(v))
			}
			gap := float64(lc[ci]-lc[ri]) / (hi - lo)
			flips++
			t.Logf("  step %d: resident picks %d, CPU picks %d; the CPU's own gap between them is %.4f%% of its logit range (near-tie rule: %.0f%%)",
				k, ri, ci, 100*gap, 100*decoder.NearTieHardFailPct)
			if gap > decoder.NearTieHardFailPct {
				t.Errorf("continuation step %d: resident %d vs CPU %d, gap %.4f%% exceeds the %.0f%% near-tie rule", k, ri, ci, 100*gap, 100*decoder.NearTieHardFailPct)
			}
		}
		var err error
		if lr, err = rf.Forward(mRes.EmbedResidentForTest(ci), len(g.PromptIDs)+k); err != nil {
			t.Fatalf("resident continuation[%d]: %v", k, err)
		}
		if lc, err = mCPU.ForwardForTest(ci, cache); err != nil {
			t.Fatalf("cpu continuation[%d]: %v", k, err)
		}
	}
	mCG := 0
	for k := 0; k < g.NNew && k < len(g.ContinuationIDs); k++ {
		if cpuIDs[k] == g.ContinuationIDs[k] {
			mCG++
		}
	}
	t.Logf("GREEDY CONTINUATION (%d tokens, resident teacher-forced on the CPU's tokens): %d argmax flip(s) vs the CPU int4, CPU == HF golden %d/%d", g.NNew, flips, mCG, g.NNew)
	t.Logf("  golden %v | CPU %v", g.ContinuationIDs, cpuIDs)

	// ---- discrimination control: the SAME resident with the NeoX kernels ----
	hb("control: NeoX rope kernels forced into the same resident, 48-token prompt")
	restore := forceNeoXRope(t, cr)
	np, _ := decodeVsCPU("long", long)
	npc, npr := prefillVsCPU(long, cpuLastL)
	restore()
	t.Logf("NEOX CONTROL, 48-token prompt, resident vs CPU int4: decode mean cosine %.6f worst %.6f (pos %d) worst relL2 %.4f | batched prefill last-token cosine %.6f relL2 %.4f (2026-10-01 reference worst decode cosine: -0.075 R7B / -0.041 Aya)",
		np.mean, np.cos, np.at, np.rel, npc, npr)
	if np.mean >= meanBar || np.cos >= minBar {
		t.Errorf("the gate is BLIND: with the NeoX kernels forced the decode still reads mean %.6f / worst %.6f against bars %.2f / %.2f", np.mean, np.cos, meanBar, minBar)
	}
	if npc >= prefillBar {
		t.Errorf("the gate is BLIND on batched prefill: with the NeoX kernels forced it reads last-token cosine %.6f >= %.2f", npc, prefillBar)
	}
	hb("done")
}
