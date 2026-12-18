//go:build darwin && goinfer_testhooks

package metal

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/fidelity"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// The registered criteria of docs/measurements/pf10-steel-vs-fused-gate-2026-12-18/README.md: attention_prefill_steel_hd96 (candidate)
// against attention_prefill_fused (the "exact" arm of package fidelity), each scored against the CPU f32 reference.
var (
	kernelGateCrit      = fidelity.Criteria{AgreeMarginPts: 1, KLMargin: 0.10, Alpha: 0.05}
	kernelGateAmbiguous = fidelity.Criteria{AgreeMarginPts: 2, KLMargin: 0.25, Alpha: 0.05}
	kernelGateShortKs   = []int{256, 512, 1024}
)

const kernelGateDeepK = 3900

// kernelGateArms is one document at one depth: the reference's logits and each kernel's, position by position.
type kernelGateArms struct{ ref, steel, fused [][]float32 }

// scorePositions scores an arm's logits against the reference's, position by position.
func scorePositions(ref, got [][]float32) []fidelity.Position {
	ps := make([]fidelity.Position, len(got))
	for i := range got {
		agree, _, hard := decoder.NearTieArgmaxForTest(ref[i], got[i])
		ps[i] = fidelity.Position{Agree: agree, HardFlip: hard, KL: decoder.KLDivergenceForTest(ref[i], got[i])}
	}
	return ps
}

// addArms appends one depth's positions to a document's prompt. The document is the sampling unit: its short depths are nested
// prefixes of one text, so they are one prompt, not three.
func addArms(p *fidelity.Prompt, a kernelGateArms) {
	p.Candidate = append(p.Candidate, scorePositions(a.ref, a.steel)...)
	p.Exact = append(p.Exact, scorePositions(a.ref, a.fused)...)
}

// gradeKernelGate is the registered rule. Each condition is graded on its own and both must pass, so neither depth range can average the
// other's loss away. AMBIGUOUS is a miss with hard flips inside their bound and every other bound inside kernelGateAmbiguous.
func gradeKernelGate(short, deep fidelity.Cell) (verdict string, vs map[string]fidelity.Verdict, err error) {
	vs = map[string]fidelity.Verdict{}
	pass, near := true, true
	for _, c := range []fidelity.Cell{short, deep} {
		v, err := fidelity.NonInferior([]fidelity.Cell{c}, kernelGateCrit)
		if err != nil {
			return "", nil, err
		}
		w, err := fidelity.NonInferior([]fidelity.Cell{c}, kernelGateAmbiguous)
		if err != nil {
			return "", nil, err
		}
		vs[c.Name] = v
		pass, near = pass && v.Pass, near && w.Pass
	}
	switch {
	case pass:
		return "PASS", vs, nil
	case near:
		return "AMBIGUOUS", vs, nil
	}
	return "FAIL", vs, nil
}

// TestKernelGate_selfCheck runs the gate's own scoring and rule on made-up logits, 20 documents at the registered position counts: a kernel
// as good as today's passes, and a worse one does not, whether it is worse at both depth ranges or at only one.
func TestKernelGate_selfCheck(t *testing.T) {
	const docs, pos, vocab, trials = 20, 64, 48, 20
	rng := rand.New(rand.NewPCG(10, 96))
	row := func(sd float64) []float32 {
		v := make([]float32, vocab)
		for i := range v {
			v[i] = float32(sd * rng.NormFloat64())
		}
		return v
	}
	plus := func(a, b []float32, k float64) []float32 {
		v := slices.Clone(a)
		for i := range v {
			v[i] += float32(k * float64(b[i]))
		}
		return v
	}
	// arms makes both kernels err from the reference mostly in common, as the first gate's did; klScale is the steel arm's KL over the fused arm's.
	arms := func(klScale float64) kernelGateArms {
		var a kernelGateArms
		sd := 0.03 * math.Exp(0.3*rng.NormFloat64()) // documents differ in difficulty
		for range pos {
			ref, common := row(3), row(sd)
			ref[rng.IntN(vocab)] += 12 // a clear top token at most positions
			a.ref = append(a.ref, ref)
			a.fused = append(a.fused, plus(plus(ref, common, 1), row(sd), 0.1))
			a.steel = append(a.steel, plus(plus(ref, common, math.Sqrt(klScale)), row(sd), 0.1*math.Sqrt(klScale)))
		}
		return a
	}
	// lost is the share of the steel arm's positions at 3,900 whose agreement is dropped; flip marks one of them a hard flip.
	gate := func(shortKL, deepKL, lost float64, flip bool) string {
		short, deep := fidelity.Cell{Name: "short"}, fidelity.Cell{Name: "deep"}
		for d := range docs {
			var ps, pd fidelity.Prompt
			for range kernelGateShortKs {
				addArms(&ps, arms(shortKL))
			}
			addArms(&pd, arms(deepKL))
			for i := range pd.Candidate {
				if rng.Float64() < lost {
					pd.Candidate[i].Agree = false
				}
			}
			if flip && d == 0 {
				pd.Candidate[0].HardFlip = true
			}
			short.Prompts, deep.Prompts = append(short.Prompts, ps), append(deep.Prompts, pd)
		}
		v, vs, err := gradeKernelGate(short, deep)
		if err != nil {
			t.Fatal(err)
		}
		if testing.Verbose() {
			t.Logf("KL short %.2fx deep %.2fx lost %.2f flip %v: %s (short %.3f, UCB %.3f; deep %.3f, UCB %.3f)", shortKL, deepKL, lost, flip, v,
				vs["short"].Pooled.KLRatio, vs["short"].Pooled.KLRatioUCB, vs["deep"].Pooled.KLRatio, vs["deep"].Pooled.KLRatioUCB)
		}
		return v
	}
	for _, c := range []struct {
		name        string
		short, deep float64
		lost        float64
		flip        bool
		want        string
	}{
		{"equal", 1, 1, 0, false, "PASS"},
		{"better", 0.8, 0.8, 0, false, "PASS"},
		{"worse only at 3,900", 1, 1.18, 0, false, "AMBIGUOUS"},
		{"worse only at the short depths", 1.18, 1, 0, false, "AMBIGUOUS"},
		{"much worse only at 3,900", 1, 1.5, 0, false, "FAIL"},
		{"much worse everywhere", 1.5, 1.5, 0, false, "FAIL"},
		{"4 points less agreement only at 3,900", 1, 1, 0.04, false, "FAIL"},
		{"one hard flip today's kernel does not make", 1, 1, 0, true, "FAIL"},
	} {
		t.Run(c.name, func(t *testing.T) {
			got := map[string]int{}
			for range trials {
				got[gate(c.short, c.deep, c.lost, c.flip)]++
			}
			if got[c.want] != trials {
				t.Errorf("verdicts %v over %d gates, want all %s", got, trials, c.want)
			}
		})
	}
}

// TestKernelGate_promptsLongEnough checks that every set C document reaches the deepest prompt without repeating its text.
func TestKernelGate_promptsLongEnough(t *testing.T) {
	tk, err := tokenizer.LoadGGUF(phi3GatePath(t))
	if err != nil {
		t.Fatal(err)
	}
	files := decoder.PrefillGatePromptSetFor("c")
	for _, f := range files {
		if n := len(decoder.PrefillGateProseIDsForTest(t, tk, f, 1)); n < kernelGateDeepK {
			t.Errorf("%s: %d tokens, want at least %d", f, n, kernelGateDeepK)
		}
	}
	if len(files) != 20 {
		t.Errorf("%d documents, want 20", len(files))
	}
}

func phi3GatePath(t *testing.T) string {
	t.Helper()
	path := os.ExpandEnv("$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf")
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no checkpoint at %s", path)
	}
	return path
}

// TestSteelVsFusedGate is the registered run (the README named at the top of this file). It prints no score before every prompt has run, and
// writes each position's score to $PF10_POSITIONS. References come from TestPrefillGateReference with GOINFER_PREFILL_GATE_PROMPTS=c.
//
//	GOINFER_HEAVY_TESTS=1 PF10_POSITIONS=... go test -tags goinfer_testhooks -run '^TestSteelVsFusedGate$' -v -timeout 2h ./backend/metal/
func TestSteelVsFusedGate(t *testing.T) {
	if os.Getenv("GOINFER_HEAVY_TESTS") == "" {
		t.Skip("set GOINFER_HEAVY_TESTS=1 (Phi-3 mini on Metal, and the set C references)")
	}
	posPath := os.Getenv("PF10_POSITIONS")
	if posPath == "" {
		t.Fatal("set PF10_POSITIONS to the file the scores are written to")
	}
	t.Setenv("GOINFER_METAL_FAST_PREFILL_FLOOR", "0")
	t.Setenv("GOINFER_METAL_ATTN_FA", "0") // decode after the prompt on the plain kernel in both arms, as in the first gate
	path := phi3GatePath(t)
	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatal(err)
	}
	tk, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	files := decoder.PrefillGatePromptSetFor("c")
	prompts := make([][]int, len(files))
	for i, f := range files {
		prompts[i] = decoder.PrefillGateProseIDsForTest(t, tk, f, kernelGateDeepK)[:kernelGateDeepK]
	}
	depths := append(slices.Clone(kernelGateShortKs), kernelGateDeepK)
	refPath := func(K, d int) string {
		return filepath.Join(refDirFor(home, "c"), fmt.Sprintf("P3M-K%d-p%d.bin", K, d))
	}
	for _, K := range depths { // every reference is checked before either kernel runs
		for d := range prompts {
			if id, why := decoder.PrefillRefIdentityForTest(refPath(K, d), prompts[d][:K]); id != decoder.RefIdentityVerified {
				t.Fatalf("VOID: reference %s does not vouch for its prompt: %v %s", refPath(K, d), id, why)
			}
		}
	}
	m, err := decoder.Load(path, decoder.Options{Backend: "metal", Quant: "q4k", ResidentContext: metalCtxCapDefault})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	rf, ok := m.ResidentForwardForTest().(*metalResident)
	if !ok || !rf.r.q4kLane || !rf.r.prefillOK || rf.r.prefillGeom().hd != 96 {
		t.Fatal("VOID: not Phi-3 mini resident on the q4k lane with the batched pass")
	}
	prev := prefillSteelAttnOff
	t.Cleanup(func() { prefillSteelAttnOff = prev })
	// seed is the batched pass over ids on one kernel, every layer's launch checked.
	seed := func(ids []int, steel bool) []float32 {
		prefillSteelAttnOff = !steel
		embs := make([][]float32, len(ids))
		for i, id := range ids {
			embs[i] = m.EmbedResidentForTest(id)
		}
		prefillAttnRanForTest = map[string]int{}
		lg, err := rf.PrefillLast(context.Background(), embs, 0)
		ran := prefillAttnRanForTest
		prefillAttnRanForTest = nil
		if err != nil {
			t.Fatalf("PrefillLast (steel %v): %v", steel, err)
		}
		checkFastArmKernel(t, rf.r, ran)
		return cloneF32(lg)
	}
	short, deep := fidelity.Cell{Name: "short"}, fidelity.Cell{Name: "deep"}
	start := time.Now()
	for d, ids := range prompts {
		name := fmt.Sprintf("p%02d", d)
		ps, pd := fidelity.Prompt{ID: name}, fidelity.Prompt{ID: name}
		for ki, K := range depths {
			_, _, ref, err := decoder.ReadPrefillReferenceForTest(refPath(K, d))
			if err != nil {
				t.Fatal(err)
			}
			toks := make([]int, len(ref))
			for i := range ref {
				toks[i] = argmaxF(ref[i])
			}
			arm := func(steel bool) [][]float32 {
				return teacherForceOnRef(t, rf, m, seed(ids[:K], steel), toks, K)
			}
			a := kernelGateArms{ref: ref}
			if (d+ki)%2 == 0 {
				a.steel, a.fused = arm(true), arm(false)
			} else {
				a.fused, a.steel = arm(false), arm(true)
			}
			if d == 0 && !slices.Equal(seed(ids[:K], false), a.fused[0]) {
				t.Fatalf("VOID: today's kernel does not repeat itself at K = %d", K)
			}
			if K == kernelGateDeepK {
				addArms(&pd, a)
			} else {
				addArms(&ps, a)
			}
			fmt.Printf("[kernel-gate] document %d/%d K=%d done, elapsed %s\n", d+1, len(prompts), K, time.Since(start).Round(time.Second))
		}
		short.Prompts, deep.Prompts = append(short.Prompts, ps), append(deep.Prompts, pd)
	}
	f, err := os.Create(posPath)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := fidelity.WritePositions(f, []fidelity.Cell{short, deep}); err != nil {
		t.Fatal(err)
	}
	verdict, vs, err := gradeKernelGate(short, deep)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []string{"short", "deep"} {
		s := vs[c].Pooled
		fmt.Printf("[kernel-gate] %s: %d documents, %d positions: agreement steel %.2f%% fused %.2f%%, diff %+.3f pts (LCB %+.3f, %d discordant); "+
			"mean KL steel %.8f fused %.8f, ratio %.4f (UCB %.4f); hard flips steel %d fused %d; pass %v %v\n", c, s.Prompts, s.Positions,
			s.AgreeCandPct, s.AgreeExactPct, s.AgreeDiffPts, s.AgreeDiffLCB, s.DiscordantPositions, s.MeanKLCand, s.MeanKLExact,
			s.KLRatio, s.KLRatioUCB, s.FlipsCand, s.FlipsExact, vs[c].Pass, vs[c].Reasons)
	}
	fmt.Printf("=== kernel gate verdict: %s ===\n", verdict)
	if verdict != "PASS" {
		t.Errorf("verdict %s", verdict)
	}
}
