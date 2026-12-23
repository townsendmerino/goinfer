//go:build darwin && goinfer_testhooks

package metal

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/fidelity"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestShortPromptFidelity grades the batched pass against the step it would replace, for whole prompts of 16 to 31 tokens, on
// one lane of one model: docs/measurements/metal-short-prompt-q4k-int8-PREREGISTERED.md. Both arms continue on the reference's
// tokens on the lane's own decode, as served.
//
//	SP_MODEL=<gguf> SP_NAME=Q05|S SP_QUANT=int4|q4k|int8int8 SP_KS=16,20,24,28 SP_POS=<jsonl> go test -run '^TestShortPromptFidelity$' -v
func TestShortPromptFidelity(t *testing.T) {
	path, name, quant := os.Getenv("SP_MODEL"), os.Getenv("SP_NAME"), os.Getenv("SP_QUANT")
	if path == "" {
		t.Skip("set SP_MODEL, SP_NAME, SP_QUANT, SP_KS")
	}
	m, err := decoder.Load(path, decoder.Options{Backend: "metal", Quant: quant, ResidentContext: 1024})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	a, ok := m.ResidentForwardForTest().(*metalResident)
	if !ok {
		t.Fatal("no metal resident")
	}
	if a.r.q4kLane != (quant == "q4k") || a.r.w8 != (quant == "int8int8") || a.r.w8Attn || !a.r.prefillOK || !a.stepPrefill() {
		t.Fatalf("%s: q4k %v w8 %v w8Attn %v prefillOK %v step %v: not the lane asked for", quant, a.r.q4kLane, a.r.w8, a.r.w8Attn, a.r.prefillOK, a.stepPrefill())
	}
	tk, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	home, _ := os.UserHomeDir()
	ctx := context.Background()
	var ks []int
	for s := range strings.SplitSeq(os.Getenv("SP_KS"), ",") {
		k, err := strconv.Atoi(s)
		if err != nil {
			t.Fatal(err)
		}
		ks = append(ks, k)
	}
	score := func(ref, arm [][]float32) []fidelity.Position {
		ps := make([]fidelity.Position, len(ref))
		for i := range ref {
			agree, _, hard := decoder.NearTieArgmaxForTest(ref[i], arm[i])
			ps[i] = fidelity.Position{Agree: agree, HardFlip: hard, KL: decoder.KLDivergenceForTest(ref[i], arm[i])}
		}
		return ps
	}
	var cells []fidelity.Cell
	var ids [][]int
	sameSeed, void := 0, 0
	for _, K := range ks {
		cell := fidelity.Cell{Name: fmt.Sprintf("%s/%s/K=%d", name, quant, K)}
		for _, set := range []string{"a", "b"} {
			for fi, f := range decoder.PrefillGatePromptSetFor(set) {
				id := decoder.PrefillGateProseIDsForTest(t, tk, f, K)[:K]
				refPath := filepath.Join(refDirFor(home, set), fmt.Sprintf("%s-K%d-p%d.bin", name, K, fi))
				if got, why := decoder.PrefillRefIdentityForTest(refPath, id); got != decoder.RefIdentityVerified {
					t.Errorf("VOID %s: %s", refPath, why)
					void++
					continue
				}
				_, toks, ref, err := decoder.ReadPrefillReferenceForTest(refPath)
				if err != nil {
					t.Fatal(err)
				}
				ids = append(ids, id)
				embs := make([][]float32, K)
				for i, x := range id {
					embs[i] = m.EmbedResidentForTest(x)
				}
				a.Reset()
				lg, err := a.PrefillLast(ctx, embs, 0) // the shipped route
				if err != nil {
					t.Fatal(err)
				}
				shipped := cloneF32(lg)
				a.Reset()
				if lg, err = a.prefillByStep(ctx, embs, 0); err != nil {
					t.Fatal(err)
				}
				seedE := cloneF32(lg)
				if K < a.stepPrefillBound(metalFastPrefillFloor) && !slices.Equal(shipped, seedE) {
					t.Fatalf("K=%d %s%d: the shipped route is not the step", K, set, fi)
				}
				if fi == 0 { // the step is the token-by-token loop's bits on this lane
					a.Reset()
					for i := range embs {
						if lg, err = a.Forward(embs[i], i); err != nil {
							t.Fatal(err)
						}
					}
					if !slices.Equal(lg, seedE) {
						t.Fatalf("K=%d %s%d: the step differs from the sequential loop", K, set, fi)
					}
					a.Reset()
					if _, err = a.prefillByStep(ctx, embs, 0); err != nil {
						t.Fatal(err)
					}
				}
				exact := teacherForceOnRef(t, a, m, seedE, toks, K)
				a.Reset()
				a.r.promptStepOff = true
				lg, err = a.PrefillLast(ctx, embs, 0) // the pass; a decline is a failure
				a.r.promptStepOff = false
				if err != nil {
					t.Fatalf("K=%d %s%d: the pass declined: %v", K, set, fi, err)
				}
				seedC := cloneF32(lg)
				if slices.Equal(seedC, seedE) {
					sameSeed++
				}
				cand := teacherForceOnRef(t, a, m, seedC, toks, K)
				cell.Prompts = append(cell.Prompts, fidelity.Prompt{ID: fmt.Sprintf("%s%d", set, fi), Candidate: score(ref, cand), Exact: score(ref, exact)})
			}
		}
		cells = append(cells, cell)
	}
	if void > 0 || sameSeed == len(ids) {
		t.Fatalf("nothing graded: %d void prompts, %d of %d seeds identical", void, sameSeed, len(ids))
	}
	if p := os.Getenv("SP_POS"); p != "" {
		f, err := os.Create(p)
		if err != nil {
			t.Fatal(err)
		}
		if err := fidelity.WritePositions(f, cells); err != nil {
			t.Fatal(err)
		}
		f.Close()
	}
	fmt.Printf("[sp] %s %s prompt set %s, %d prompts, %d identical seeds\n", name, quant, fidelity.PromptSetHash(ids)[:16], len(ids), sameSeed)
	pool := func(label string, cs []fidelity.Cell) {
		v, err := fidelity.NonInferior(cs, fidelity.Criteria{AgreeMarginPts: 1, KLMargin: 0.10, Alpha: 0.05})
		if err != nil {
			t.Fatal(err)
		}
		s, lower, ceiling := v.Pooled, 0, true
		mean := func(ps []fidelity.Position) (x float64) {
			for _, p := range ps {
				x += p.KL
			}
			return x / float64(len(ps))
		}
		for _, c := range cs {
			if pc := v.PerCell[c.Name]; pc.KLRatio > 1.1 {
				ceiling = false
			}
			for _, p := range c.Prompts {
				if mean(p.Candidate) <= mean(p.Exact) {
					lower++
				}
			}
		}
		b := s.AgreeCandPct/100 >= s.AgreeExactPct/100-2*math.Sqrt(float64(s.DiscordantPositions))/float64(s.Positions)
		fmt.Printf("[sp] %s %s %s: KL %.4f step %.4f ratio %.3f UCB %.3f | agree %.2f step %.2f diff %+.2f LCB %+.2f | flips %d step %d | NonInferior %v %v | old A %v B %v C %v (lower %d/%d, ceiling %v)\n",
			name, quant, label, s.MeanKLCand, s.MeanKLExact, s.KLRatio, s.KLRatioUCB, s.AgreeCandPct, s.AgreeExactPct, s.AgreeDiffPts, s.AgreeDiffLCB,
			s.FlipsCand, s.FlipsExact, v.Pass, v.Reasons, v.FlipsPass, b, s.KLRatio <= 1 && 2*lower >= s.Prompts && ceiling, lower, s.Prompts, ceiling)
	}
	for i, c := range cells {
		pool(fmt.Sprintf("K=%d", ks[i]), []fidelity.Cell{c})
	}
	for i, k := range ks {
		if k == 16 || k == 24 {
			pool(fmt.Sprintf("POOL K>=%d", k), cells[i:])
		}
	}
}
