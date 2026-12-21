package decoder

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/safetensors"
	"github.com/townsendmerino/goinfer/internal/runtime/vlprep"
)

// D11's gate: the final-norm hidden state at EVERY prompt position must
// match HF's last_hidden_state[0, :] per position, cosine >= 0.9999 and relative L2 <= 1e-5, in f32, on the tiny Qwen3.5
// checkpoints (dense, MoE, and the derived qwen3_5-tiny-normw whose random final-norm weight is what lets a missing, doubled
// or mis-weighted final norm fail: cosine alone cannot see a uniform scale, and the other tiny checkpoints' final-norm
// weights are all 0, a scale of exactly 1 under the add-one RMSNorm).
//
// UNLIKE TestPromptHidden_matchesHF, A MISSING CHECKPOINT OR GOLDEN FAILS: that test skips when qwen3_5-tiny-normw has no
// model.safetensors, and a gate whose key subtest can vanish into a skip is not a gate.
//
// Both the public path and the sequential path are compared with HF, so a mutation of either final-norm site fails.
// The goldens are refforward's (refforward_goldens_test.go), one per checkpoint.
type hiddenAllGolden struct {
	Fixtures []hiddenFixture
}

type hiddenFixture struct {
	Checkpoint string `json:"-"`
	HiddenSize int    `json:"hidden_size"`
	Prompts    []struct {
		IDs    []int
		Hidden [][]float64
	}
}

func loadHiddenAllGolden(t *testing.T) hiddenAllGolden {
	t.Helper()
	var g hiddenAllGolden
	for _, ckpt := range []string{"qwen3_5-tiny-normw", "qwen3_5-tiny", "qwen3_5_moe-tiny"} {
		name := "prompt_hidden_" + strings.ReplaceAll(ckpt, "-", "_") + "_golden.json"
		raw, err := os.ReadFile(filepath.Join("testdata", name))
		if err != nil {
			t.Fatalf("no golden (a skip would hide it): %v", err)
		}
		fx := hiddenFixture{Checkpoint: ckpt}
		if err := json.Unmarshal(raw, &fx); err != nil {
			t.Fatal(err)
		}
		if len(fx.Prompts) == 0 {
			t.Fatalf("%s has no prompts", name)
		}
		g.Fixtures = append(g.Fixtures, fx)
	}
	return g
}

func loadFixtureModel(t *testing.T, ckpt, quant string) *Model {
	t.Helper()
	dir := filepath.Join("testdata", ckpt)
	if _, err := os.Stat(filepath.Join(dir, "model.safetensors")); err != nil {
		t.Fatalf("checkpoint %s has no model.safetensors (it is committed; a skip would hide this): %v", ckpt, err)
	}
	m, err := Load(dir, Options{Quant: quant})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Close() })
	return m
}

// cosAndRel returns the cosine and the relative L2 error of got against want.
func cosAndRel(got []float32, want []float64) (cos, rel float64) {
	var dot, ng, nw, ne float64
	for i := range want {
		g, w := float64(got[i]), want[i]
		dot, ng, nw, ne = dot+g*w, ng+g*g, nw+w*w, ne+(g-w)*(g-w)
	}
	return dot / (math.Sqrt(ng) * math.Sqrt(nw)), math.Sqrt(ne / nw)
}

func TestPromptHiddenAll_matchesHF(t *testing.T) {
	g := loadHiddenAllGolden(t)
	paths := []struct {
		name string
		run  func(m *Model, ids []int) ([][]float32, error)
	}{
		{"public", func(m *Model, ids []int) ([][]float32, error) { return m.PromptHiddenAll(context.Background(), ids) }},
		{"sequential", func(m *Model, ids []int) ([][]float32, error) {
			return m.promptHiddenAllSequential(context.Background(), ids)
		}},
	}
	for _, fx := range g.Fixtures {
		m := loadFixtureModel(t, fx.Checkpoint, "")
		if m.w.Arch.Qwen35 == nil {
			t.Fatalf("%s is expected to be a Qwen3.5-family model; the test would not cover the Qwen3.5 path", fx.Checkpoint)
		}
		if m.w.Arch.HiddenDim != fx.HiddenSize {
			t.Fatalf("%s: hidden %d, golden %d", fx.Checkpoint, m.w.Arch.HiddenDim, fx.HiddenSize)
		}
		for _, p := range paths {
			t.Run(fx.Checkpoint+"/"+p.name, func(t *testing.T) {
				compared := 0
				for pi, pr := range fx.Prompts {
					got, err := p.run(m, pr.IDs)
					if err != nil {
						t.Fatal(err)
					}
					if len(got) != len(pr.IDs) || len(got) != len(pr.Hidden) {
						t.Fatalf("prompt %d: %d rows for %d tokens (golden %d rows)", pi, len(got), len(pr.IDs), len(pr.Hidden))
					}
					worstCos, worstRel := 1.0, 0.0
					for pos := range got {
						if len(got[pos]) != fx.HiddenSize {
							t.Fatalf("prompt %d position %d: %d wide, want %d", pi, pos, len(got[pos]), fx.HiddenSize)
						}
						for _, v := range got[pos] {
							if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
								t.Fatalf("prompt %d position %d: non-finite value", pi, pos)
							}
						}
						cos, rel := cosAndRel(got[pos], pr.Hidden[pos])
						worstCos, worstRel = math.Min(worstCos, cos), math.Max(worstRel, rel)
						if len(pr.IDs) == 1 {
							continue // length 1: attention over one key is the identity; shape and finiteness only, not a correctness bar
						}
						compared++
						if cos < 0.9999 {
							t.Errorf("prompt %d (%d tokens) position %d: cosine %.8f < 0.9999", pi, len(pr.IDs), pos, cos)
						}
						if rel > 1e-5 {
							t.Errorf("prompt %d (%d tokens) position %d: relative L2 %.3g > 1e-5", pi, len(pr.IDs), pos, rel)
						}
					}
					t.Logf("prompt %d (%2d tokens%s): worst cosine %.8f, worst relative L2 %.3g over %d positions", pi, len(pr.IDs), map[bool]string{true: ", shape only", false: ""}[len(pr.IDs) == 1], worstCos, worstRel, len(got))
				}
				if compared < 100 { // 117 positions per fixture less the 1 shape-only: a vacuous loop would pass anything
					t.Fatalf("only %d positions were compared against the reference", compared)
				}
			})
		}
	}
}

// The last row is the row PromptHidden returns (the same CPU path on a model with no resident), exactly.
func TestPromptHiddenAll_lastRowEqualsPromptHidden(t *testing.T) {
	g := loadHiddenAllGolden(t)
	for _, fx := range g.Fixtures {
		m := loadFixtureModel(t, fx.Checkpoint, "")
		for _, pr := range fx.Prompts {
			all, err := m.PromptHiddenAll(context.Background(), pr.IDs)
			if err != nil {
				t.Fatal(err)
			}
			last, err := m.PromptHidden(context.Background(), pr.IDs)
			if err != nil {
				t.Fatal(err)
			}
			row := all[len(all)-1]
			for j := range last {
				if row[j] != last[j] {
					t.Fatalf("%s, %d tokens: PromptHiddenAll's last row differs from PromptHidden at %d (%v vs %v)", fx.Checkpoint, len(pr.IDs), j, row[j], last[j])
				}
			}
		}
	}
}

// The batched Qwen3.5 forward against the per-token one, at every position, dense and MoE, f32 and int4 (the same bar and the same reason as
// TestPromptHidden_batchedMatchesSequential: not bit-identical, bounded). A mutation of the sequential path's final norm fails here and in
// TestPromptHiddenAll_matchesHF/sequential.
func TestPromptHiddenAll_batchedMatchesSequential(t *testing.T) {
	for _, tc := range []struct{ ckpt, quant string }{
		{"qwen3_5-tiny-normw", ""}, {"qwen3_5_moe-tiny", ""}, {"qwen3_5-tiny-normw", "int4"}, {"qwen3_5_moe-tiny", "int4"},
	} {
		t.Run(tc.ckpt+"/"+tc.quant, func(t *testing.T) {
			m := loadFixtureModel(t, tc.ckpt, tc.quant)
			for _, n := range []int{2, 5, 13, 32, 64} {
				ids := make([]int, n)
				for i := range ids {
					ids[i] = (i*37 + 11) % m.w.Arch.VocabSize
				}
				if !m.qwen35BatchN(n, m.NewCache(n)) {
					t.Fatalf("%d tokens: the batched Qwen3.5 path does not apply, so this would compare a path with itself", n)
				}
				got, err := m.PromptHiddenAll(context.Background(), ids)
				if err != nil {
					t.Fatal(err)
				}
				want, err := m.promptHiddenAllSequential(context.Background(), ids)
				if err != nil {
					t.Fatal(err)
				}
				rels := make([]float64, len(want))
				for pos := range want {
					var ne, nb float64
					for j := range want[pos] {
						d := float64(got[pos][j]) - float64(want[pos][j])
						ne, nb = ne+d*d, nb+float64(want[pos][j])*float64(want[pos][j])
					}
					rels[pos] = math.Sqrt(ne / nb)
				}
				// f32: every position within 1e-6. int4: the activations are quantized to int8, so a few-ulp difference between the batched
				// and per-token kernels can tip ONE activation code and move one position by about 1e-3 (a flip, not carried state: the
				// positions after it are back at <=1e-7). A real batched-path bug elevates many positions, so the int4 bar is a flip
				// ALLOWANCE (at most 1 position or 2% above 1e-6, each under 1e-2, the median still within 1e-6), not a looser
				// per-position number.
				over, worst, med := 0, 0.0, medianOf(rels)
				for pos, r := range rels {
					worst = math.Max(worst, r)
					if r > 1e-6 {
						over++
						t.Logf("%d tokens: position %d relative L2 %.3g", n, pos, r)
					}
				}
				allow := 0
				if tc.quant != "" {
					allow = max(1, len(rels)/50)
				}
				t.Logf("%d tokens: per-position relative L2, batched vs per-token: median %.3g, worst %.3g, %d over 1e-6 (allowed %d)", n, med, worst, over, allow)
				if over > allow || med > 1e-6 || (over > 0 && worst > 1e-2) {
					t.Errorf("%d tokens: %d positions over 1e-6 (allowed %d), median %.3g, worst %.3g", n, over, allow, med, worst)
				}
			}
		})
	}
}

func TestPromptHiddenAll_refusesBadInput(t *testing.T) {
	m := loadFixtureModel(t, "qwen3_5-tiny", "")
	ctx := context.Background()
	if _, err := m.PromptHiddenAll(ctx, nil); err == nil {
		t.Error("an empty prompt was accepted")
	}
	if _, err := m.PromptHiddenAll(ctx, []int{1, m.w.Arch.VocabSize}); err == nil {
		t.Error("a token id past the vocabulary was accepted")
	}
	if _, err := m.PromptHiddenAll(ctx, []int{1, -2}); err == nil {
		t.Error("a negative token id was accepted")
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	ids := []int{1, 2, 3, 4, 5, 6}
	if _, err := m.PromptHiddenAll(cancelled, ids); err == nil {
		t.Error("a cancelled context did not abandon the batched path")
	}
	if _, err := m.promptHiddenAllSequential(cancelled, ids); err == nil {
		t.Error("a cancelled context did not abandon the sequential path")
	}
}

// The rows are the caller's: appending to or editing one must not touch its neighbour (they share one backing array, cap-limited).
func TestPromptHiddenAll_rowsDoNotAlias(t *testing.T) {
	m := loadFixtureModel(t, "qwen3_5-tiny-normw", "")
	rows, err := m.PromptHiddenAll(context.Background(), []int{3, 9, 27, 81})
	if err != nil {
		t.Fatal(err)
	}
	before := slices.Clone(rows[1])
	rows[0] = append(rows[0], 12345)
	for j := range rows[0] {
		rows[0][j] = 0
	}
	for j := range before {
		if rows[1][j] != before[j] {
			t.Fatalf("editing row 0 changed row 1 at %d", j)
		}
	}
}

func medianOf(v []float64) float64 {
	c := slices.Clone(v)
	slices.Sort(c)
	return c[len(c)/2]
}

// OutputEmbeddingRow returns the SEPARATE lm_head's row on an untied model, not the input embedding's (the tiny Qwen3.5 checkpoint is untied and its two tables
// differ), and refuses an id outside the vocabulary and a wrong-width destination. Clef's head reads these rows (internal/clef), and the end-to-end test there
// fails if the table is the wrong one; this pins the accessor itself, against the checkpoint's own tensors.
func TestOutputEmbeddingRow_isTheLMHeadOnAnUntiedModel(t *testing.T) {
	m := loadFixtureModel(t, "qwen3_5-tiny-normw", "")
	if m.w.Arch.TiedLMHead {
		t.Fatal("the fixture is expected to have a separate lm_head")
	}
	st, err := safetensors.OpenSafetensors(filepath.Join("testdata", "qwen3_5-tiny-normw", "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	hs := m.HiddenSize()
	lm, err := st.TensorF32("lm_head.weight", m.w.Arch.VocabSize, hs)
	if err != nil {
		t.Fatal(err)
	}
	emb, err := st.TensorF32("model.embed_tokens.weight", m.w.Arch.VocabSize, hs)
	if err != nil {
		t.Fatal(err)
	}
	differ := false
	row := make([]float32, hs)
	for _, id := range []int{0, 1, 17, 128, m.w.Arch.VocabSize - 1} {
		if err := m.OutputEmbeddingRow(id, row); err != nil {
			t.Fatal(err)
		}
		for j := range row {
			if row[j] != lm[id*hs+j] {
				t.Fatalf("token %d: row differs from the checkpoint's lm_head at %d (%v vs %v)", id, j, row[j], lm[id*hs+j])
			}
			differ = differ || lm[id*hs+j] != emb[id*hs+j]
		}
	}
	if !differ {
		t.Fatal("the lm_head and the embedding are identical on every probed row, so this test cannot tell them apart")
	}
	if m.OutputEmbeddingRow(m.w.Arch.VocabSize, row) == nil || m.OutputEmbeddingRow(-1, row) == nil {
		t.Error("an id outside the vocabulary was accepted")
	}
	if m.OutputEmbeddingRow(0, row[:hs-1]) == nil {
		t.Error("a short destination was accepted")
	}
}

// stubResidualAll is a resident that implements only ResidualAllAvailable (the embedded interface is nil: PromptHiddenAll must call nothing else on it).
type stubResidualAll struct {
	fakeSubsystems
	ResidentForward
	rows  [][]float32
	err   error
	calls int
	embs  int
}

func (f *stubResidualAll) ResidentSubsystems() ResidentSubsystems { return selfSubsystems(f) }
func (f *stubResidualAll) ResidualAllAvailable() bool             { return true }

func (s *stubResidualAll) ResidualAll(_ context.Context, embeddings [][]float32, startPos int) ([][]float32, error) {
	s.calls++
	s.embs = len(embeddings)
	if startPos != 0 {
		return nil, fmt.Errorf("startPos %d, want 0", startPos)
	}
	return s.rows, s.err
}

// A resident that offers ResidualAll answers PromptHiddenAll: its pre-norm rows come back with the decoder's own f32 final norm applied on the host; a decline or a
// malformed answer falls back to the CPU rows; a cancellation returns. (The device kernels' numerics are the backend modules' tests'; this pins the decoder's side.)
func TestPromptHiddenAll_residentRowsGetTheHostFinalNorm(t *testing.T) {
	m := loadFixtureModel(t, "qwen3_5-tiny-normw", "")
	a := m.w.Arch
	ids := []int{3, 9, 27, 81, 5}
	cpu, err := m.PromptHiddenAll(context.Background(), ids)
	if err != nil {
		t.Fatal(err)
	}
	raw := make([][]float32, len(ids))
	for i := range raw {
		raw[i] = make([]float32, a.HiddenDim)
		for j := range raw[i] {
			raw[i][j] = float32((i*7+j*3)%11-5) * 0.37
		}
	}
	want := make([][]float32, len(raw))
	for i, r := range raw {
		want[i] = slices.Clone(r)
		normalize(a, want[i], m.w.FinalNorm, m.w.FinalNormBias, a.HiddenDim)
	}

	stub := &stubResidualAll{rows: cloneRows(raw)}
	m.resident = stub
	defer func() { m.resident = nil }()
	got, err := m.PromptHiddenAll(context.Background(), ids)
	if err != nil {
		t.Fatal(err)
	}
	if stub.calls != 1 || stub.embs != len(ids) {
		t.Fatalf("the resident was called %d times with %d embeddings, want once with %d", stub.calls, stub.embs, len(ids))
	}
	for i := range want {
		for j := range want[i] {
			if got[i][j] != want[i][j] {
				t.Fatalf("row %d differs from the host final norm of the resident's row at %d (%v vs %v)", i, j, got[i][j], want[i][j])
			}
		}
	}
	if m.resBusy != 0 {
		t.Error("the resident claim was not released")
	}

	// A decline (an error that is not the caller's cancellation), and a wrong row count, both fall back to the CPU's rows.
	for name, s := range map[string]*stubResidualAll{
		"decline":         {err: fmt.Errorf("device out of memory")},
		"wrong row count": {rows: cloneRows(raw)[:3]},
		"wrong width":     {rows: [][]float32{raw[0][:5], raw[1], raw[2], raw[3], raw[4]}},
	} {
		m.resident = s
		got, err := m.PromptHiddenAll(context.Background(), ids)
		if err != nil {
			t.Fatalf("%s: %v (it should have fallen back to the CPU)", name, err)
		}
		for i := range cpu {
			for j := range cpu[i] {
				if got[i][j] != cpu[i][j] {
					t.Fatalf("%s: row %d differs from the CPU path at %d", name, i, j)
				}
			}
		}
		if s.calls != 1 {
			t.Errorf("%s: the resident was called %d times", name, s.calls)
		}
		if m.resBusy != 0 {
			t.Errorf("%s: the resident claim was not released", name)
		}
	}

	// A cancelled context returns instead of falling back.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	m.resident = &stubResidualAll{err: ctx.Err()}
	if _, err := m.PromptHiddenAll(ctx, ids); err == nil {
		t.Error("a cancelled context fell back to the CPU instead of returning")
	}
}

func cloneRows(r [][]float32) [][]float32 {
	out := make([][]float32, len(r))
	for i := range r {
		out[i] = slices.Clone(r[i])
	}
	return out
}

func TestPromptHiddenAllQwenVL_matchesPerTokenAndLogits(t *testing.T) {
	dir := filepath.Join("selftestdata", "qwen35vl-tiny")
	m, err := Load(dir, Options{})
	if err != nil {
		t.Fatalf("Load %s: %v", dir, err)
	}
	t.Cleanup(func() { _ = m.Close() })

	const (
		imgTok = 251
		merge  = 2
	)
	ids := []int{2, 250, imgTok, imgTok, imgTok, imgTok, 252, 7, 13, 21}
	spans := []ImageSpan{{Pos: 2, Len: 4}}
	grids := [][3]int{{1, 4, 4}}
	hs := m.HiddenSize()
	feats := make([]float32, 4*hs)
	for i := range feats {
		feats[i] = float32((i*17+3)%23-11) * 0.05
	}

	ctx := context.Background()
	rows, err := PromptHiddenAllQwenVL(ctx, m, ids, spans, feats, grids, merge, imgTok)
	if err != nil {
		t.Fatalf("PromptHiddenAllQwenVL: %v", err)
	}
	if len(rows) != len(ids) {
		t.Fatalf("got %d rows, want %d", len(rows), len(ids))
	}
	for i, r := range rows {
		if len(r) != hs {
			t.Fatalf("row %d len %d, want %d", i, len(r), hs)
		}
		for _, v := range r {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("row %d has non-finite value", i)
			}
		}
	}

	// Batched path must match per-token path at every position.
	mropePos, err := vlprep.MRoPEPositions(ids, spans, grids, merge, imgTok)
	if err != nil {
		t.Fatalf("MRoPEPositions: %v", err)
	}
	e := m.cpuEngine()
	seqFlat, err := vlprep.PrefillHiddenAllQwenVL(ctx, &e, true, ids, spans, feats, mropePos, m.cpuCache(m.NewCache(len(ids))))
	if err != nil {
		t.Fatalf("per-token PrefillHiddenAllQwenVL: %v", err)
	}
	for pos := range rows {
		want := seqFlat[pos*hs : (pos+1)*hs]
		var ne, nw float64
		for j := range hs {
			d := float64(rows[pos][j]) - float64(want[j])
			ne += d * d
			nw += float64(want[j]) * float64(want[j])
		}
		if rel := math.Sqrt(ne / nw); rel > 1e-5 {
			t.Fatalf("pos %d: batched vs per-token rel L2 %.3g > 1e-5", pos, rel)
		}
	}

	// Last row projected through LM head must match prefillLogitsQwenVLSpans.
	wantLogits, err := m.prefillLogitsQwenVLSpans(ctx, ids, spans, feats, mropePos, m.NewCache(len(ids)))
	if err != nil {
		t.Fatalf("prefillLogitsQwenVLSpans: %v", err)
	}
	gotLogits := e.LogitsFromNormed(rows[len(rows)-1], m.cpuCache(m.NewCache(1)))
	var maxDiff float64
	for i := range wantLogits {
		maxDiff = math.Max(maxDiff, math.Abs(float64(gotLogits[i]-wantLogits[i])))
	}
	if maxDiff > 1e-5 {
		t.Fatalf("last-row logits max diff %.3g > 1e-5", maxDiff)
	}

	// Perturbing image features must leave pre-image rows unchanged and alter image/post-image rows.
	feats2 := slices.Clone(feats)
	for i := range feats2 {
		feats2[i] = -feats2[i] + 0.25
	}
	rows2, err := PromptHiddenAllQwenVL(ctx, m, ids, spans, feats2, grids, merge, imgTok)
	if err != nil {
		t.Fatalf("PromptHiddenAllQwenVL perturbed: %v", err)
	}
	for pos := range 2 {
		for j := range hs {
			if rows[pos][j] != rows2[pos][j] {
				t.Fatalf("pre-image pos %d dim %d changed (%v vs %v)", pos, j, rows[pos][j], rows2[pos][j])
			}
		}
	}
	var postDiff float64
	for j := range hs {
		postDiff = math.Max(postDiff, math.Abs(float64(rows[len(ids)-1][j]-rows2[len(ids)-1][j])))
	}
	if postDiff < 1e-4 {
		t.Fatalf("post-image final row barely changed (%.3g); image features not spliced", postDiff)
	}

	// Non-aliasing check.
	row1Before := slices.Clone(rows[1])
	rows[0] = append(rows[0], 999)
	clear(rows[0])
	if !slices.Equal(rows[1], row1Before) {
		t.Fatal("mutating row 0 aliased row 1")
	}

	// Refuses bad inputs and cancelled context.
	if _, err := PromptHiddenAllQwenVL(ctx, m, nil, spans, feats, grids, merge, imgTok); err == nil {
		t.Error("empty prompt accepted")
	}
	if _, err := PromptHiddenAllQwenVL(ctx, m, ids, spans, feats[:hs], grids, merge, imgTok); err == nil {
		t.Error("short imageFeats accepted")
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := PromptHiddenAllQwenVL(cancelled, m, ids, spans, feats, grids, merge, imgTok); err == nil {
		t.Error("cancelled context accepted")
	}
}
