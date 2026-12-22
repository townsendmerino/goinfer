package clef

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// pipelineProbBar is the end-to-end probability bar, pre-registered at 1e-4 absolute against the reference. It is looser
// than the head's own 1e-5 by design: the backbone adds its own f32 differences (D11's bar is relative L2 1e-5 on the
// hidden state), which the head's attention and softmax pass through. The measured value is logged. History:
// docs/code-notes/internal-clef.md#pipelineProbBar.
const pipelineProbBar = 1e-4

// chunkTokenize is the fixture's stand-in tokenizer: each fragment's UTF-8 bytes in chunks of 4, one id per chunk, v = fold(v*131 + byte) mod 256 (matching the fixture builder named in refforward's docs/anchors.md).
func chunkTokenize(text string, _ bool) ([]int, error) {
	b := []byte(text)
	var out []int
	for i := 0; i < len(b); i += 4 {
		v := 0
		for _, c := range b[i:min(i+4, len(b))] {
			v = (v*131 + int(c)) % 256
		}
		out = append(out, v)
	}
	return out, nil
}

type pipelineGolden struct {
	Items []struct {
		Name      string          `json:"name"`
		Request   json.RawMessage `json:"request"`
		InputIDs  []int           `json:"input_ids"`
		Probs     [][]float64     `json:"probs"`
		Questions []struct {
			ID           string   `json:"id"`
			Type         int      `json:"type"`
			OptionIDs    []string `json:"option_ids"`
			QuestionSpan [2]int   `json:"question_span"`
			OptionSpans  [][2]int `json:"option_spans"`
		} `json:"questions"`
	} `json:"items"`
}

func loadTinyPipeline(t *testing.T) (*Model, pipelineGolden) {
	t.Helper()
	raw, err := os.ReadFile("testdata/tiny/golden.json")
	if err != nil {
		t.Fatalf("no tiny golden (committed; a skip would hide this): %v", err)
	}
	var g pipelineGolden
	if err := json.Unmarshal(raw, &g); err != nil || len(g.Items) < 4 {
		t.Fatalf("golden.json: %v (%d items)", err, len(g.Items))
	}
	bb, err := decoder.Load("../../decoder/testdata/qwen3_5-tiny-normw", decoder.Options{})
	if err != nil {
		t.Fatalf("backbone (committed): %v", err)
	}
	t.Cleanup(func() { _ = bb.Close() })
	head, err := LoadHead("testdata/tiny")
	if err != nil {
		t.Fatalf("head (committed): %v", err)
	}
	m, err := NewModel(bb, head, chunkTokenize, 0)
	if err != nil {
		t.Fatal(err)
	}
	return m, g
}

// TestPipeline_tinyMatchesReference runs the WHOLE pipeline against the reference: request -> Go encoder -> Go backbone
// (decoder.PromptHiddenAll on the committed tiny qwen3_5, hidden 64, UNTIED lm_head, random final-norm weight) -> Go head
// (width 32, seeded random weights in every parameter) -> per-option probabilities, compared with the refforward golden
// (GOWORK=off go generate -run refforward ./internal/clef/; anchored to Cloudflare's joint_schema_model.py). The encoder, the
// backbone seam and the head are each gated in isolation, and only this runs them together: where the lm_head rows come
// from, whether the head sees the post-final-norm hidden state, and whether the encoder's spans index the rows the
// backbone returns are visible only end to end. Everything it reads is committed, so a missing file FAILS (a skip would
// hide the absence). The bar is pipelineProbBar.
func TestPipeline_tinyMatchesReference(t *testing.T) {
	m, g := loadTinyPipeline(t)
	worst := 0.0
	for _, it := range g.Items {
		// The encoder half, exactly: ids and spans.
		enc, err := Encode(it.Request, chunkTokenize, 0)
		if err != nil {
			t.Fatalf("%s: %v", it.Name, err)
		}
		if fmt.Sprint(enc.InputIDs) != fmt.Sprint(it.InputIDs) {
			t.Fatalf("%s: the encoder's token ids differ from the official encoder's", it.Name)
		}
		for i, q := range it.Questions {
			e := enc.Questions[i]
			if e.ID != q.ID || e.Type != q.Type || e.QuestionSpan != q.QuestionSpan || fmt.Sprint(e.OptionSpans) != fmt.Sprint(q.OptionSpans) || fmt.Sprint(e.OptionIDs) != fmt.Sprint(q.OptionIDs) {
				t.Fatalf("%s question %d: encoder %+v, official %+v", it.Name, i, e, q)
			}
		}
		// The whole pipeline.
		res, err := m.Decide(context.Background(), it.Request)
		if err != nil {
			t.Fatalf("%s: %v", it.Name, err)
		}
		if res.InputTokens != len(it.InputIDs) || len(res.Answers) != len(it.Probs) {
			t.Fatalf("%s: %d tokens and %d answers, want %d and %d", it.Name, res.InputTokens, len(res.Answers), len(it.InputIDs), len(it.Probs))
		}
		for qi, a := range res.Answers {
			if len(a.Probs) != len(it.Probs[qi]) {
				t.Fatalf("%s question %d: %d options, want %d", it.Name, qi, len(a.Probs), len(it.Probs[qi]))
			}
			var sum float64
			for o, p := range a.Probs {
				sum += p
				d := math.Abs(p - it.Probs[qi][o])
				worst = math.Max(worst, d)
				if d > pipelineProbBar {
					t.Errorf("%s question %q option %q: probability %.8f, reference %.8f (diff %.2g > %g)", it.Name, a.ID, a.Options[o], p, it.Probs[qi][o], d, pipelineProbBar)
				}
			}
			if math.Abs(sum-1) > 1e-9 {
				t.Errorf("%s question %q: probabilities sum to %.12f", it.Name, a.ID, sum)
			}
		}
	}
	t.Logf("%d requests (noul, choice, score, three questions at once), whole pipeline against the official reference: worst probability difference %.3g (bar %g)", len(g.Items), worst, pipelineProbBar)
}

// The three requests' answers must actually depend on the request: the same state with a different question, or the same question with a different state, must move
// the probabilities. Without this a pipeline that ignored its input (a constant head output) would match a golden it was fitted to.
func TestPipeline_answersDependOnTheRequest(t *testing.T) {
	m, _ := loadTinyPipeline(t)
	ask := func(state, instr string) []float64 {
		req := fmt.Sprintf(`{"state":%q,"questions":{"q":{"type":"noul","instructions":%q}}}`, state, instr)
		r, err := m.Decide(context.Background(), []byte(req))
		if err != nil {
			t.Fatal(err)
		}
		return r.Answers[0].Probs
	}
	base := ask("Customer asks for a refund.", "Refund?")
	for name, other := range map[string][]float64{"another state": ask("Customer asks to cancel.", "Refund?"), "another question": ask("Customer asks for a refund.", "Escalate?")} {
		if math.Abs(other[0]-base[0]) < 1e-3 {
			t.Errorf("%s did not move the probability (%.6f vs %.6f)", name, other[0], base[0])
		}
	}
}

func TestNewModel_refusesAMismatchedPair(t *testing.T) {
	m, _ := loadTinyPipeline(t)
	head := *m.head
	head.Cfg.HiddenSize = 128
	if _, err := NewModel(m.backbone, &head, chunkTokenize, 0); err == nil {
		t.Error("a head expecting 128 columns was joined to a 64-wide backbone")
	}
	if _, err := NewModel(nil, m.head, chunkTokenize, 0); err == nil {
		t.Error("a nil backbone was accepted")
	}
}

// TestPipeline_qwen4BackboneClef2 verifies the Clef 2 path end to end on the committed qwen4-moe-tiny
// backbone (model_type qwen4_moe_text, hc_count=4, hidden_size=64) paired with a head config carrying
// Clef 2's dropout key:
//  1. PromptHiddenAll returns FinalMixer-collapsed [L][HiddenSize] vectors (matching HF Qwen4MoeTextModel's
//     outputs.last_hidden_state, not 4*HiddenSize), whose last row equals PromptHidden bit-for-bit and whose
//     lm_head dot product reproduces Forward logits.
//  2. clef.NewModel + Decide runs all three question types (noul, choice, score) and multi-question requests
//     on the qwen4_moe backbone with normalized probabilities that depend on the request.
func TestPipeline_qwen4BackboneClef2(t *testing.T) {
	bb, err := decoder.Load("../../decoder/testdata/qwen4-moe-tiny", decoder.Options{})
	if err != nil {
		t.Fatalf("load qwen4-moe-tiny: %v", err)
	}
	t.Cleanup(func() { _ = bb.Close() })

	// 1. Confirm Qwen 4 "final hidden state" semantics across its four residual streams.
	ids := []int{5, 17, 42, 99, 12, 88}
	all, err := bb.PromptHiddenAll(context.Background(), ids)
	if err != nil {
		t.Fatalf("PromptHiddenAll(qwen4-moe-tiny): %v", err)
	}
	if len(all) != len(ids) {
		t.Fatalf("PromptHiddenAll returned %d rows, want %d", len(all), len(ids))
	}
	for i, row := range all {
		if len(row) != bb.HiddenSize() {
			t.Fatalf("row %d width = %d, want HiddenSize %d (FinalMixer-collapsed)", i, len(row), bb.HiddenSize())
		}
	}
	last, err := bb.PromptHidden(context.Background(), ids)
	if err != nil {
		t.Fatalf("PromptHidden(qwen4-moe-tiny): %v", err)
	}
	for j := range last {
		if all[len(all)-1][j] != last[j] {
			t.Fatalf("PromptHiddenAll[last][%d] = %v, PromptHidden[%d] = %v", j, all[len(all)-1][j], j, last[j])
		}
	}
	// Check that lm_head dot PromptHiddenAll[last] matches PromptLogitsMany (confirming no extra norm is missing).
	logitsBatch, err := bb.PromptLogitsMany(context.Background(), [][]int{ids})
	if err != nil {
		t.Fatalf("PromptLogitsMany(qwen4-moe-tiny): %v", err)
	}
	fwdLogits := logitsBatch[0]
	row := make([]float32, bb.HiddenSize())
	for _, tok := range []int{0, 17, 127, 255} {
		if err := bb.OutputEmbeddingRow(tok, row); err != nil {
			t.Fatalf("OutputEmbeddingRow(%d): %v", tok, err)
		}
		var dot float32
		for j, v := range last {
			dot += v * row[j]
		}
		if d := math.Abs(float64(dot - fwdLogits[tok])); d > 1e-4 {
			t.Fatalf("lm_head[%d] · PromptHiddenAll[last] = %v, Forward logit = %v (diff %g > 1e-4)", tok, dot, fwdLogits[tok], d)
		}
	}

	// 2. Pair qwen4-moe-tiny with a Clef-2-style head config carrying "dropout": 0.1.
	hdir := t.TempDir()
	rawCfg, err := os.ReadFile("testdata/tiny/joint_head_config.json")
	if err != nil {
		t.Fatal(err)
	}
	var cfgMap map[string]any
	if err := json.Unmarshal(rawCfg, &cfgMap); err != nil {
		t.Fatal(err)
	}
	cfgMap["dropout"] = 0.1
	cfgOut, err := json.Marshal(cfgMap)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(hdir, "joint_head_config.json"), cfgOut, 0o600); err != nil {
		t.Fatal(err)
	}
	weights, err := os.ReadFile("testdata/tiny/joint_head.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(hdir, "joint_head.safetensors"), weights, 0o600); err != nil {
		t.Fatal(err)
	}
	head, err := LoadHead(hdir)
	if err != nil {
		t.Fatalf("LoadHead(clef2): %v", err)
	}
	m, err := NewModel(bb, head, chunkTokenize, 0)
	if err != nil {
		t.Fatalf("NewModel(qwen4-moe-tiny, clef2 head): %v", err)
	}

	req1 := []byte(`{"state":{"t":"refund","n":12},"questions":{"a":{"type":"noul","instructions":"Refund?"},"b":{"type":"choice","instructions":"Team","criteria":{"bill":"billing","sup":"support"}},"c":{"type":"score","instructions":"Risk","criteria":["lo","hi"]}}}`)
	req2 := []byte(`{"state":{"t":"spam","n":0},"questions":{"a":{"type":"noul","instructions":"Refund?"},"b":{"type":"choice","instructions":"Team","criteria":{"bill":"billing","sup":"support"}},"c":{"type":"score","instructions":"Risk","criteria":["lo","hi"]}}}`)
	res1, err := m.Decide(context.Background(), req1)
	if err != nil {
		t.Fatalf("Decide(req1): %v", err)
	}
	res2, err := m.Decide(context.Background(), req2)
	if err != nil {
		t.Fatalf("Decide(req2): %v", err)
	}
	if len(res1.Answers) != 3 {
		t.Fatalf("got %d answers, want 3", len(res1.Answers))
	}
	for _, a := range res1.Answers {
		var sum float64
		for _, p := range a.Probs {
			if math.IsNaN(p) || p < 0 || p > 1 {
				t.Fatalf("question %q invalid prob %v", a.ID, p)
			}
			sum += p
		}
		if math.Abs(sum-1) > 1e-9 {
			t.Fatalf("question %q probs sum to %v", a.ID, sum)
		}
	}
	if math.Abs(res1.Answers[0].Probs[0]-res2.Answers[0].Probs[0]) < 1e-4 {
		t.Fatalf("qwen4 Clef 2 answer did not move with state: %.6f vs %.6f", res1.Answers[0].Probs[0], res2.Answers[0].Probs[0])
	}
}
