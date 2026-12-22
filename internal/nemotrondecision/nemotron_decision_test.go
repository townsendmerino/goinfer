package nemotrondecision

import (
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

func intPtr(v int) *int { return &v }

// stubTokenize maps single-character option labels A..Z to fixed IDs 10..35, template framing
// ending with <SPECIAL_100> to a sequence ending in readoutID, and arbitrary text to deterministic
// non-reserved IDs in [40, 200).
func stubTokenize(readoutID, stateEndID int) Tokenize {
	return func(text string, parseSpecial bool) ([]int, error) {
		if !parseSpecial && len(text) == 1 && text[0] >= 'A' && text[0] <= 'Z' {
			return []int{10 + int(text[0]-'A')}, nil
		}
		if parseSpecial && text == questionSuffix {
			return []int{2, 3, readoutID}, nil
		}
		if parseSpecial && text == statePrefixText {
			return []int{1, 4, 5}, nil
		}
		b := []byte(text)
		out := make([]int, 0, (len(b)+7)/8)
		for i := 0; i < len(b); i += 8 {
			v := 0
			for _, c := range b[i:min(i+8, len(b))] {
				v = (v*131 + int(c)) % 150
			}
			id := 40 + v
			if id == readoutID || id == stateEndID {
				id = 39
			}
			out = append(out, id)
		}
		if len(out) == 0 {
			out = []int{40}
		}
		return out, nil
	}
}

func makeBidirectionalMinistral3Dir(t *testing.T, isCausal *bool) string {
	t.Helper()
	srcDir := "../../testdata/ministral3-tiny"
	dstDir := t.TempDir()
	rawCfg, err := os.ReadFile(filepath.Join(srcDir, "config.json"))
	if err != nil {
		t.Fatalf("read ministral3-tiny config.json: %v", err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(rawCfg, &cfg); err != nil {
		t.Fatal(err)
	}
	if isCausal != nil {
		cfg["is_causal"] = *isCausal
	}
	outCfg, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dstDir, "config.json"), outCfg, 0o600); err != nil {
		t.Fatal(err)
	}
	weights, err := os.ReadFile(filepath.Join(srcDir, "model.safetensors"))
	if err != nil {
		t.Fatalf("read ministral3-tiny model.safetensors: %v", err)
	}
	if err := os.WriteFile(filepath.Join(dstDir, "model.safetensors"), weights, 0o600); err != nil {
		t.Fatal(err)
	}
	return dstDir
}

func TestLoadConfig_realDecisionJSONAndValidation(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "decision_template.jinja"), []byte("{{- decision_content -}}"), 0o600); err != nil {
		t.Fatal(err)
	}
	valid := `{
		"labels": {"choice": ["A","B","C","D"], "score": ["A","B","C"], "noul": ["A","B"]},
		"temperature": {"choice": 1.0, "score": 1.0, "noul": 1.0},
		"noul_options": ["false", "true"],
		"max_candidates_per_read": 1024,
		"max_questions": 512,
		"max_input_tokens": 131072,
		"readout_token_id": 100,
		"state_end_token_id": 101,
		"decision_attention_layout": "state_sees_own_question"
	}`
	if err := os.WriteFile(filepath.Join(dir, "decision.json"), []byte(valid), 0o600); err != nil {
		t.Fatal(err)
	}
	if !IsDecisionDir(dir) {
		t.Fatalf("IsDecisionDir(%q) = false, want true", dir)
	}
	cfg, err := LoadConfig(dir)
	if err != nil {
		t.Fatalf("LoadConfig valid: %v", err)
	}
	if cfg.ReadoutTokenID != 100 || cfg.StateEndTokenID == nil || *cfg.StateEndTokenID != 101 {
		t.Fatalf("unexpected token IDs: %+v", cfg)
	}

	// Bad configs must be rejected.
	badCases := map[string]string{
		"reversed noul": `{"labels":{"choice":["A","B"],"score":["A","B"],"noul":["A","B"]},"noul_options":["true","false"],"max_candidates_per_read":16,"max_questions":8,"max_input_tokens":128,"readout_token_id":100}`,
		"dup label":     `{"labels":{"choice":["A","A"],"score":["A","B"],"noul":["A","B"]},"noul_options":["false","true"],"max_candidates_per_read":16,"max_questions":8,"max_input_tokens":128,"readout_token_id":100}`,
		"bad temp":      `{"labels":{"choice":["A","B"],"score":["A","B"],"noul":["A","B"]},"temperature":{"noul":0},"noul_options":["false","true"],"max_candidates_per_read":16,"max_questions":8,"max_input_tokens":128,"readout_token_id":100}`,
		"same sep/mask": `{"labels":{"choice":["A","B"],"score":["A","B"],"noul":["A","B"]},"noul_options":["false","true"],"max_candidates_per_read":16,"max_questions":8,"max_input_tokens":128,"readout_token_id":100,"state_end_token_id":100}`,
	}
	for name, body := range badCases {
		if err := os.WriteFile(filepath.Join(dir, "decision.json"), []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := LoadConfig(dir); err == nil {
			t.Errorf("%s: LoadConfig accepted invalid config", name)
		}
	}
}

func TestBidirectional_ministral3TinyMovesEarlierTokens(t *testing.T) {
	f := false
	bidirDir := makeBidirectionalMinistral3Dir(t, &f)
	causalDir := makeBidirectionalMinistral3Dir(t, nil)

	mBidir, err := decoder.Load(bidirDir, decoder.Options{})
	if err != nil {
		t.Fatalf("load bidirectional ministral3-tiny: %v", err)
	}
	defer mBidir.Close()
	mCausal, err := decoder.Load(causalDir, decoder.Options{})
	if err != nil {
		t.Fatalf("load causal ministral3-tiny: %v", err)
	}
	defer mCausal.Close()

	// Resident feature gate: bidirectional must require FeatBidirectional and be declined on causal GPU backends.
	reqs := mBidir.RequiredResidentFeatures()
	foundBidir := false
	for _, rf := range reqs {
		if rf == darch.FeatBidirectional {
			foundBidir = true
		}
	}
	if !foundBidir {
		t.Fatalf("bidirectional ministral3 RequiredResidentFeatures = %v, missing %q", reqs, darch.FeatBidirectional)
	}

	// Changing the LAST token must change EARLIER tokens' hidden states under is_causal=false,
	// and must leave earlier tokens bit-identical under causal attention.
	seqA := []int{5, 17, 42, 99, 12, 88}
	seqB := []int{5, 17, 42, 99, 12, 200}

	cA, err := mCausal.PromptHiddenAll(context.Background(), seqA)
	if err != nil {
		t.Fatal(err)
	}
	cB, err := mCausal.PromptHiddenAll(context.Background(), seqB)
	if err != nil {
		t.Fatal(err)
	}
	for pos := 0; pos < len(seqA)-1; pos++ {
		for j := range cA[pos] {
			if cA[pos][j] != cB[pos][j] {
				t.Fatalf("causal pos %d[%d] moved when last token changed (%v vs %v)", pos, j, cA[pos][j], cB[pos][j])
			}
		}
	}

	bA, err := mBidir.PromptHiddenAll(context.Background(), seqA)
	if err != nil {
		t.Fatal(err)
	}
	bB, err := mBidir.PromptHiddenAll(context.Background(), seqB)
	if err != nil {
		t.Fatal(err)
	}
	maxDiffPos0 := 0.0
	for j := range bA[0] {
		if d := math.Abs(float64(bA[0][j] - bB[0][j])); d > maxDiffPos0 {
			maxDiffPos0 = d
		}
	}
	if maxDiffPos0 < 1e-4 {
		t.Fatalf("bidirectional pos 0 did not move when last token changed (maxDiff=%g); attention is still causal", maxDiffPos0)
	}
	// Bidirectional pos 0 must also differ from causal pos 0 on the same sequence.
	maxDiffCausal := 0.0
	for j := range bA[0] {
		if d := math.Abs(float64(bA[0][j] - cA[0][j])); d > maxDiffCausal {
			maxDiffCausal = d
		}
	}
	if maxDiffCausal < 1e-4 {
		t.Fatalf("bidirectional pos 0 matched causal pos 0 (maxDiff=%g)", maxDiffCausal)
	}
}

func TestDecide_ministral3BidirectionalEndToEnd(t *testing.T) {
	f := false
	dir := makeBidirectionalMinistral3Dir(t, &f)
	mBB, err := decoder.Load(dir, decoder.Options{})
	if err != nil {
		t.Fatalf("load bidirectional ministral3-tiny: %v", err)
	}
	defer mBB.Close()

	cfg := &Config{
		Labels: map[string][]string{
			KindChoice: {"A", "B", "C", "D"},
			KindScore:  {"A", "B", "C", "D"},
			KindNoul:   {"A", "B"},
		},
		Temperature:             map[string]float64{KindChoice: 1.0, KindScore: 1.0, KindNoul: 1.0},
		NoulOptions:             []string{"false", "true"},
		MaxCandidatesPerRead:    1024,
		MaxQuestions:            512,
		MaxInputTokens:          256,
		ReadoutTokenID:          100,
		StateEndTokenID:         intPtr(101),
		DecisionAttentionLayout: LayoutStateSeesOwnQuestion,
	}
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	dm, err := NewModel(mBB, cfg, stubTokenize(100, 101))
	if err != nil {
		t.Fatal(err)
	}

	req1 := []byte(`{"state":{"ticket":"refund","amount":42},"questions":{"refund":{"type":"noul","instructions":"Approve refund?"},"team":{"type":"choice","instructions":"Route ticket","criteria":{"billing":"Billing desk","support":"General support"}},"risk":{"type":"score","instructions":"Risk level","criteria":["low","mid","high"]}}}`)
	req2 := []byte(`{"state":{"ticket":"phishing","amount":9999},"questions":{"refund":{"type":"noul","instructions":"Approve refund?"},"team":{"type":"choice","instructions":"Route ticket","criteria":{"billing":"Billing desk","support":"General support"}},"risk":{"type":"score","instructions":"Risk level","criteria":["low","mid","high"]}}}`)

	res1, err := dm.Decide(context.Background(), req1)
	if err != nil {
		t.Fatalf("Decide(req1): %v", err)
	}
	res2, err := dm.Decide(context.Background(), req2)
	if err != nil {
		t.Fatalf("Decide(req2): %v", err)
	}
	if len(res1.Answers) != 3 || res1.InputTokens == 0 {
		t.Fatalf("unexpected result: %+v", res1)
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
	if math.Abs(res1.Answers[0].Probs[1]-res2.Answers[0].Probs[1]) < 1e-4 {
		t.Fatalf("decision did not move with state: %.6f vs %.6f", res1.Answers[0].Probs[1], res2.Answers[0].Probs[1])
	}
}
