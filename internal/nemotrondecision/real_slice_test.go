//go:build realckpt

package nemotrondecision

import (
	"context"
	"encoding/json"
	"errors"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestNemotronDecision_realSliceOracle verifies goinfer's bidirectional ministral3 backbone,
// tokenizer, prompt encoder, and lm_head option scorer against PyTorch Ministral3ForCausalLM
// (is_causal=False, fp32 CPU) on a real-weight BF16 layer slice in GOINFER_NEMOTRON_DECISION_SLICE.
func TestNemotronDecision_realSliceOracle(t *testing.T) {
	testgate.RequireHeavy(t)
	dir := os.Getenv("GOINFER_NEMOTRON_DECISION_SLICE")
	if dir == "" {
		t.Skip("GOINFER_NEMOTRON_DECISION_SLICE unset")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no ref.json in %s", dir)
	}
	if err != nil {
		t.Fatalf("read ref.json: %v", err)
	}
	var ref struct {
		Request json.RawMessage `json:"request"`
		Answers []struct {
			Name         string    `json:"name"`
			Type         string    `json:"type"`
			Options      []string  `json:"options"`
			InputIDs     []int     `json:"input_ids"`
			CandidateIDs []int     `json:"candidate_ids"`
			Probs        []float64 `json:"probs"`
		} `json:"answers"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatalf("parse ref.json: %v", err)
	}

	dcfg, err := LoadConfig(dir)
	if err != nil {
		t.Fatalf("LoadConfig: %v", err)
	}
	tk, err := tokenizer.Load(dir)
	if err != nil {
		t.Fatalf("tokenizer.Load: %v", err)
	}
	tokFn := TokenizerFunc(tk)
	batches, err := Prepare(ref.Request, tokFn, dcfg, 0)
	if err != nil {
		t.Fatalf("Prepare: %v", err)
	}
	if len(batches) != len(ref.Answers) {
		t.Fatalf("Prepare batches=%d want %d", len(batches), len(ref.Answers))
	}
	for i, b := range batches {
		want := ref.Answers[i]
		if len(b.InputIDs) != len(want.InputIDs) {
			t.Fatalf("q[%d] %s: len(InputIDs)=%d want %d", i, want.Name, len(b.InputIDs), len(want.InputIDs))
		}
		for j := range b.InputIDs {
			if b.InputIDs[j] != want.InputIDs[j] {
				t.Fatalf("q[%d] %s: InputIDs[%d]=%d want %d", i, want.Name, j, b.InputIDs[j], want.InputIDs[j])
			}
		}
		for j := range b.Question.CandidateIDs {
			if b.Question.CandidateIDs[j] != want.CandidateIDs[j] {
				t.Fatalf("q[%d] %s: CandidateIDs[%d]=%d want %d", i, want.Name, j, b.Question.CandidateIDs[j], want.CandidateIDs[j])
			}
		}
	}

	for _, tc := range []struct {
		quant   string
		maxDiff float64
	}{
		{"", 1e-4},
		{"int8int8", 0.10},
	} {
		label := tc.quant
		if label == "" {
			label = "f32"
		}
		t.Run(label, func(t *testing.T) {
			backbone, err := decoder.Load(dir, decoder.Options{Backend: "cpu", Quant: tc.quant, ResidentContext: 256})
			if err != nil {
				t.Fatalf("decoder.Load(%s): %v", label, err)
			}
			defer backbone.Close()
			dm, err := NewModel(backbone, dcfg, tokFn)
			if err != nil {
				t.Fatalf("NewModel: %v", err)
			}
			res, err := dm.Decide(context.Background(), ref.Request)
			if err != nil {
				t.Fatalf("Decide: %v", err)
			}
			for i, got := range res.Answers {
				want := ref.Answers[i]
				var maxD float64
				for j := range got.Probs {
					if d := math.Abs(got.Probs[j] - want.Probs[j]); d > maxD {
						maxD = d
					}
				}
				t.Logf("%s %s (%s): got=%v want=%v maxAbsProbDiff=%.3e", label, got.ID, got.Type, got.Probs, want.Probs, maxD)
				if maxD > tc.maxDiff {
					t.Fatalf("%s %s: maxAbsProbDiff=%.3e > %.1e", label, got.ID, maxD, tc.maxDiff)
				}
			}
		})
	}
}
