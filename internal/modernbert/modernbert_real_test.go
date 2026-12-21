//go:build realckpt

package modernbert

import (
	"encoding/json"
	"errors"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// TestModernBERT_realWeightOracle verifies Load, EncodePair, and Rerank on a real
// ModernBertForSequenceClassification checkpoint (e.g. Alibaba-NLP/gte-reranker-modernbert-base)
// against PyTorch AutoModelForSequenceClassification fp32 logits in ref.json.
func TestModernBERT_realWeightOracle(t *testing.T) {
	dir := os.Getenv("GOINFER_MODERNBERT_DIR")
	if dir == "" {
		t.Skip("GOINFER_MODERNBERT_DIR unset")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no ref.json in %s", dir)
	}
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Query string `json:"query"`
		Docs  []struct {
			Text     string  `json:"text"`
			InputIDs []int   `json:"input_ids"`
			Logit    float64 `json:"logit"`
		} `json:"docs"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	if len(ref.Docs) == 0 {
		t.Fatal("ref.json has 0 docs")
	}

	m, err := Load(dir)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()
	docTexts := make([]string, len(ref.Docs))
	for i, d := range ref.Docs {
		docTexts[i] = d.Text
		ids, err := m.EncodePair(ref.Query, d.Text)
		if err != nil {
			t.Fatalf("EncodePair[%d]: %v", i, err)
		}
		if len(ids) != len(d.InputIDs) {
			t.Fatalf("doc[%d] len(ids)=%d want %d (got=%v want=%v)", i, len(ids), len(d.InputIDs), ids, d.InputIDs)
		}
		for j := range ids {
			if ids[j] != d.InputIDs[j] {
				t.Fatalf("doc[%d] id[%d]=%d want %d", i, j, ids[j], d.InputIDs[j])
			}
		}
	}
	scores, totalToks, err := m.Rerank(ref.Query, docTexts)
	if err != nil {
		t.Fatalf("Rerank: %v", err)
	}
	t.Logf("Rerank scored %d docs (%d total tokens)", len(scores), totalToks)
	for i, d := range ref.Docs {
		diff := math.Abs(scores[i] - d.Logit)
		t.Logf("doc[%d]: got=%.6f want=%.6f diff=%.3e", i, scores[i], d.Logit, diff)
		if diff > 1e-3 {
			t.Fatalf("doc[%d] logit diff=%.3e > 1e-3 (got=%.6f want=%.6f)", i, diff, scores[i], d.Logit)
		}
	}
}
