package decoder

import (
	"encoding/json"
	"math"
	"os"
	"testing"
)

func runTinyTextParity(t *testing.T, archName, ckptDir, goldenPath string) {
	t.Helper()
	raw, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		PromptIDs       []int     `json:"prompt_ids"`
		Argmax          int       `json:"argmax"`
		LastLogits      []float32 `json:"last_logits"`
		ContinuationIDs []int     `json:"continuation_ids"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	m, err := Load(ckptDir, Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	if m.w.Arch.Name != archName {
		t.Fatalf("arch.Name = %q, want %s", m.w.Arch.Name, archName)
	}

	c := m.NewCache(0)
	var logits []float32
	for _, id := range g.PromptIDs {
		logits, err = m.forward(id, c)
		if err != nil {
			t.Fatalf("forward(%d): %v", id, err)
		}
	}

	gotArgmax := argmaxF32(logits)
	cos := cosine32(logits, g.LastLogits)
	var maxAbs float64
	for i := range logits {
		if d := math.Abs(float64(logits[i] - g.LastLogits[i])); d > maxAbs {
			maxAbs = d
		}
	}
	t.Logf("%s text parity: argmax=%d (want %d) cosine=%.8f maxAbs=%.3e", archName, gotArgmax, g.Argmax, cos, maxAbs)
	if gotArgmax != g.Argmax {
		t.Fatalf("argmax got=%d want=%d (cosine=%.8f maxAbs=%.3e)", gotArgmax, g.Argmax, cos, maxAbs)
	}
	if cos < 0.99999 {
		t.Fatalf("cosine=%.8f < 0.99999", cos)
	}

	cont := []int{gotArgmax}
	cur := gotArgmax
	for len(cont) < len(g.ContinuationIDs) {
		logits, err = m.forward(cur, c)
		if err != nil {
			t.Fatalf("decode(%d): %v", cur, err)
		}
		cur = argmaxF32(logits)
		cont = append(cont, cur)
	}
	for i := range g.ContinuationIDs {
		if cont[i] != g.ContinuationIDs[i] {
			t.Fatalf("continuation mismatch at %d: got %v want %v", i, cont, g.ContinuationIDs)
		}
	}
}

func TestGlm4Tiny_textParity(t *testing.T) {
	runTinyTextParity(t, "glm4", "testdata/glm4-tiny", "testdata/glm4_tiny_text_golden.json")
}

func TestExaone4Tiny_textParity(t *testing.T) {
	runTinyTextParity(t, "exaone4", "testdata/exaone4-tiny", "testdata/exaone4_tiny_text_golden.json")
}

func TestOlmo2Tiny_textParity(t *testing.T) {
	runTinyTextParity(t, "olmo2", "testdata/olmo2-tiny", "testdata/olmo2_tiny_text_golden.json")
}
