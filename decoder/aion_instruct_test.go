package decoder

import (
	"encoding/json"
	"errors"
	"io/fs"
	"math"
	"os"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
)

// TestAionInstructTiny_textParity verifies the aion_instruct forward path (per-head QK RMSNorm,
// irregular layer_types sliding/full schedule, per-layer-type YaRN vs default RoPE, decoupled
// head_dim, and tied embeddings) against the HF reference modeling_aion_instruct.py.
func TestAionInstructTiny_textParity(t *testing.T) {
	raw, err := os.ReadFile("testdata/aion_instruct_tiny_text_golden.json")
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip("no aion_instruct tiny golden")
	}
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		PromptIDs       []int     `json:"prompt_ids"`
		Argmax          int       `json:"argmax"`
		LastLogits      []float64 `json:"last_logits"`
		NNew            int       `json:"n_new"`
		ContinuationIDs []int     `json:"continuation_ids"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}
	const ckpt = "testdata/aion-instruct-tiny"
	if _, err := os.Stat(ckpt); errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no tiny checkpoint (%s)", ckpt)
	}
	m, err := Load(ckpt, Options{Quant: "f32"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()
	if m.w.Arch.Name != "aion_instruct" {
		t.Fatalf("arch = %q, want aion_instruct", m.w.Arch.Name)
	}
	if m.w.Arch.HeadDim != 32 {
		t.Fatalf("HeadDim = %d, want 32", m.w.Arch.HeadDim)
	}
	if !m.w.Arch.TiedLMHead {
		t.Fatal("TiedLMHead = false, want true")
	}

	cache := m.NewCache(len(g.PromptIDs) + g.NNew)
	for _, id := range g.PromptIDs[:len(g.PromptIDs)-1] {
		if _, err := m.runLayers(id, cache); err != nil {
			t.Fatalf("prefill runLayers: %v", err)
		}
	}
	logits, err := m.forward(g.PromptIDs[len(g.PromptIDs)-1], cache)
	if err != nil {
		t.Fatalf("forward: %v", err)
	}
	if len(logits) != len(g.LastLogits) {
		t.Fatalf("got %d logits, want %d", len(logits), len(g.LastLogits))
	}
	got := sampling.Argmax(logits)
	if got != g.Argmax {
		t.Errorf("argmax = %d, want %d", got, g.Argmax)
	}
	var dot, na, nb, maxAbs float64
	for i, want := range g.LastLogits {
		a := float64(logits[i])
		if d := math.Abs(a - want); d > maxAbs {
			maxAbs = d
		}
		dot += a * want
		na += a * a
		nb += want * want
	}
	cos := dot / (math.Sqrt(na)*math.Sqrt(nb) + 1e-12)
	t.Logf("aion-instruct-tiny parity: argmax=%d cosine=%.8f maxAbs=%.3e over %d vocab",
		got, cos, maxAbs, len(g.LastLogits))
	if cos < 0.99999 {
		t.Errorf("cosine = %.8f < 0.99999 (maxAbs=%.3e)", cos, maxAbs)
	}
	if maxAbs > 1e-4 {
		t.Errorf("maxAbs = %.3e > 1e-4", maxAbs)
	}

	// Verify greedy continuation tokens match HF.
	nextID := got
	for step, wantID := range g.ContinuationIDs {
		if nextID != wantID {
			t.Errorf("step %d: got token %d, want %d", step, nextID, wantID)
		}
		if step+1 < len(g.ContinuationIDs) {
			nextLogits, err := m.forward(nextID, cache)
			if err != nil {
				t.Fatalf("decode step %d: %v", step, err)
			}
			nextID = sampling.Argmax(nextLogits)
		}
	}
}
