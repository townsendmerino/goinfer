package decoder

import (
	"encoding/json"
	"errors"
	"io/fs"
	"math"
	"os"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
)

// TestLFM3Tiny_textParity verifies the lfm3 tri-hybrid forward (conv + sliding_attention +
// full_attention, head-wise sigmoid attention gate, zero-tail partial RoPE, and sandwich norms
// on both conv and attention layers) against LiquidAI/LFM3-1.7B's modeling_lfm3.py.
func TestLFM3Tiny_textParity(t *testing.T) {
	raw, err := os.ReadFile("testdata/lfm3_tiny_text_golden.json")
	if errors.Is(err, fs.ErrNotExist) {
		t.Skip("no lfm3 tiny golden")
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
	const ckpt = "testdata/lfm3-tiny"
	if _, err := os.Stat(ckpt); errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no tiny checkpoint (%s)", ckpt)
	}
	m, err := Load(ckpt, Options{Quant: "f32"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()
	if m.w.Arch.Name != "lfm3" {
		t.Fatalf("arch = %q, want lfm3", m.w.Arch.Name)
	}
	if m.w.Arch.NormPlacement != darch.NormSandwich4 {
		t.Fatalf("NormPlacement = %v, want NormSandwich4", m.w.Arch.NormPlacement)
	}
	if m.w.Arch.AttnGate != darch.GateSigmoid {
		t.Fatalf("AttnGate = %v, want GateSigmoid", m.w.Arch.AttnGate)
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
	t.Logf("lfm3-tiny parity: argmax=%d cosine=%.8f maxAbs=%.3e over %d vocab",
		got, cos, maxAbs, len(g.LastLogits))
	if cos < 0.99999 {
		t.Errorf("cosine = %.8f < 0.99999 (maxAbs=%.3e)", cos, maxAbs)
	}
	if maxAbs > 1e-4 {
		t.Errorf("maxAbs = %.3e > 1e-4", maxAbs)
	}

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
