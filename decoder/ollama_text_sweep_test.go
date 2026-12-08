package decoder

import (
	"encoding/json"
	"math"
	"os"
	"testing"
)

func runOllamaSweepParity(t *testing.T, ckpt, goldenPath, wantArch string) {
	t.Helper()
	raw, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("read golden %s: %v", goldenPath, err)
	}
	var g struct {
		PromptIDs       []int     `json:"prompt_ids"`
		Argmax          int       `json:"argmax"`
		NNew            int       `json:"n_new"`
		ContinuationIDs []int     `json:"continuation_ids"`
		LastLogits      []float64 `json:"last_logits"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden %s: %v", goldenPath, err)
	}
	m, err := Load(ckpt, Options{Backend: "cpu", DirectLoad: true})
	if err != nil {
		t.Fatalf("load %s: %v", ckpt, err)
	}
	defer m.Close()
	if m.w.Arch.Name != wantArch {
		t.Fatalf("arch = %q, want %q", m.w.Arch.Name, wantArch)
	}
	kv := m.NewCache(0)
	var logits []float32
	for _, id := range g.PromptIDs {
		logits, err = m.forward(id, kv)
		if err != nil {
			t.Fatalf("forward: %v", err)
		}
	}
	if len(logits) != len(g.LastLogits) {
		t.Fatalf("vocab len = %d, want %d", len(logits), len(g.LastLogits))
	}
	var dot, na, nb, maxAbs float64
	gotArgmax := 0
	for i, v := range logits {
		f := float64(v)
		r := g.LastLogits[i]
		dot += f * r
		na += f * f
		nb += r * r
		if d := math.Abs(f - r); d > maxAbs {
			maxAbs = d
		}
		if v > logits[gotArgmax] {
			gotArgmax = i
		}
	}
	cos := dot / (math.Sqrt(na) * math.Sqrt(nb))
	t.Logf("%s parity: argmax=%d (want %d) cosine=%.8f maxAbs=%.3e", wantArch, gotArgmax, g.Argmax, cos, maxAbs)
	if gotArgmax != g.Argmax {
		t.Errorf("%s argmax = %d, want %d", wantArch, gotArgmax, g.Argmax)
	}
	if cos < 0.99999 {
		t.Errorf("%s cosine = %.8f, want >= 0.99999", wantArch, cos)
	}
	if maxAbs > 1e-4 {
		t.Errorf("%s maxAbs = %.3e, want <= 1e-4", wantArch, maxAbs)
	}
	// Multi-token greedy continuation
	nxt := gotArgmax
	for step, wantID := range g.ContinuationIDs {
		if nxt != wantID {
			t.Errorf("%s step %d: got token %d, want %d", wantArch, step, nxt, wantID)
		}
		if step+1 < len(g.ContinuationIDs) {
			l, ferr := m.forward(nxt, kv)
			if ferr != nil {
				t.Fatalf("forward step %d: %v", step+1, ferr)
			}
			best := 0
			for i := 1; i < len(l); i++ {
				if l[i] > l[best] {
					best = i
				}
			}
			nxt = best
		}
	}
}

func TestStarcoder2Tiny_textParity(t *testing.T) {
	runOllamaSweepParity(t, "testdata/starcoder2-tiny", "testdata/starcoder2_tiny_text_golden.json", "starcoder2")
}

func TestGraniteMoeTiny_textParity(t *testing.T) {
	runOllamaSweepParity(t, "testdata/granitemoe-tiny", "testdata/granitemoe_tiny_text_golden.json", "granitemoe")
}

func TestGPTBigCodeTiny_textParity(t *testing.T) {
	runOllamaSweepParity(t, "testdata/gpt-bigcode-tiny", "testdata/gpt_bigcode_tiny_text_golden.json", "gpt_bigcode")
}

func TestQwen1Tiny_textParity(t *testing.T) {
	runOllamaSweepParity(t, "testdata/qwen1-tiny", "testdata/qwen_tiny_text_golden.json", "qwen")
}
