package decoder

import (
	"compress/gzip"
	"context"
	"encoding/json"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
)

// TestLlamaNSATiny_textParity verifies the llama-nsa CPU forward (mean-pooled block compression,
// top-K block selection, sliding-window branch, and 3-way sigmoid gating) against refforward's float64
// golden (decoder/testdata/llama_nsa_tiny_text_golden.json, generated in refforward_goldens_test.go) on both
// sequential single-token and batched-prefill paths, plus a 6-token greedy continuation. refforward's
// implementation follows fla-org/native-sparse-attention's ops/naive.py and was compared in float64 with a
// run of it; the released Triton kernel was not run (refforward's docs/anchors.md, "C14 llama-nsa"). The
// checkpoint is two committed files, testdata/llama_nsa_tiny_config.json and
// testdata/llama_nsa_tiny.safetensors.gz, unpacked here into a temporary directory; the golden's generator
// unpacks the same two.
func TestLlamaNSATiny_textParity(t *testing.T) {
	raw, err := os.ReadFile("testdata/llama_nsa_tiny_text_golden.json")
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

	cfg, err := os.ReadFile("testdata/llama_nsa_tiny_config.json")
	if err != nil {
		t.Fatalf("read config: %v", err)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfg, 0o600); err != nil {
		t.Fatalf("write config.json: %v", err)
	}
	gzf, err := os.Open("testdata/llama_nsa_tiny.safetensors.gz")
	if err != nil {
		t.Fatalf("open weights gz: %v", err)
	}
	defer gzf.Close()
	gr, err := gzip.NewReader(gzf)
	if err != nil {
		t.Fatalf("gzip reader: %v", err)
	}
	defer gr.Close()
	out, err := os.Create(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatalf("create model.safetensors: %v", err)
	}
	if _, err := io.Copy(out, gr); err != nil {
		_ = out.Close()
		t.Fatalf("decompress weights: %v", err)
	}
	if err := out.Close(); err != nil {
		t.Fatalf("close model.safetensors: %v", err)
	}

	m, err := Load(dir, Options{Quant: "f32"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()
	if m.w.Arch.Name != "llama-nsa" || m.w.Arch.NSA == nil {
		t.Fatalf("unexpected arch: %q nsa=%+v", m.w.Arch.Name, m.w.Arch.NSA)
	}

	// 1. Sequential single-token forward + 6-token greedy continuation.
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
	checkNSALogits(t, "sequential", logits, g.LastLogits, g.Argmax)

	cont := []int{sampling.Argmax(logits)}
	for len(cont) < g.NNew {
		next, err := m.forward(cont[len(cont)-1], cache)
		if err != nil {
			t.Fatalf("continuation step %d: %v", len(cont), err)
		}
		cont = append(cont, sampling.Argmax(next))
	}
	if !slices.Equal(cont, g.ContinuationIDs) {
		t.Errorf("continuation = %v, want %v", cont, g.ContinuationIDs)
	}

	// 2. Batched prefill (ForwardN) must match the same float64 golden.
	bCache := m.NewCache(len(g.PromptIDs) + g.NNew)
	bLogits, err := m.forwardN(context.Background(), g.PromptIDs, bCache)
	if err != nil {
		t.Fatalf("forwardN: %v", err)
	}
	checkNSALogits(t, "batched", bLogits[len(bLogits)-1], g.LastLogits, g.Argmax)
}

func checkNSALogits(t *testing.T, label string, got []float32, want []float64, wantArgmax int) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: got %d logits, want %d", label, len(got), len(want))
	}
	if arg := sampling.Argmax(got); arg != wantArgmax {
		t.Errorf("%s: argmax = %d, want %d", label, arg, wantArgmax)
	}
	var dot, na, nb, maxAbs float64
	for i, w := range want {
		a := float64(got[i])
		dot += a * w
		na += a * a
		nb += w * w
		if d := math.Abs(a - w); d > maxAbs {
			maxAbs = d
		}
	}
	cos := dot / (math.Sqrt(na) * math.Sqrt(nb))
	t.Logf("%s: cosine=%.8f maxAbs=%.6e", label, cos, maxAbs)
	if cos < 0.999999 {
		t.Errorf("%s: cosine = %.8f, want >= 0.999999", label, cos)
	}
	if maxAbs > 1e-4 {
		t.Errorf("%s: maxAbs = %.6e, want <= 1e-4", label, maxAbs)
	}
}
