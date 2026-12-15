//go:build realckpt

// REAL-WEIGHT check for Muse-Glimmer-30B (meta-models/Muse-Glimmer-30B-GGUF Q4_K_M):
// loads the released Q4_K_M GGUF on CPU, verifies zero PreTokenizerDecline (pre="llama4"),
// and checks greedy coherence on "The capital of France is".
package decoder

import (
	"context"
	"os"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/tokenizer"
)

func TestMuseGlimmerReal_Q4KM_coherence(t *testing.T) {
	path := os.Getenv("GOINFER_MUSE_GLIMMER_GGUF")
	if path == "" {
		path = "testdata/muse-glimmer-30b-gguf/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf"
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("released Muse-Glimmer-30B GGUF not present at %s: %v", path, err)
	}

	tok, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatalf("LoadGGUF tokenizer(%s): %v", path, err)
	}
	if dec := tok.PreTokenizerDecline(); dec != "" {
		t.Fatalf("unexpected PreTokenizerDecline: %s", dec)
	}

	m, err := Load(path, Options{Backend: "cpu", Quant: "int4"})
	if err != nil {
		t.Fatalf("Load(%s): %v", path, err)
	}
	defer m.Close()

	if m.w.Arch.Name != "muse_glimmer" {
		t.Fatalf("arch.Name = %q, want muse_glimmer", m.w.Arch.Name)
	}

	prompt := "The capital of France is"
	ids, err := tok.Encode(prompt, true)
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	ch, gen := m.Generate(context.Background(), ids, 16, SamplingParams{Temperature: 0})
	var outIDs []int
	for id := range ch {
		outIDs = append(outIDs, id)
	}
	if err := gen.Err(); err != nil {
		t.Fatalf("Generate: %v", err)
	}
	out, err := tok.Decode(outIDs)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	t.Logf("Muse-Glimmer-30B Q4_K_M greedy: %q -> %q", prompt, out)
	if !strings.Contains(out, "Paris") {
		t.Fatalf("expected coherent completion containing \"Paris\", got %q", out)
	}
}
