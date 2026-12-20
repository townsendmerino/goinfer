//go:build realckpt

// REAL-WEIGHT check for a released Muse Glimmer GGUF (GOINFER_MUSE_GLIMMER_GGUF names it; 1.0 Q4_K_M or 1.5 INT4-Q4_K):
// loads it on CPU, verifies zero PreTokenizerDecline, and checks two greedy continuations. The one-word answer alone does
// not show a wrong q/k row order; the code body does.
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

	for _, tc := range []struct {
		prompt, want string
		tokens       int
	}{
		{"The capital of France is", "Paris", 16},
		{"def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n", "a, b = b, a + b", 48},
	} {
		ids, err := tok.Encode(tc.prompt, true)
		if err != nil {
			t.Fatalf("Encode: %v", err)
		}
		ch, gen := m.Generate(context.Background(), ids, tc.tokens, SamplingParams{Temperature: 0})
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
		t.Logf("Muse Glimmer greedy: %q -> %q", tc.prompt, out)
		if !strings.Contains(out, tc.want) {
			t.Errorf("continuation of %q = %q, want it to contain %q", tc.prompt, out, tc.want)
		}
	}
}
