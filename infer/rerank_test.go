package infer

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/decide"
)

// openRerank is the tiny model with "yes" and "no" as single tokens and a context that holds a rerank prompt.
func openRerank(t *testing.T) *Model {
	t.Helper()
	dir := tinyDir(t, chatMLTemplate)
	edit := func(name string, f func(map[string]any)) {
		p := filepath.Join(dir, name)
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		var v map[string]any
		if err := json.Unmarshal(b, &v); err != nil {
			t.Fatal(err)
		}
		f(v)
		writeJSON(t, p, v)
	}
	edit("config.json", func(v map[string]any) { v["max_position_embeddings"] = 600 })
	edit("tokenizer.json", func(v map[string]any) {
		m := v["model"].(map[string]any)
		vocab := m["vocab"].(map[string]any)
		for i, w := range []string{"ye", "yes", "no"} { // in place of three filler symbols, so the ids stay in the model's vocabulary
			for k, id := range vocab {
				if id == float64(255-i) {
					delete(vocab, k)
				}
			}
			vocab[w] = 255 - i
		}
		m["merges"] = []string{"z z", "y e", "ye s", "n o"}
	})
	m, err := Open(t.Context(), dir, WithBackend("cpu"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	return m
}

// TestRerank checks every score against the probability computed from one stand-alone prefill of that document's prompt,
// the order, and the refusals.
func TestRerank(t *testing.T) {
	m := openRerank(t)
	docs := []string{"the sky is blue", "12345", "grass", "the sky is blue"}
	got, err := m.Rerank(t.Context(), "what color?", docs)
	if err != nil {
		t.Fatal(err)
	}
	rr, err := decide.NewReranker(decide.NewPlainTokenizer(m.Tokenizer()), nil)
	if err != nil {
		t.Fatal(err)
	}
	yes, _ := m.Tokenizer().TokenID("yes")
	no, _ := m.Tokenizer().TokenID("no")
	seen := map[int]bool{}
	for k, s := range got {
		seen[s.Index] = true
		ids, err := rr.Prompt("what color?", docs[s.Index])
		if err != nil {
			t.Fatal(err)
		}
		var want float64
		first := true
		out, gen := m.Decoder().Generate(t.Context(), ids, 1, decoder.SamplingParams{LogitProcessor: func(_ []int, l []float32) {
			if first {
				first = false
				want = 1 / (1 + math.Exp(float64(l[no])-float64(l[yes])))
			}
		}})
		for range out {
		}
		if gen.Err() != nil {
			t.Fatal(gen.Err())
		}
		if math.Abs(s.Score-want) > 1e-6 {
			t.Errorf("document %d scored %v, want %v", s.Index, s.Score, want)
		}
		if k > 0 && (s.Score > got[k-1].Score || s.Score == got[k-1].Score && s.Index < got[k-1].Index) {
			t.Errorf("out of order at %d: %+v", k, got)
		}
	}
	if len(got) != len(docs) || len(seen) != len(docs) {
		t.Errorf("got %+v, want each of %d documents once", got, len(docs))
	}

	if _, err := m.Rerank(t.Context(), " ", docs); err == nil {
		t.Error("an empty query was accepted")
	}
	if _, err := m.Rerank(t.Context(), "q", []string{"a", strings.Repeat("long ", 200)}); err == nil || !strings.Contains(err.Error(), "document 1") {
		t.Errorf("a document over the context = %v, want an error naming it", err)
	}
	if _, err := openTiny(t, chatMLTemplate).Rerank(t.Context(), "q", docs); err == nil {
		t.Error("a tokenizer with no single yes/no token was accepted")
	}
}
