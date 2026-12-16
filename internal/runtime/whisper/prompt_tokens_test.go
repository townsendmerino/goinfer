package whisper

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/tokenizer"
)

// byteTokenizer is a byte-level tokenizer of printable ASCII, a token a byte, with one special token.
func byteTokenizer(t *testing.T) *tokenizer.Tokenizer {
	t.Helper()
	vocab := map[string]int{"Ġ": 0}
	for b := '!'; b <= '~'; b++ {
		vocab[string(b)] = len(vocab)
	}
	vocab["~~"] = len(vocab) // the one merge, which an encoder must have
	raw, err := json.Marshal(map[string]any{
		"added_tokens":  []any{map[string]any{"id": 200, "content": "<|endoftext|>", "special": true}},
		"pre_tokenizer": map[string]any{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
		"decoder":       map[string]any{"type": "ByteLevel"},
		"model":         map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{"~ ~"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "tokenizer.json")
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	tk, err := tokenizer.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	return tk
}

// TestPromptTokens: one leading space and the trimmed text, a spelled special token as text, and only the end of a very long text.
func TestPromptTokens(t *testing.T) {
	tr := &Transcriber{Tok: byteTokenizer(t)}
	for text, want := range map[string]string{
		"Gordi":             " Gordi",
		" \n Gordi, Ada \t": " Gordi, Ada",
		"a<|endoftext|>b":   " a<|endoftext|>b",
		"":                  "",
		" \n ":              "",
		strings.Repeat("x", promptBytes) + "é" + strings.Repeat("y", promptBytes-1): " " + strings.Repeat("y", promptBytes-1),
	} {
		ids, err := tr.PromptTokens(text)
		if err != nil {
			t.Fatalf("%.20q: %v", text, err)
		}
		got, err := tr.Tok.Decode(ids)
		if err != nil {
			t.Fatal(err)
		}
		if got != want || len(ids) != len(want) {
			t.Errorf("%.20q: %d tokens spelling %.40q, want %d spelling %.40q", text, len(ids), got, len(want), want)
		}
	}
}
