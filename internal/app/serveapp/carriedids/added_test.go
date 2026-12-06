package carriedids

import (
	"encoding/json"
	"fmt"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/internal/codec"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// chatMLWithAdded is a byte-fallback SentencePiece-style tokenizer.json whose specials select ChatML, with "<b>" and
// "<tool_call>" as non-special added tokens, paired with its template by codec.Template as a model load does.
func chatMLWithAdded(t *testing.T) (*tokenizer.Tokenizer, *chat.Template) {
	t.Helper()
	vocab := map[string]int{"<unk>": 0, "<s>": 1, "</s>": 2}
	for b := range 256 {
		vocab[fmt.Sprintf("<0x%02X>", b)] = len(vocab)
	}
	for _, r := range "▁abcdefghijklmnopqrstuvwxyzH<>/_|\n" {
		if _, ok := vocab[string(r)]; !ok {
			vocab[string(r)] = len(vocab)
		}
	}
	vocab["ab"] = len(vocab)
	added := []map[string]any{{"id": 0, "content": "<unk>", "special": true}, {"id": 1, "content": "<s>", "special": true},
		{"id": 2, "content": "</s>", "special": true}}
	for _, a := range []struct {
		s       string
		special bool
	}{{"<|im_start|>", true}, {"<|im_end|>", true}, {"<b>", false}, {"<tool_call>", false}, {"</tool_call>", false}} {
		vocab[a.s] = len(vocab)
		added = append(added, map[string]any{"id": vocab[a.s], "content": a.s, "special": a.special})
	}
	raw, err := json.Marshal(map[string]any{
		"added_tokens": added,
		"normalizer":   map[string]any{"type": "Replace", "pattern": map[string]string{"String": " "}, "content": "▁"},
		"decoder":      map[string]any{"type": "Sequence", "decoders": []any{}},
		"model": map[string]any{"type": "BPE", "unk_token": "<unk>", "byte_fallback": true, "vocab": vocab,
			"merges": [][2]string{{"a", "b"}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	tk, err := tokenizer.LoadJSONBytes(raw)
	if err != nil {
		t.Fatal(err)
	}
	tm, err := codec.Template(tk)
	if err != nil || tm.Name() != "chatml" {
		t.Fatalf("template %v, %v", tm, err)
	}
	return tk, tm
}

// TestEncodePrompt_carriedNonSpecialAddedTokenIsContent: a carried assistant turn whose content holds a non-special
// added token the content encoding also produces ("<b>") is carried as it stands, while one holding a template marker
// ("<tool_call>", which content never produces) still falls back: a marker id must sit on a special segment.
func TestEncodePrompt_carriedNonSpecialAddedTokenIsContent(t *testing.T) {
	tk, tm := chatMLWithAdded(t)
	id := func(s string) int { v, _ := tk.TokenID(s); return v }
	for _, c := range []struct {
		name, content string
		carried       []int
		used          bool
	}{
		{"non-special added token", "H<b>", []int{id("H"), id("<b>")}, true},
		{"template marker", "H<tool_call>", []int{id("H"), id("<tool_call>")}, false},
	} {
		turns := []chat.Turn{{Role: "user", Content: "hi"}, {Role: "assistant", Content: c.content}, {Role: "user", Content: "ok"}}
		want, err := codec.EncodePrompt(tk, tm, "", turns, nil)
		if err != nil {
			t.Fatal(err)
		}
		ids, out, err := EncodePrompt(tk, tm, "", turns, nil, check(map[int]*Carrier{1: carrier(t, c.carried, false)}), noFallback)
		if err != nil {
			t.Fatal(err)
		}
		if got := out.Used == 1; got != c.used {
			t.Errorf("%s: carried ids used %v, want %v (outcome %+v)", c.name, got, c.used, out)
		}
		if c.used && !slices.Equal(ids, want) {
			t.Errorf("%s: ids %v, want the prompt's own %v", c.name, ids, want)
		}
		if !c.used && !slices.Equal(ids, want) {
			t.Errorf("%s: fallback ids %v, want %v", c.name, ids, want)
		}
	}
}
