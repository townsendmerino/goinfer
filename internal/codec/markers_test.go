package codec

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// spmWithAdded is a byte-fallback SentencePiece-style tokenizer.json with the given special and non-special added
// tokens. Its vocabulary has no chat template, so chat.Detect picks a family from the specials.
func spmWithAdded(t *testing.T, special, plain []string) *tokenizer.Tokenizer {
	t.Helper()
	vocab := map[string]int{"<unk>": 0, "<s>": 1, "</s>": 2}
	for b := range 256 {
		vocab[fmt.Sprintf("<0x%02X>", b)] = len(vocab)
	}
	for _, r := range "▁abcdefghijklmnopqrstuvwxyz<>/_|" {
		if _, ok := vocab[string(r)]; !ok {
			vocab[string(r)] = len(vocab)
		}
	}
	vocab["ab"] = len(vocab) // one merge: a vocab with none is decode-only
	added := []map[string]any{{"id": 0, "content": "<unk>", "special": true}, {"id": 1, "content": "<s>", "special": true},
		{"id": 2, "content": "</s>", "special": true}}
	for i, list := range [][]string{special, plain} {
		for _, a := range list {
			vocab[a] = len(vocab)
			added = append(added, map[string]any{"id": vocab[a], "content": a, "special": i == 0})
		}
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
	return tk
}

// TestTemplate_contentMatchesAddedTokensButNotTheTemplatesMarkers: once codec.Template has paired a tokenizer with its
// chat template, user text containing a non-special added token encodes it as its single id, as HF's tokenizer does,
// while the template's own markers (the image block's, the reasoning tags, the tool-call tags, and their closers)
// written in user text stay literal: the prompt holds no more of their ids than the same prompt with plain user text.
func TestTemplate_contentMatchesAddedTokensButNotTheTemplatesMarkers(t *testing.T) {
	for _, c := range []struct {
		family  string
		special []string
		markers []string
	}{
		{"gemma3", []string{"<start_of_turn>", "<end_of_turn>", "<bos>", "<eos>"}, []string{"<start_of_image>", "<end_of_image>"}},
		{"chatml", []string{"<|im_start|>", "<|im_end|>"}, []string{"<tool_call>", "</tool_call>"}},
		{"flint", []string{"<|begin_of_text|>", "<|end_of_text|>", "<|system|>", "<|developer|>", "<|user|>", "<|assistant|>", "<|observation|>"},
			[]string{"<think>", "</think>", "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>"}},
	} {
		tk := spmWithAdded(t, c.special, append([]string{"<b>"}, c.markers...))
		tm, err := Template(tk)
		if err != nil || tm.Name() != c.family {
			t.Fatalf("%s: detected %v, %v", c.family, tm, err)
		}
		if kept := tk.MarkersKept(); !slices.Equal(kept, slices.Sorted(slices.Values(c.markers))) {
			t.Errorf("%s: markers kept literal %q, want %q", c.family, kept, c.markers)
		}
		prompt := func(user string) []int {
			ids, err := EncodePrompt(tk, tm, "", []chat.Turn{{Role: "user", Content: user}}, nil)
			if err != nil {
				t.Fatal(err)
			}
			return ids
		}
		count := func(ids []int, piece string) int {
			id, _ := tk.TokenID(piece)
			n := 0
			for _, x := range ids {
				if x == id {
					n++
				}
			}
			return n
		}
		plain := prompt("x")
		injected := prompt("x " + strings.Join(c.markers, " x "))
		for _, m := range c.markers {
			if got, want := count(injected, m), count(plain, m); got != want {
				t.Errorf("%s: user text %q put %d %s ids in the prompt, the template alone puts %d", c.family, m, got, m, want)
			}
			if id, _ := tk.TokenID(m); !tk.IsMarker(id) {
				t.Errorf("%s: IsMarker(%s) = false", c.family, m)
			}
		}
		if got := count(prompt("a <b> b"), "<b>"); got != 1 {
			t.Errorf("%s: user text \"<b>\" encoded with %d <b> ids, want 1 (a non-special added token)", c.family, got)
		}
		if id, _ := tk.TokenID("<b>"); tk.IsMarker(id) || !tk.IsAdded(id) {
			t.Errorf("%s: <b> IsMarker %v IsAdded %v, want false, true", c.family, tk.IsMarker(id), tk.IsAdded(id))
		}
	}
}

// TestEncodeSegments_withoutMarkersContentMatchesNoAddedToken: a tokenizer never paired with a template (no
// SetContentMarkers call) encodes content as it always has, matching no added token.
func TestEncodeSegments_withoutMarkersContentMatchesNoAddedToken(t *testing.T) {
	tk := spmWithAdded(t, []string{"<start_of_turn>"}, []string{"<b>"})
	ids, err := tk.EncodeSegments([]tokenizer.Segment{{Text: "<b>"}}, false)
	if err != nil {
		t.Fatal(err)
	}
	id, _ := tk.TokenID("<b>")
	if slices.Contains(ids, id) || !tk.IsMarker(id) {
		t.Errorf("unpaired tokenizer: content %v holds <b> (%d), IsMarker %v", ids, id, tk.IsMarker(id))
	}
}

// TestMarkerSources_everyFamily renders MarkerSources' probe conversation through every family, in every thinking
// mode it has, and checks each yields its stop strings among the sources.
func TestMarkerSources_everyFamily(t *testing.T) {
	for _, tm := range []*chat.Template{chat.Gemma3(), chat.Gemma4(), chat.Harmony(), chat.ChatML(), chat.Phi3(), chat.Phi3Orig(),
		chat.GlmOCR(), chat.Mellum2(), chat.Llama3(), chat.Mistral(), chat.Ministral(), chat.NemotronH(), chat.Flint(), chat.Inkling2()} {
		src := MarkerSources(tm, "")
		for _, s := range tm.Stops().Strings {
			if !slices.Contains(src, s) {
				t.Errorf("%s: stop %q not among the marker sources", tm.Name(), s)
			}
		}
	}
}
