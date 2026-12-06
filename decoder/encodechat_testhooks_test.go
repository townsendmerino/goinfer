//go:build goinfer_testhooks

package decoder

import (
	"encoding/json"
	"fmt"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/internal/codec"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// encodeChatTokenizer is a byte-fallback SentencePiece-style tokenizer.json whose specials select one chat family and
// whose non-special added tokens are newline and tab runs and an HTML tag, as Gemma 3's are.
func encodeChatTokenizer(t *testing.T, specials []string) *tokenizer.Tokenizer {
	t.Helper()
	vocab := map[string]int{"<unk>": 0, "<s>": 1, "</s>": 2}
	for b := range 256 {
		vocab[fmt.Sprintf("<0x%02X>", b)] = len(vocab)
	}
	for _, r := range "▁abcdefghijklmnopqrstuvwxyz<>/|_" {
		if _, ok := vocab[string(r)]; !ok {
			vocab[string(r)] = len(vocab)
		}
	}
	vocab["ab"] = len(vocab)
	added := []map[string]any{{"id": 0, "content": "<unk>", "special": true}, {"id": 1, "content": "<s>", "special": true},
		{"id": 2, "content": "</s>", "special": true}}
	for i, list := range [][]string{specials, {"\n\n", "\n\n\n", "\t\t", "<table>", "</table>"}} {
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

// TestEncodeChatForTest_matchesTheServer: for each family, the ids EncodeChatForTest gives a prompt with newline runs,
// tab runs and an HTML tag are the server's (codec.Template, then codec.EncodePrompt), and differ from a bare
// chat.Detect pairing's, which leaves those non-special added tokens split.
func TestEncodeChatForTest_matchesTheServer(t *testing.T) {
	const prompt = "a\n\nb\n\n\nc\t\td <table>x</table>"
	for _, c := range []struct {
		family   string
		specials []string
	}{
		{"gemma3", []string{"<start_of_turn>", "<end_of_turn>", "<bos>", "<eos>"}},
		{"gemma4", []string{"<|turn>", "<turn|>", "<bos>", "<eos>"}},
		{"chatml", []string{"<|im_start|>", "<|im_end|>"}},
		{"llama3", []string{"<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"}},
	} {
		got, err := EncodeChatForTest(encodeChatTokenizer(t, c.specials), prompt)
		if err != nil {
			t.Fatalf("%s: %v", c.family, err)
		}
		tk := encodeChatTokenizer(t, c.specials)
		tm, err := codec.Template(tk)
		if err != nil || tm.Name() != c.family {
			t.Fatalf("%s: detected %v, %v", c.family, tm, err)
		}
		want, err := codec.EncodePrompt(tk, tm, "", []chat.Turn{{Role: "user", Content: prompt}}, nil)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want) {
			t.Errorf("%s: EncodeChatForTest %v\nserver           %v", c.family, got, want)
		}
		bare := encodeChatTokenizer(t, c.specials)
		bt, err := chat.Detect(chat.Meta{ChatTemplate: bare.ChatTemplate(), HasToken: bare.Has})
		if err != nil {
			t.Fatal(err)
		}
		old, err := bare.EncodeSegments(bt.RenderSegments("", []chat.Turn{{Role: "user", Content: prompt}}), false)
		if err != nil {
			t.Fatal(err)
		}
		if slices.Equal(old, want) {
			t.Errorf("%s: a bare chat.Detect pairing gives the server's ids; the prompt does not exercise the content encoding", c.family)
		}
	}
}
