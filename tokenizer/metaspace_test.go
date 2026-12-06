package tokenizer

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"
)

// metaspaceTokenizerJSON is a small byte-fallback BPE tokenizer.json with a Metaspace pre-tokenizer and no
// normalizer, in the shape Mistral's tokenizer.json files use. The vocab is built in the same order as the file the
// want ids in TestLoad_metaspacePreTokenizerMatchesHF were read from (HF tokenizers 0.23.3, add_special_tokens=False).
func metaspaceTokenizerJSON(t *testing.T, prepend string, split bool, decoder any) []byte {
	t.Helper()
	const m = spaceMarker
	pieces := []string{"<unk>", "<s>", "</s>"}
	for b := range 256 {
		pieces = append(pieces, fmt.Sprintf("<0x%02X>", b))
	}
	for _, r := range "abcdefghijklmnopqrstuvwxyzHW!,." {
		pieces = append(pieces, string(r))
	}
	pieces = append(pieces, m)
	merges := [][2]string{{m, "h"}, {m + "h", "e"}, {"l", "l"}, {m + "he", "ll"}, {m + "hell", "o"}, {m, "w"}, {"o", "r"},
		{m + "w", "or"}, {"l", "d"}, {m + "wor", "ld"}, {m, "H"}, {m + "H", "i"}, {m, "a"}, {"a", "b"}, {m, m}, {m + m, m}}
	vocab := map[string]int{}
	add := func(p string) {
		if _, ok := vocab[p]; !ok {
			vocab[p] = len(vocab)
		}
	}
	for _, p := range pieces {
		add(p)
	}
	for _, mg := range merges {
		add(mg[0] + mg[1])
	}
	var added []map[string]any
	for i, c := range pieces[:3] {
		added = append(added, map[string]any{"id": i, "content": c, "special": true})
	}
	if decoder == nil {
		decoder = map[string]any{"type": "Sequence", "decoders": []any{
			map[string]any{"type": "Replace", "pattern": map[string]string{"String": m}, "content": " "},
			map[string]any{"type": "ByteFallback"}, map[string]any{"type": "Fuse"},
			map[string]any{"type": "Strip", "content": " ", "start": 1, "stop": 0}}}
	}
	doc := map[string]any{
		"added_tokens":  added,
		"normalizer":    nil,
		"pre_tokenizer": map[string]any{"type": "Metaspace", "replacement": m, "prepend_scheme": prepend, "split": split},
		"decoder":       decoder,
		"model": map[string]any{"type": "BPE", "unk_token": "<unk>", "fuse_unk": true, "byte_fallback": true,
			"vocab": vocab, "merges": merges},
	}
	raw, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

// TestLoad_metaspacePreTokenizerMatchesHF pins goinfer's ids for a Metaspace tokenizer.json to HF's own, for every
// prepend_scheme and split setting: the ▁ prefix goes on a piece that does not already start with one (under "first",
// only at the very start of the input, so not after an added token), and split encodes each ▁-led word on its own.
func TestLoad_metaspacePreTokenizerMatchesHF(t *testing.T) {
	for _, c := range []struct {
		scheme string
		split  bool
		text   string
		want   []int
	}{
		{"first", false, "Hello world", []int{301, 263, 293, 273, 300}},
		{"first", false, "Hello  world", []int{301, 263, 293, 273, 290, 300}},
		{"first", false, "  ", []int{305}},
		{"first", false, "Hi\n world", []int{302, 13, 300}},
		{"first", false, "Héllo wörld", []int{301, 198, 172, 293, 273, 296, 198, 185, 276, 299}},
		{"first", true, "  ", []int{290, 290}},
		{"first", true, "Hi<s>Hello world", []int{302, 1, 285, 263, 293, 273, 300}},
		{"first", true, "<s>Hi", []int{1, 285, 267}},
		{"first", true, "<s> Hello", []int{1, 301, 263, 293, 273}},
		{"always", false, "  ", []int{305}},
		{"always", true, "  ", []int{290, 290}},
		{"always", true, "Hi<s>Hello world", []int{302, 1, 301, 263, 293, 273, 300}},
		{"always", true, "<s>Hi", []int{1, 302}},
		{"never", false, "Hello world", []int{285, 263, 293, 273, 300}},
		{"never", false, " Hello", []int{301, 263, 293, 273}},
		{"never", true, "Hi\n world", []int{285, 267, 13, 300}},
	} {
		tk, err := LoadJSONBytes(metaspaceTokenizerJSON(t, c.scheme, c.split, nil))
		if err != nil {
			t.Fatalf("%s split=%v: %v", c.scheme, c.split, err)
		}
		got, err := tk.Encode(c.text, false)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, c.want) {
			t.Errorf("%s split=%v Encode(%q) = %v, HF gives %v", c.scheme, c.split, c.text, got, c.want)
		}
		// HF's decoder Sequence strips the one leading space the prefix added.
		if dec, _ := tk.Decode(got); !strings.Contains(c.text, "<s>") && dec != c.text && dec != strings.TrimPrefix(c.text, " ") {
			t.Errorf("%s split=%v Decode(Encode(%q)) = %q", c.scheme, c.split, c.text, dec)
		}
	}
}

// TestEncodeSegments_metaspaceFirstPrefixesOnlyTheInputStart: under "first" only the segment that begins the whole
// input takes the ▁ prefix, so a content segment after a special one encodes as the joined string does.
func TestEncodeSegments_metaspaceFirstPrefixesOnlyTheInputStart(t *testing.T) {
	tk, err := LoadJSONBytes(metaspaceTokenizerJSON(t, "first", true, nil))
	if err != nil {
		t.Fatal(err)
	}
	segs := []Segment{{Text: "Hi"}, {Text: "<s>", Special: true}, {Text: "Hello world"}}
	got, err := tk.EncodeSegments(segs, false)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int{302, 1, 285, 263, 293, 273, 300}; !slices.Equal(got, want) {
		t.Errorf("EncodeSegments = %v, want %v (HF's ids for the joined text)", got, want)
	}
}

// TestLoad_metaspaceShapesItCannotReproduceAreRefused: a Metaspace whose decoder is not the Sequence it pairs with,
// or that sits inside a pre-tokenizer Sequence, is a load error rather than a silently different encoding.
func TestLoad_metaspaceShapesItCannotReproduceAreRefused(t *testing.T) {
	raw := metaspaceTokenizerJSON(t, "always", true, map[string]any{"type": "Metaspace", "replacement": spaceMarker, "prepend_scheme": "always"})
	if _, err := LoadJSONBytes(raw); err == nil || !strings.Contains(err.Error(), "Metaspace") {
		t.Errorf("Metaspace decoder: err %v, want a refusal", err)
	}
	var doc map[string]any
	if err := json.Unmarshal(metaspaceTokenizerJSON(t, "always", true, nil), &doc); err != nil {
		t.Fatal(err)
	}
	doc["pre_tokenizer"] = map[string]any{"type": "Sequence", "pretokenizers": []any{doc["pre_tokenizer"]}}
	raw, _ = json.Marshal(doc)
	if _, err := LoadJSONBytes(raw); err == nil || !strings.Contains(err.Error(), "Sequence") {
		t.Errorf("Metaspace in a Sequence: err %v, want a refusal", err)
	}
	doc["pre_tokenizer"] = map[string]any{"type": "Metaspace", "replacement": "_", "prepend_scheme": "always"}
	raw, _ = json.Marshal(doc)
	if _, err := LoadJSONBytes(raw); err == nil {
		t.Error("Metaspace with replacement \"_\": loaded, want a refusal")
	}
}
