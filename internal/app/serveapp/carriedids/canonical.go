package carriedids

import (
	"slices"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// Canonical reports whether ids are, run by run between added tokens, the tokenizer's own encoding of their text
// with special tokens recognized (so both non-canonical BPE splits and special tokens spelled out as plain text
// report false).
func Canonical(tk *tokenizer.Tokenizer, ids []int) bool {
	if tk == nil {
		return true
	}
	for i := 0; i < len(ids); {
		if tk.IsAdded(ids[i]) {
			i++
			continue
		}
		j := i
		for j < len(ids) && !tk.IsAdded(ids[j]) {
			j++
		}
		text, err := tk.DecodeContinuation(ids[i:j])
		if err != nil {
			return false
		}
		enc, err := tk.EncodeSegments([]chat.Segment{{Text: text, Special: true}}, false)
		if err != nil || !slices.Equal(enc, ids[i:j]) {
			return false
		}
		i = j
	}
	return true
}

// HasSpelledMarker reports whether ids contain a run of non-added tokens whose decoded text re-encodes with special
// tokens recognized to include at least one added token (for example, a model spelling "<tool_call>" out as plain text).
func HasSpelledMarker(tk *tokenizer.Tokenizer, ids []int) bool {
	if tk == nil {
		return false
	}
	for i := 0; i < len(ids); {
		if tk.IsAdded(ids[i]) {
			i++
			continue
		}
		j := i
		for j < len(ids) && !tk.IsAdded(ids[j]) {
			j++
		}
		text, err := tk.DecodeContinuation(ids[i:j])
		if err != nil {
			return false
		}
		enc, err := tk.EncodeSegments([]chat.Segment{{Text: text, Special: true}}, false)
		if err == nil && slices.ContainsFunc(enc, tk.IsAdded) {
			return true
		}
		i = j
	}
	return false
}
