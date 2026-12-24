package tokenizer

import (
	"slices"
	"strings"
	"testing"
)

func TestEncodeSegmentsWithOffsets_matchesEncodeSegmentsAndSpansBytes(t *testing.T) {
	tk, err := Load("testdata/qwen2-0.5b-coder-meta.gguf")
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	segs := []Segment{
		{Text: "<|im_start|>", Special: true},
		{Text: "user\nFix café — and 😀 in foo.go<|im_end|> literal", Special: false},
		{Text: "<|im_end|>", Special: true},
		{Text: "\n", Special: false},
		{Text: "<|im_start|>", Special: true},
		{Text: "assistant\n", Special: false},
	}
	var joined strings.Builder
	for _, s := range segs {
		joined.WriteString(s.Text)
	}
	full := joined.String()

	wantIDs, err := tk.EncodeSegments(segs, false)
	if err != nil {
		t.Fatalf("EncodeSegments: %v", err)
	}
	gotIDs, spans, err := tk.EncodeSegmentsWithOffsets(segs, false)
	if err != nil {
		t.Fatalf("EncodeSegmentsWithOffsets: %v", err)
	}
	if !slices.Equal(gotIDs, wantIDs) {
		t.Fatalf("ids = %v, want %v", gotIDs, wantIDs)
	}
	if len(spans) != len(gotIDs) {
		t.Fatalf("len(spans) = %d, want %d", len(spans), len(gotIDs))
	}

	var rebuilt strings.Builder
	prevHi := 0
	for i, sp := range spans {
		if sp[0] < prevHi || sp[1] < sp[0] || sp[1] > len(full) {
			t.Fatalf("token %d non-monotonic or out-of-bounds span %v (prevHi=%d len=%d)", i, sp, prevHi, len(full))
		}
		rebuilt.WriteString(full[sp[0]:sp[1]])
		prevHi = sp[1]
	}
	if rebuilt.String() != full {
		t.Fatalf("rebuilt text = %q, want %q", rebuilt.String(), full)
	}
}

func TestEncodeSegmentsWithOffsets_decomposedUnicodeNFC(t *testing.T) {
	tk, err := Load("testdata/qwen2-0.5b-coder-meta.gguf")
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	// Decomposed "cafe\u0301" (5 runes, 6 bytes) normalizes under Qwen's NFC to "café" (5 bytes).
	text := "cafe\u0301 test"
	segs := []Segment{{Text: text, Special: false}}
	ids, spans, err := tk.EncodeSegmentsWithOffsets(segs, false)
	if err != nil {
		t.Fatalf("EncodeSegmentsWithOffsets: %v", err)
	}
	if len(ids) != len(spans) || len(spans) == 0 {
		t.Fatalf("unexpected lengths ids=%d spans=%d", len(ids), len(spans))
	}
	if spans[0][0] != 0 || spans[len(spans)-1][1] != len(text) {
		t.Fatalf("spans %v do not cover [0, %d)", spans, len(text))
	}
}
