package anthropicapi

import (
	"encoding/json"
	"testing"
)

func TestByteSpanToUTF16_andAggregateBlockSalience(t *testing.T) {
	// "Hello 😀 " has 6 ASCII bytes + 4-byte astral emoji (2 UTF-16 code units) + 1 space = 11 bytes, 9 UTF-16 units.
	text := "Hello 😀 "
	lo, hi := ByteSpanToUTF16(text, 6, 10)
	if lo != 6 || hi != 8 {
		t.Fatalf("ByteSpanToUTF16 emoji = [%d,%d), want [6,8)", lo, hi)
	}
	loAll, hiAll := ByteSpanToUTF16(text, 0, len(text))
	if loAll != 0 || hiAll != 9 {
		t.Fatalf("ByteSpanToUTF16 full = [%d,%d), want [0,9)", loAll, hiAll)
	}

	blocks := []BlockOrigin{
		{
			MsgIndex:     0,
			BlockIndex:   0,
			Type:         "text",
			Text:         text,
			Verbatim:     true,
			UTF16Len:     9,
			PromptByteLo: 10,
			PromptByteHi: 10 + len(text),
		},
		{
			MsgIndex:     2,
			BlockIndex:   0,
			Type:         "tool_result",
			ToolUseID:    "toolu_1",
			Text:         "alpha\nbeta\n",
			Verbatim:     true,
			UTF16Len:     11,
			PromptByteLo: 40,
			PromptByteHi: 51,
		},
	}
	tokOffsets := [][2]int{
		{0, 10},
		{10, 16},
		{16, 20}, // emoji inside block 0
		{40, 46}, // "alpha\n" inside toolu_1
		{46, 51}, // "beta\n" inside toolu_1
	}
	sal := []float32{0.05, 0.05, 0.10, 0.45, 0.35}
	agg, top := AggregateBlockSalience(blocks, tokOffsets, sal, 2)
	if len(agg) != 2 {
		t.Fatalf("len(agg) = %d, want 2: %+v", len(agg), agg)
	}
	if agg[1].ToolUseID != "toolu_1" || agg[1].TokenCount != 2 {
		t.Fatalf("agg[1] = %+v, want toolu_1 with 2 tokens", agg[1])
	}
	if len(top) == 0 || top[0].MsgIndex != 2 || top[0].BlockIndex != 0 || top[0].UTF16Lo != 0 || top[0].UTF16Hi != 11 {
		t.Fatalf("top = %+v, want msg 2 block 0 [0,11)", top)
	}

	var bad InterpReq
	bad.TopSpans = 65
	if bad.Validate() == nil {
		t.Fatal("expected Validate error on TopSpans=65")
	}
	bad = InterpReq{ExcludeToolCalls: []ExcludedCallIn{{Name: "read", Input: json.RawMessage(`[1,2]`)}}}
	if bad.Validate() == nil {
		t.Fatal("expected Validate error on non-object exclude_tool_calls.input")
	}
}
