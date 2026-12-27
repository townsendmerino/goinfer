package anthropicapi

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestAnthropicAPI(t *testing.T) {
	req := &Req{
		System: json.RawMessage(`"be concise"`),
		Messages: []Message{
			{Role: "user", Content: json.RawMessage(`"first"`)},
			{Role: "system", Content: json.RawMessage(`"mid-turn note"`)},
			{Role: "assistant", Content: json.RawMessage(`"ok"`)},
		},
	}
	sys, turns, aerr := Turns(req)
	if aerr != nil {
		t.Fatalf("Turns: %v", aerr)
	}
	if sys != "be concise" || len(turns) != 2 || turns[0].Content != "first\nmid-turn note" || turns[1].Content != "ok" {
		t.Fatalf("Turns = (%q, %+v)", sys, turns)
	}

	if reason, seq := StopReason("stop", "END"); reason != "stop_sequence" || seq != "END" {
		t.Fatalf("StopReason = (%q, %v)", reason, seq)
	}
	u := Usage(100, 40, 25)
	if u["input_tokens"] != 60 || u["cache_read_input_tokens"] != 40 || u["output_tokens"] != 25 {
		t.Fatalf("Usage = %+v", u)
	}
}

func TestToolUseBlock_preservesKeyOrder(t *testing.T) {
	req := &Req{
		Messages: []Message{{
			Role:    "assistant",
			Content: json.RawMessage(`[{"type":"tool_use","id":"toolu_1","name":"write","input":{"path":"a.go","content":"package a"}}]`),
		}},
	}
	_, turns, aerr := Turns(req)
	if aerr != nil || len(turns) != 1 || len(turns[0].ToolCalls) != 1 {
		t.Fatalf("Turns: err=%v turns=%+v", aerr, turns)
	}
	blk := ToolUseBlock(turns[0].ToolCalls[0])
	raw, err := json.Marshal(blk)
	if err != nil {
		t.Fatal(err)
	}
	s := string(raw)
	pathIdx := strings.Index(s, `"path"`)
	contentIdx := strings.Index(s, `"content"`)
	if pathIdx < 0 || contentIdx < 0 || pathIdx > contentIdx {
		t.Fatalf("ToolUseBlock reordered argument keys: %s", s)
	}
}
