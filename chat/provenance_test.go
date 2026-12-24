package chat

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestLocateTurnSpans_chatMLMultiCallAndHistoryDroppedReasoning(t *testing.T) {
	tm := detectQwenThinkOrFatal(t)
	tools := []Tool{
		{Name: "read", Description: "read file", Parameters: json.RawMessage(`{"type":"object","properties":{"path":{"type":"string"}}}`)},
		{Name: "edit", Description: "edit file", Parameters: json.RawMessage(`{"type":"object","properties":{"path":{"type":"string"}}}`)},
	}
	// Repeat identical text across system, user, and dropped reasoning to verify zero substring confusion.
	dup := "Fix café 😀 in foo.go"
	turns := []Turn{
		{Role: "user", Content: dup},
		{Role: "assistant", Reasoning: dup, Content: "Checking files."},
		{Role: "user", Content: "Now patch both files."},
		{
			Role:      "assistant",
			Reasoning: "Active loop thought.",
			ToolCalls: []ToolCall{
				{ID: "c1", Name: "read", Arguments: json.RawMessage(`{"path":"a.go"}`)},
				{ID: "c2", Name: "read", Arguments: json.RawMessage(`{"path":"b.go"}`)},
			},
		},
		{Role: "tool", ToolName: "read", ToolCallID: "c1", Content: "package a\n"},
		{Role: "tool", ToolName: "read", ToolCallID: "c2", Content: "package b\n"},
	}

	rendered, sysSpan, sysOK, sysVerb, spans := tm.LocateTurnSpans(dup, turns, tools)
	if !sysOK || !sysVerb || rendered[sysSpan[0]:sysSpan[1]] != dup {
		t.Fatalf("system span = %v (ok=%v verb=%v), got %q", sysSpan, sysOK, sysVerb, rendered[sysSpan[0]:sysSpan[1]])
	}
	if !spans[0].ContentPresent || !spans[0].ContentVerbatim || rendered[spans[0].Content[0]:spans[0].Content[1]] != dup {
		t.Fatalf("turn 0 content span mismatch: %+v", spans[0])
	}
	if spans[0].Content == sysSpan {
		t.Fatalf("turn 0 content span %v collided with system span %v", spans[0].Content, sysSpan)
	}
	// Qwen3/3.5 keeps turn 1's reasoning across user turns (G10 prefix reuse), so all three identical
	// copies of dup (system, turn 0 content, turn 1 reasoning) must resolve to distinct spans.
	if !spans[1].ReasonPresent || rendered[spans[1].Reasoning[0]:spans[1].Reasoning[1]] != dup {
		t.Fatalf("turn 1 reasoning span mismatch: %+v", spans[1])
	}
	if spans[1].Reasoning == sysSpan || spans[1].Reasoning == spans[0].Content {
		t.Fatalf("turn 1 reasoning span %v collided with system %v or turn 0 %v", spans[1].Reasoning, sysSpan, spans[0].Content)
	}
	if !spans[3].ReasonPresent || rendered[spans[3].Reasoning[0]:spans[3].Reasoning[1]] != "Active loop thought." {
		t.Fatalf("expected active loop reasoning on turn 3, got %+v", spans[3])
	}
	if len(spans[3].ToolCalls) != 2 {
		t.Fatalf("expected 2 tool-call spans on turn 3, got %d", len(spans[3].ToolCalls))
	}
	c0 := rendered[spans[3].ToolCalls[0][0]:spans[3].ToolCalls[0][1]]
	c1 := rendered[spans[3].ToolCalls[1][0]:spans[3].ToolCalls[1][1]]
	if !strings.Contains(c0, `"a.go"`) || strings.Contains(c0, `"b.go"`) {
		t.Fatalf("call 0 span = %q, want only a.go", c0)
	}
	if !strings.Contains(c1, `"b.go"`) || strings.Contains(c1, `"a.go"`) {
		t.Fatalf("call 1 span = %q, want only b.go", c1)
	}
	if spans[3].ToolCalls[0][1] > spans[3].ToolCalls[1][0] {
		t.Fatalf("overlapping tool-call spans: %v vs %v", spans[3].ToolCalls[0], spans[3].ToolCalls[1])
	}

	// Mellum 2.1 drops assistant reasoning before the last user query: verify ReasonPresent is false on turn 1.
	mellumTmpl := "normalize_content <|im_start|> loop.index0 > ns.last_query_index {%- if reasoning_content %} '\\n<think>\\n' + reasoning_content.strip('\\n') + '\\n</think>\\n\\n' + content.lstrip('\\n') add_generation_prompt enable_thinking is defined and enable_thinking is false '<think>\\n\\n</think>\\n\\n'"
	mellum, err := Detect(Meta{ChatTemplate: mellumTmpl})
	if err != nil {
		t.Fatalf("Detect mellum2.1: %v", err)
	}
	mellum = mellum.WithThinking(ThinkOn)
	_, _, _, _, mSpans := mellum.LocateTurnSpans(dup, turns, tools)
	if mSpans[1].ReasonPresent {
		t.Fatalf("expected Mellum 2.1 dropped history reasoning on turn 1 to have ReasonPresent=false, got %+v", mSpans[1])
	}
	if !mSpans[3].ReasonPresent {
		t.Fatalf("expected Mellum 2.1 active loop reasoning on turn 3 to be present")
	}
}

func detectQwenThinkOrFatal(t *testing.T) *Template {
	t.Helper()
	var tmpl string
	for _, g := range loadThinkGoldens(t) {
		if strings.Contains(g.ChatTemplate, "ns.last_query_index") {
			tmpl = g.ChatTemplate
			break
		}
	}
	if tmpl == "" {
		t.Fatal("missing Qwen3 entry in think_modes.json")
	}
	tm, err := Detect(Meta{ChatTemplate: tmpl})
	if err != nil {
		t.Fatalf("Detect: %v", err)
	}
	return tm.WithThinking(ThinkOn)
}
