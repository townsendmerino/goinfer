package qwen4

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/chat/chatcore"
)

func TestNormalizeEffort(t *testing.T) {
	for _, tc := range []struct {
		in   string
		want string
		ok   bool
	}{
		{"xhigh", "xhigh", true},
		{"HIGH", "high", true},
		{" low ", "low", true},
		{"off", "off", true},
		{"none", "off", true},
		{"medium", "", false},
		{"", "", false},
	} {
		got, ok := NormalizeEffort(tc.in)
		if got != tc.want || ok != tc.ok {
			t.Errorf("NormalizeEffort(%q) = (%q, %v), want (%q, %v)", tc.in, got, ok, tc.want, tc.ok)
		}
	}
}

func TestReorderToolResults(t *testing.T) {
	t.Run("reorders_matched_run", func(t *testing.T) {
		turns := []chatcore.Turn{
			{Role: "user", Content: "q"},
			{Role: "assistant", ToolCalls: []chatcore.ToolCall{{ID: "a", Name: "f1"}, {ID: "b", Name: "f2"}}},
			{Role: "tool", ToolCallID: "b", Content: "second"},
			{Role: "tool", ToolCallID: "a", Content: "first"},
		}
		got := reorderToolResults(turns)
		if got[2].Content != "first" || got[3].Content != "second" {
			t.Fatalf("reordered = [%q, %q], want [first, second]", got[2].Content, got[3].Content)
		}
	})

	t.Run("unresolved_leaves_run_untouched", func(t *testing.T) {
		turns := []chatcore.Turn{
			{Role: "assistant", ToolCalls: []chatcore.ToolCall{{ID: "a", Name: "f1"}, {ID: "b", Name: "f2"}}},
			{Role: "tool", ToolCallID: "unknown", Content: "u"},
			{Role: "tool", ToolCallID: "a", Content: "first"},
		}
		got := reorderToolResults(turns)
		if got[1].Content != "u" || got[2].Content != "first" {
			t.Fatalf("unresolved run mutated: [%q, %q]", got[1].Content, got[2].Content)
		}
	})

	t.Run("duplicate_ids_and_stable_ties_and_idless_calls", func(t *testing.T) {
		turns := []chatcore.Turn{
			{Role: "assistant", ToolCalls: []chatcore.ToolCall{
				{ID: "", Name: "idless"},
				{ID: "a", Name: "f1"},
				{ID: "b", Name: "f2"},
				{ID: "a", Name: "f1_dup"},
			}},
			{Role: "tool", ToolCallID: "b", Content: "b1"},
			{Role: "tool", ToolCallID: "a", Content: "a1"},
			{Role: "tool", ToolCallID: "a", Content: "a2"},
		}
		got := reorderToolResults(turns)
		if got[1].Content != "a1" || got[2].Content != "a2" || got[3].Content != "b1" {
			t.Fatalf("got [%q, %q, %q], want [a1, a2, b1]", got[1].Content, got[2].Content, got[3].Content)
		}
	})

	t.Run("tool_run_after_user_turn_without_assistant", func(t *testing.T) {
		turns := []chatcore.Turn{
			{Role: "user", Content: "hi"},
			{Role: "tool", ToolCallID: "a", Content: "t1"},
			{Role: "tool", ToolCallID: "b", Content: "t2"},
		}
		got := reorderToolResults(turns)
		if got[1].Content != "t1" || got[2].Content != "t2" {
			t.Fatalf("got [%q, %q], want [t1, t2]", got[1].Content, got[2].Content)
		}
	})
}

func TestSegments_systemAndDeveloperRolesAndPyStrip(t *testing.T) {
	turns := []chatcore.Turn{
		{Role: "developer", Content: "dev rule"},
		{Role: "system", Content: "sys rule"},
		{Role: "user", Content: "u"},
		{Role: "assistant", Reasoning: "\x1cplan\x1f", Content: "\x1dans\x1e"},
	}
	segs := Segments("high", "", turns, nil)
	var sb strings.Builder
	for _, s := range segs {
		sb.WriteString(s.Text)
	}
	got := sb.String()
	for _, want := range []string{
		"<|im_start|>system\ndev rule<|im_end|>\n",
		"<|im_start|>system\nsys rule<|im_end|>\n",
		"<|im_start|>assistant\n<think>plan</think>ans<|im_end|>\n",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("Segments output missing %q in:\n%q", want, got)
		}
	}
}

func TestToolCallBody_singleDataSegmentAndJSONTypes(t *testing.T) {
	tc := chatcore.ToolCall{
		Name:      "search",
		Arguments: json.RawMessage(`{"q":"hello","limit":5,"strict":true}`),
	}
	body := toolCallBody(tc)
	want := "<function=search>\n<parameter=q>\nhello\n</parameter>\n<parameter=limit>\n5\n</parameter>\n<parameter=strict>\ntrue\n</parameter>\n</function>\n"
	if body != want {
		t.Errorf("toolCallBody = %q, want %q", body, want)
	}
	segs := Segments("high", "", []chatcore.Turn{{Role: "assistant", ToolCalls: []chatcore.ToolCall{tc}}}, nil)
	found := false
	for _, s := range segs {
		if !s.Special && strings.Contains(s.Text, "<function=search>") && strings.Contains(s.Text, "</function>\n") {
			found = true
		}
	}
	if !found {
		t.Errorf("expected tool call body in a single non-special segment: %+v", segs)
	}
}

func TestParseTools_truncatedAndNilSchema(t *testing.T) {
	// Truncated block missing </tool_call> is ignored.
	trunc := "prose\n<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n"
	if calls, lead := ParseTools(trunc, nil); len(calls) != 0 || lead != "prose" {
		t.Errorf("truncated: calls=%+v lead=%q, want 0 calls and lead=prose", calls, lead)
	}

	// Nil schema parses JSON primitives and falls back to raw strings.
	full := "<tool_call>\n<function=f>\n<parameter=b>\ntrue\n</parameter>\n<parameter=n>\nnull\n</parameter>\n<parameter=e>\n1e5\n</parameter>\n<parameter=s>\nplain text\n</parameter>\n</function>\n</tool_call>"
	calls, lead := ParseTools(full, nil)
	if lead != "" || len(calls) != 1 || calls[0].Name != "f" {
		t.Fatalf("ParseTools(nil): calls=%+v lead=%q", calls, lead)
	}
	wantArgs := `{"b":true,"n":null,"e":1e5,"s":"plain text"}`
	if got := string(calls[0].Arguments); got != wantArgs {
		t.Errorf("Arguments = %s, want %s", got, wantArgs)
	}
}
