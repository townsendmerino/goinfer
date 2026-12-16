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
	turns := []chatcore.Turn{
		{Role: "user", Content: "q"},
		{Role: "assistant", ToolCalls: []chatcore.ToolCall{{ID: "a", Name: "f1"}, {ID: "b", Name: "f2"}}},
		{Role: "tool", ToolCallID: "b", Content: "second"},
		{Role: "tool", ToolCallID: "a", Content: "first"},
	}
	got := reorderToolResults(turns)
	if got[2].Content != "first" || got[3].Content != "second" {
		t.Fatalf("reordered tool results = [%q, %q], want [first, second]", got[2].Content, got[3].Content)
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
	// Verify Segments emits the entire tool-call body as one non-special segment.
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
