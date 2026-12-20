package codec

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
)

// TestSettleCalls_museGlimmerTypesRoutedCalls: a call the reply splitter routed out of the answer comes back typed by
// its tool's schema, through the step the routes call.
func TestSettleCalls_museGlimmerTypesRoutedCalls(t *testing.T) {
	src, err := os.ReadFile("../chat/jinja/testdata/upstream/muse_glimmer_1_5.jinja")
	if err != nil {
		t.Fatal(err)
	}
	tm, err := chat.Detect(chat.Meta{ChatTemplate: string(src)})
	if err != nil {
		t.Fatal(err)
	}
	tools := []chat.Tool{{Name: "f", Parameters: json.RawMessage(`{"type":"object","properties":{"zip":{"type":"string"},"n":{"type":"integer"}}}`)}}
	sp := NewReplySplitter(tm, nil)
	_, answer := sp.Push(" to=commentary<|message|>On it.<|eom|><|start|>assistant to=f<|message|><atem:function_calls>\n" +
		"<atem:invoke name=\"f\">\n<atem:parameter name=\"zip\">75001</atem:parameter>\n<atem:parameter name=\"n\">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>")
	_, rest, _ := sp.Finish()
	calls, lead, fromReasoning := SettleCalls(tm, answer+rest, tools, sp.ToolCalls(), "")
	if len(calls) != 1 || calls[0].Name != "f" || string(calls[0].Arguments) != `{"zip":"75001","n":2}` || lead != "On it." || fromReasoning {
		t.Errorf("calls %+v, lead %q, from reasoning %v", calls, lead, fromReasoning)
	}
}
