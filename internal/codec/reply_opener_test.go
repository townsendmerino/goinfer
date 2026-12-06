package codec

import (
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
)

// TestReconcileProse_noCallReplyHoldingTheOpenerStreamsInFull drives each prose-streaming family's real streamer and
// call parser, as the server's tool turn does: a reply that holds the call opener but no call that parses (prose that
// mentions it, a call cut off by max_tokens, one whose body does not parse) streams, with its rest, the whole reply
// the non-streamed message carries, trimmed as every prose stream is.
func TestReconcileProse_noCallReplyHoldingTheOpenerStreamsInFull(t *testing.T) {
	for _, c := range []struct {
		tmpl *chat.Template
		outs []string
	}{
		{chat.ChatML(), []string{
			"Use the <tool_call> tag to call a tool.",
			"Let me check.\n<tool_call>\n{\"name\": \"get_we",
			"Sure.\n<tool_call>\n{not json}\n</tool_call>\nDone.",
		}},
		{chat.Flint(), []string{
			"Use the <tool_call> tag to call a tool.",
			"Let me check.\n<tool_call>\n{\"name\": \"get_we",
		}},
		{chat.Gemma4(), []string{
			"Write <|tool_call> to call a tool.",
			"Let me check.\n<|tool_call>call:get_we",
			"Sure.\n<|tool_call>garbage<tool_call|> Done.",
		}},
	} {
		opener, ok := c.tmpl.ToolCallOpener()
		if !ok {
			t.Fatalf("%s: expected to stream prose", c.tmpl.Name())
		}
		for _, out := range c.outs {
			for _, chunk := range []int{1, 4, 1000} {
				ps := chat.NewProseStreamer(opener)
				if c.tmpl.AcceptsBareToolCall() {
					ps = chat.NewBareAwareProseStreamer(opener)
				}
				var streamed strings.Builder
				for i := 0; i < len(out); i += chunk {
					streamed.WriteString(ps.Push(out[i:min(i+chunk, len(out))]))
				}
				calls, parsed, _ := SettleCalls(c.tmpl, out, nil, nil, "")
				if len(calls) != 0 {
					t.Fatalf("%s %q: parsed %d calls; the case needs none", c.tmpl.Name(), out, len(calls))
				}
				lead, rest, err := ReconcileProse(out, false, parsed, streamed.String())
				if err != nil {
					t.Fatalf("%s %q (chunk %d): %v", c.tmpl.Name(), out, chunk, err)
				}
				if got := streamed.String() + rest; got != strings.TrimSpace(lead) {
					t.Errorf("%s (chunk %d): stream delivers %q, the message is %q", c.tmpl.Name(), chunk, got, lead)
				}
			}
		}
	}
}
