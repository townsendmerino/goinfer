package wirecore

import (
	"encoding/json"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
)

// TestBuildToolMasker_ownMarkupFamilies: on Gemma 4 and gpt-oss a named tool and a must-call choice are held from the first
// token, and "auto" only from the call's opener, a lone tool included. A tool list that does not compile refuses a named
// choice, post-checks a must-call one and leaves auto free.
func TestBuildToolMasker_ownMarkupFamilies(t *testing.T) {
	good := []chat.Tool{{Name: "f", Parameters: json.RawMessage(`{"type":"object","properties":{"s":{"type":"string"}}}`)}, {Name: "g"}}
	bad := []chat.Tool{{Name: "f", Parameters: json.RawMessage(`{"type":"object","properties":{"a:b":{"type":"string"}}}`)}}
	tokens := func() [][]byte { return [][]byte{[]byte("<stop>"), []byte("x")} }
	for _, c := range []struct {
		name                     string
		tmpl                     *chat.Template
		choice                   string // OpenAI tool_choice
		tools                    []chat.Tool
		masked, lazy, post, fail bool
	}{
		{"gemma4 named", chat.Gemma4(), `{"type":"function","function":{"name":"g"}}`, good, true, false, false, false},
		{"gemma4 required", chat.Gemma4(), `"required"`, good, true, false, false, false},
		{"gemma4 required, one tool", chat.Gemma4(), `"required"`, good[:1], true, false, false, false},
		{"gemma4 auto", chat.Gemma4(), `"auto"`, good, false, true, false, false},
		{"gemma4 auto, one tool", chat.Gemma4(), `"auto"`, good[:1], false, true, false, false},
		{"gemma4 none", chat.Gemma4(), `"none"`, good, false, false, false, false},
		{"harmony named", chat.Harmony(), `{"type":"function","function":{"name":"g"}}`, good, true, false, false, false},
		{"harmony required", chat.Harmony(), `"required"`, good, true, false, false, false},
		{"harmony auto, one tool", chat.Harmony(), `"auto"`, good[:1], false, true, false, false},
		{"llama4 named", chat.Llama4(), `{"type":"function","function":{"name":"g"}}`, good, true, false, false, false},
		{"llama4 auto", chat.Llama4(), `"auto"`, good, false, true, false, false},
		{"gemma4 named, unwritable key", chat.Gemma4(), `{"type":"function","function":{"name":"f"}}`, bad, false, false, false, true},
		{"gemma4 required, unwritable key", chat.Gemma4(), `"required"`, bad, false, false, true, false},
		{"gemma4 required, unwritable key among two", chat.Gemma4(), `"required"`, append(bad, good[1]), false, false, true, false},
		{"gemma4 auto, unwritable key", chat.Gemma4(), `"auto"`, bad, false, false, false, false},
	} {
		raw := json.RawMessage(c.choice)
		m, lazy, post, err := BuildToolMasker(c.tmpl, ForcedTool(raw, c.tools, false), ToolChoiceMode(raw) == "function",
			OpenAIUnionMode(raw), c.tools, true, true, tokens, []int{0})
		if (m != nil) != c.masked || (lazy != nil) != c.lazy || post != c.post || (err != nil) != c.fail {
			t.Errorf("%s: masker %v lazy %v post-check %v err %v", c.name, m != nil, lazy != nil, post, err)
		}
	}
}
