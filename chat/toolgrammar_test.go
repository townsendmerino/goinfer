package chat

import (
	"encoding/json"
	"testing"
)

// TestTemplate_ToolGrammar: the auto-mode tool masker leaves prose alone and arms once the template's call opener is written
// (ChatML), arms on a call object's name key for a family with no opener (Llama 3), and is refused for a template with no
// call form to hold a reply to (GLM-4.5, whose string arguments are bare text).
func TestTemplate_ToolGrammar(t *testing.T) {
	tokens := [][]byte{[]byte("Sure"), []byte(","), []byte(" here"), []byte("<tool_call>"), []byte("\n"), []byte(`{"name": "`), []byte("x")}
	tools := []Tool{{Name: "lookup", Parameters: json.RawMessage(`{"type":"object","properties":{"q":{"type":"string"}}}`)}}

	lazy, err := ChatML().ToolGrammar(tools, tokens, nil)
	if err != nil {
		t.Fatalf("ChatML: %v", err)
	}
	if lazy.Gate([]int{0, 1, 2}) {
		t.Error("ChatML: armed on prose")
	}
	if !lazy.Gate([]int{0, 1, 2, 3}) {
		t.Error("ChatML: not armed after <tool_call>")
	}

	lazy, err = Llama3().ToolGrammar(tools, tokens, nil)
	if err != nil {
		t.Fatalf("Llama 3: %v", err)
	}
	if lazy.Gate([]int{6}) {
		t.Error("Llama 3: armed on an output that does not begin as a call")
	}
	if lazy, err = Llama3().ToolGrammar(tools, tokens, nil); err != nil || !lazy.Gate([]int{5}) {
		t.Errorf("Llama 3: not armed on an output that begins with a call's name key (err %v)", err)
	}

	if _, err := Glm45().ToolGrammar(tools, tokens, nil); err == nil {
		t.Error("GLM-4.5's calls cannot be constrained; ToolGrammar should refuse it")
	}
}
