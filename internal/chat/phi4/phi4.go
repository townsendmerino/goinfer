package phi4

import (
	"strings"

	"github.com/townsendmerino/goinfer/internal/chat/chatcore"
)

// Control tokens of the two vocabularies.
const (
	ImStart   = "<|im_start|>"
	ImSep     = "<|im_sep|>"
	ImEnd     = "<|im_end|>"
	End       = "<|end|>"
	EndOfText = "<|endoftext|>"
	Tool      = "<|tool|>"
	ToolClose = "<|/tool|>"
	CallOpen  = "<|tool_call|>"
	CallClose = "<|/tool_call|>"

	miniSystem    = "<|system|>"
	miniUser      = "<|user|>"
	miniAssistant = "<|assistant|>"
)

// Segments renders a conversation as phi-4's template does. The template writes system, user and assistant messages only;
// a turn of any other role is left out, as it leaves it out.
func Segments(system string, turns []chatcore.Turn) []chatcore.Segment {
	b := chatcore.NewToolBuf(nil)
	header := func(role string) {
		b.Sp(ImStart)
		b.Txt(role)
		b.Sp(ImSep)
	}
	turn := func(role, content string) {
		header(role)
		b.Txt(content)
		b.Sp(ImEnd)
	}
	if system != "" {
		turn("system", system)
	}
	for _, m := range turns {
		switch m.Role {
		case "system", "user", "assistant":
			turn(m.Role, m.Content)
		}
	}
	header("assistant")
	return b.Out()
}

// MiniSegments renders a conversation as Phi-4-mini's template does, the tools in the leading system turn (one is written
// for them when the conversation has none). The template has no field for an assistant turn's calls: they follow its
// content in the form the model replies with. hasToken reports a marker the vocabulary holds as a token (nil: all).
func MiniSegments(hasToken func(string) bool, system string, turns []chatcore.Turn, tools []chatcore.Tool) []chatcore.Segment {
	b := chatcore.NewToolBuf(hasToken)
	if system == "" && len(turns) > 0 && turns[0].Role == "system" {
		system, turns = turns[0].Content, turns[1:]
	}
	if system != "" || len(tools) > 0 {
		b.Mark(miniSystem)
		b.Txt(system)
		if len(tools) > 0 {
			b.Mark(Tool)
			b.Txt(toolsJSON(tools))
			b.Mark(ToolClose)
		}
		b.Mark(End)
	}
	for _, m := range turns {
		switch m.Role {
		case "system", "developer":
			b.Mark(miniSystem)
		case "assistant":
			b.Mark(miniAssistant)
		case "tool":
			b.Mark(Tool)
		default:
			b.Mark(miniUser)
		}
		b.Txt(m.Content)
		if len(m.ToolCalls) > 0 {
			b.Mark(CallOpen)
			b.Txt(callsJSON(m.ToolCalls))
			b.Mark(CallClose)
		}
		b.Mark(End)
	}
	b.Mark(miniAssistant)
	return b.Out()
}

// toolsJSON is the tool list as the model card writes it: a JSON list of name, description and parameters, without the
// OpenAI wrapper. Parameters are the tool's JSON Schema.
func toolsJSON(tools []chatcore.Tool) string {
	parts := make([]string, len(tools))
	for i, t := range tools {
		s := `{"name": ` + chatcore.PyQuote(t.Name)
		if t.Description != "" {
			s += `, "description": ` + chatcore.PyQuote(t.Description)
		}
		parts[i] = s + `, "parameters": ` + objectText(t.Parameters) + `}`
	}
	return "[" + strings.Join(parts, ", ") + "]"
}

func callsJSON(calls []chatcore.ToolCall) string {
	parts := make([]string, len(calls))
	for i, c := range calls {
		parts[i] = `{"name": ` + chatcore.PyQuote(c.Name) + `, "arguments": ` + objectText(c.Arguments) + `}`
	}
	return "[" + strings.Join(parts, ", ") + "]"
}

// objectText is raw as Python's json.dumps writes it, "{}" when raw is not a JSON object.
func objectText(raw []byte) string {
	if v, err := chatcore.ParseJV(raw); err == nil && v.Kind == chatcore.JObj {
		return chatcore.PyLoadsDumps(v)
	}
	return "{}"
}

// ParseTools reads Phi-4-mini's calls, the JSON list after `<|tool_call|>`, and the prose before them.
func ParseTools(out string) ([]chatcore.ToolCall, string) {
	lead, rest, found := strings.Cut(out, CallOpen)
	if !found {
		return nil, out
	}
	return chatcore.CallsFromArray(rest, "arguments"), strings.TrimSpace(lead)
}
