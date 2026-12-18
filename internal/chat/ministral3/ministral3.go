package ministral3

import (
	"encoding/json"
	"strings"

	"github.com/townsendmerino/goinfer/internal/chat/chatcore"
)

// Ministral 3 control tokens.
const (
	BOS           = "<s>"
	EOS           = "</s>"
	CallOpen      = "[TOOL_CALLS]"
	ArgsOpen      = "[ARGS]"
	toolsOpen     = "[AVAILABLE_TOOLS]"
	toolsClose    = "[/AVAILABLE_TOOLS]"
	resultOpen    = "[TOOL_RESULTS]"
	resultClose   = "[/TOOL_RESULTS]"
	sysOpen       = "[SYSTEM_PROMPT]"
	sysClose      = "[/SYSTEM_PROMPT]"
	instOpen      = "[INST]"
	instClose     = "[/INST]"
	emptyToolArgs = "{}"
)

// CallWrap is the text around one call's arguments, for name. A call has no closing marker: the next call or the end of
// the turn follows the arguments object.
func CallWrap(name string) (prefix, suffix string) { return CallOpen + name + ArgsOpen, "" }

// Segments renders a conversation as the template does, the tool list before the first user turn. Consecutive user turns,
// and consecutive assistant turns, become one joined with blank lines. The template's default system message, which it
// writes when the conversation has none, names Mistral's own product and is not written. Every marker is one control token
// of the family's vocabulary.
func Segments(system string, turns []chatcore.Turn, tools []chatcore.Tool) []chatcore.Segment {
	b := chatcore.NewToolBuf(nil)
	b.Sp(BOS)
	if system != "" {
		wrap(b, sysOpen, system, sysClose)
	}
	toolsWritten := len(tools) == 0
	for _, m := range merged(turns) {
		switch m.Role {
		case "assistant":
			b.Txt(m.Content)
			for _, c := range m.ToolCalls {
				b.Sp(CallOpen)
				b.Txt(c.Name)
				b.Sp(ArgsOpen)
				b.Txt(argsText(c.Arguments))
			}
			b.Sp(EOS)
		case "tool":
			wrap(b, resultOpen, m.Content, resultClose)
		case "system", "developer":
			wrap(b, sysOpen, m.Content, sysClose)
		default:
			if !toolsWritten {
				wrap(b, toolsOpen, toolsJSON(tools), toolsClose)
				toolsWritten = true
			}
			wrap(b, instOpen, m.Content, instClose)
		}
	}
	return b.Out()
}

func wrap(b *chatcore.ToolBuf, open, text, end string) {
	b.Sp(open)
	b.Txt(text)
	b.Sp(end)
}

// merged joins each run of user turns, and of assistant turns, as the template does: their non-empty texts with blank
// lines between, and their calls in order.
func merged(turns []chatcore.Turn) []chatcore.Turn {
	var out []chatcore.Turn
	for _, m := range turns {
		if n := len(out); n > 0 && out[n-1].Role == m.Role && (m.Role == "user" || m.Role == "assistant") {
			last := &out[n-1]
			if last.Content != "" && m.Content != "" {
				last.Content += "\n\n"
			}
			last.Content += m.Content
			last.ToolCalls = append(last.ToolCalls[:len(last.ToolCalls):len(last.ToolCalls)], m.ToolCalls...)
			continue
		}
		out = append(out, m)
	}
	return out
}

// argsText is a call's arguments as the template's tojson writes them, "{}" for none; text that is not JSON is kept.
func argsText(raw json.RawMessage) string {
	t := strings.TrimSpace(string(raw))
	if t == "" {
		return emptyToolArgs
	}
	v, err := chatcore.ParseJV([]byte(t))
	if err != nil {
		return t
	}
	return chatcore.PyLoadsDumps(v)
}

// toolsJSON is the tool list as the template writes it: each tool reduced to its name, description ("" for none) and
// parameters ({} for none).
func toolsJSON(tools []chatcore.Tool) string {
	parts := make([]string, len(tools))
	for i, t := range tools {
		params := emptyToolArgs
		if v, err := chatcore.ParseJV(t.Parameters); err == nil && v.Kind == chatcore.JObj {
			params = chatcore.PyLoadsDumps(v)
		}
		parts[i] = `{"type": "function", "function": {"name": ` + chatcore.PyQuote(t.Name) + `, "description": ` +
			chatcore.PyQuote(t.Description) + `, "parameters": ` + params + `}}`
	}
	return "[" + strings.Join(parts, ", ") + "]"
}

// ParseTools reads the calls in a reply and the prose before them. A call whose arguments do not begin with a JSON object
// gives none.
func ParseTools(out string) ([]chatcore.ToolCall, string) {
	lead, rest, found := strings.Cut(out, CallOpen)
	if !found {
		return nil, out
	}
	var calls []chatcore.ToolCall
	for found {
		name, after, ok := strings.Cut(rest, ArgsOpen)
		if !ok {
			break
		}
		if skipped := strings.LastIndex(name, CallOpen); skipped >= 0 { // a call without [ARGS] before this one
			name = name[skipped+len(CallOpen):]
		}
		rest = after
		dec := json.NewDecoder(strings.NewReader(after))
		var args json.RawMessage
		if name = strings.TrimSpace(name); name != "" && dec.Decode(&args) == nil && args[0] == '{' {
			calls = append(calls, chatcore.ToolCall{Name: name, Arguments: args})
			rest = after[dec.InputOffset():] // past the arguments, whose strings may hold the marker's text
		}
		_, rest, found = strings.Cut(rest, CallOpen)
	}
	return calls, strings.TrimSpace(lead)
}
