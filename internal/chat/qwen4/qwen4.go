package qwen4

import (
	"bytes"
	"fmt"
	"slices"
	"strings"
	"unicode"

	"github.com/townsendmerino/goinfer/internal/chat/chatcore"
	"github.com/townsendmerino/goinfer/internal/chat/toolwire"
)

// Qwen 4 protocol control tokens.
const (
	ImStart       = "<|im_start|>"
	ImEnd         = "<|im_end|>"
	ToolCallOpen  = "<tool_call>"
	ToolCallClose = "</tool_call>"
	ThinkOpen     = "<think>"
	ThinkClose    = "</think>"
)

// NormalizeEffort maps a caller's reasoning-effort string to Qwen 4's canonical spelling
// ("xhigh", "high", "low", "off"). "none" aliases "off".
func NormalizeEffort(s string) (string, bool) {
	switch e := strings.ToLower(strings.TrimSpace(s)); e {
	case "xhigh", "high", "low", "off":
		return e, true
	case "none":
		return "off", true
	}
	return "", false
}

// Segments renders a Qwen 4 conversation into tagged special/data segments matching
// encoding_qwen4.py's Qwen4ChatEncoder.encode(add_generation_prompt=True).
//
// effort must be one of "xhigh", "high", "low", "off" (empty defaults to "high").
func Segments(effort, system string, turns []chatcore.Turn, tools []chatcore.Tool) []chatcore.Segment {
	if effort == "" {
		effort = "high"
	}
	var b chatcore.SegBuf

	// Leading system turn: reasoning effort instruction, plus tools block when tools are provided.
	b.Sp(ImStart + "system\n")
	b.Ct("Reasoning effort is set to " + effort + ".")
	if len(tools) > 0 {
		b.Sp("\n\n")
		renderToolsBlock(&b, tools)
	}
	b.Sp(ImEnd + "\n")

	// Caller's system prompt, when present, follows as its own system turn (encoding_qwen4.py
	// prepends the effort system message at index 0 and attaches tools to index 0).
	if system != "" {
		b.Sp(ImStart + "system\n")
		b.Ct(system)
		b.Sp(ImEnd + "\n")
	}

	reordered := reorderToolResults(turns)
	for _, m := range reordered {
		switch m.Role {
		case "system", "developer":
			b.Sp(ImStart + "system\n")
			b.Ct(m.Content)
			b.Sp(ImEnd + "\n")
		case "assistant":
			renderAssistant(&b, m)
		case "tool":
			b.Sp(ImStart + "tool\n")
			b.Ct(m.Content)
			b.Sp("\n" + ImEnd + "\n")
		default:
			b.Sp(ImStart + "user\n")
			b.Ct(m.Content)
			b.Sp(ImEnd + "\n")
		}
	}

	// Generation prompt: open <think> (adaptive mode) or prefill empty <think></think> when off.
	b.Sp(ImStart + "assistant\n")
	b.Sp(ThinkOpen)
	if effort == "off" {
		b.Sp(ThinkClose)
	}
	return b.Segs
}

func renderAssistant(b *chatcore.SegBuf, m chatcore.Turn) {
	b.Sp(ImStart + "assistant\n")
	b.Sp(ThinkOpen)
	if r := pyStrip(m.Reasoning); r != "" {
		b.Ct(r)
	}
	b.Sp(ThinkClose)
	if c := pyStrip(m.Content); c != "" {
		b.Ct(c)
	}
	for _, tc := range m.ToolCalls {
		b.Sp(ToolCallOpen + "\n")
		b.Ct(toolCallBody(tc))
		b.Sp(ToolCallClose)
	}
	b.Sp(ImEnd)
	b.Sp("\n")
}

// pyStrip matches Python's str.strip(), which trims Unicode whitespace plus the ASCII file/group/
// record/unit separators U+001C..U+001F that unicode.IsSpace leaves alone.
func pyStrip(s string) string {
	return strings.TrimFunc(s, func(r rune) bool {
		return unicode.IsSpace(r) || (r >= 0x1c && r <= 0x1f)
	})
}

// toolCallBody builds the single contiguous data segment between <tool_call>\n and </tool_call>.
// Keeping the inner XML in one segment prevents artificial BPE boundaries across <function=name>.
// Arguments CheckTurns refuses render no parameters.
func toolCallBody(tc chatcore.ToolCall) string {
	var sb strings.Builder
	sb.WriteString("<function=")
	sb.WriteString(tc.Name)
	sb.WriteString(">\n")
	pairs, _ := normalizeArguments(tc.Arguments)
	for _, p := range pairs {
		sb.WriteString("<parameter=")
		sb.WriteString(p.key)
		sb.WriteString(">\n")
		sb.WriteString(asText(p.val))
		sb.WriteString("\n</parameter>\n")
	}
	sb.WriteString("</function>\n")
	return sb.String()
}

type argPair struct {
	key string
	val chatcore.JV
}

// normalizeArguments mirrors encoding_qwen4.py's _normalize_arguments with strict_arguments on:
// empty arguments have no parameters, an object gives its keys in order, and a list of objects gives
// every object's keys in order (repeats kept). Anything else is an error, as the reference raises.
func normalizeArguments(raw []byte) ([]argPair, error) {
	s := pyStrip(string(raw))
	if s == "" {
		return nil, nil
	}
	v, err := chatcore.ParseJV([]byte(s))
	if err != nil {
		return nil, fmt.Errorf("tool arguments are not valid JSON: %q", string(raw))
	}
	var pairs []argPair
	addObj := func(o chatcore.JV) {
		for _, k := range o.Keys {
			pairs = append(pairs, argPair{k, o.Vals[k]})
		}
	}
	switch v.Kind {
	case chatcore.JObj:
		addObj(v)
	case chatcore.JArr:
		for _, el := range v.Arr {
			if el.Kind != chatcore.JObj {
				return nil, fmt.Errorf("tool arguments list element must be an object, got %s", chatcore.PyLoadsDumps(el))
			}
			addObj(el)
		}
	default:
		return nil, fmt.Errorf("tool arguments must be a JSON object or a list of objects, got %s", chatcore.PyLoadsDumps(v))
	}
	return pairs, nil
}

// CheckTurns reports the first assistant tool call whose arguments encoding_qwen4.py refuses to
// render; Segments renders such a call without parameters, so callers check first.
func CheckTurns(turns []chatcore.Turn) error {
	for i, m := range turns {
		if m.Role != "assistant" {
			continue
		}
		for j, tc := range m.ToolCalls {
			if _, err := normalizeArguments(tc.Arguments); err != nil {
				return fmt.Errorf("turn %d, tool call %d (%s): %w", i, j, tc.Name, err)
			}
		}
	}
	return nil
}

// asText mirrors encoding_qwen4.py's _as_text: strings verbatim, other JSON values via Python's
// json.dumps(..., ensure_ascii=False) of the json.loads value.
func asText(v chatcore.JV) string {
	if v.Kind == chatcore.JStr {
		return v.S
	}
	return chatcore.PyLoadsDumps(v)
}

func renderToolsBlock(b *chatcore.SegBuf, tools []chatcore.Tool) {
	b.Sp("# Tools\n\n" +
		"You may call one or more functions to assist with the user query.\n\n" +
		"You are provided with function signatures within <tools></tools> XML tags:\n" +
		"<tools>\n")
	for _, tl := range tools {
		b.Ct(toolSchemaJSON(tl))
		b.Sp("\n")
	}
	b.Sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n")
	b.Sp(ToolCallOpen + "\n")
	b.Ct("<function={function-name}>\n" +
		"<parameter={parameter-name}>\n" +
		"{parameter-value}\n" +
		"</parameter>\n" +
		"</function>\n")
	b.Sp(ToolCallClose)
}

// toolSchemaJSON is json.dumps of the tool as encoding_qwen4.py's _normalize_tools passes it on:
// {"type": "function", "function": <definition>}. The client's own function object, when the tool
// carries one, is dumped as sent (key order, an empty description and fields such as "strict" kept);
// otherwise the definition is built from the name, a non-empty description and the parameters.
func toolSchemaJSON(t chatcore.Tool) string {
	if def, err := chatcore.ParseJV(t.Definition); err == nil && def.Kind == chatcore.JObj {
		return `{"type": "function", "function": ` + chatcore.PyLoadsDumps(def) + "}"
	}
	var sb strings.Builder
	sb.WriteString(`{"type": "function", "function": {"name": ` + chatcore.PyQuote(t.Name))
	if t.Description != "" {
		sb.WriteString(`, "description": ` + chatcore.PyQuote(t.Description))
	}
	if len(bytes.TrimSpace(t.Parameters)) > 0 {
		params := string(t.Parameters)
		if v, err := chatcore.ParseJV(t.Parameters); err == nil {
			params = chatcore.PyLoadsDumps(v)
		}
		sb.WriteString(`, "parameters": ` + params)
	}
	sb.WriteString("}}")
	return sb.String()
}

// reorderToolResults stably reorders each consecutive run of tool turns to match the preceding
// assistant turn's tool_calls order by ToolCallID. If any tool turn in a run has a missing or
// unknown ToolCallID, that run is left in its input order.
func reorderToolResults(turns []chatcore.Turn) []chatcore.Turn {
	out := make([]chatcore.Turn, 0, len(turns))
	var idPos map[string]int
	for i := 0; i < len(turns); {
		m := turns[i]
		if m.Role == "assistant" {
			idPos = make(map[string]int, len(m.ToolCalls))
			for pos, tc := range m.ToolCalls {
				if tc.ID != "" {
					if _, dup := idPos[tc.ID]; !dup {
						idPos[tc.ID] = pos + 1
					}
				}
			}
			out = append(out, m)
			i++
			continue
		}
		if m.Role != "tool" {
			out = append(out, m)
			i++
			continue
		}
		start := i
		unresolved := false
		for i < len(turns) && turns[i].Role == "tool" {
			if turns[i].ToolCallID == "" || idPos[turns[i].ToolCallID] == 0 {
				unresolved = true
			}
			i++
		}
		run := slices.Clone(turns[start:i])
		if !unresolved {
			slices.SortStableFunc(run, func(a, b chatcore.Turn) int {
				return idPos[a.ToolCallID] - idPos[b.ToolCallID]
			})
		}
		out = append(out, run...)
	}
	return out
}

// ParseTools extracts complete Qwen 4 XML tool calls and leading prose from an assistant reply body
// (after reasoning has been split off). Truncated blocks missing </tool_call> or </function> are
// ignored rather than returned with partial arguments. When tools are provided, parameter values
// follow the declared JSON schema (so string parameters like "75001" stay strings); with nil tools
// values are parsed as JSON with raw-string fallback.
// A complete block holding a JSON call ({"name", "arguments"}, the ChatML form) is read too.
func ParseTools(out string, tools []chatcore.Tool) ([]chatcore.ToolCall, string) {
	lead, rest, ok := strings.Cut(out, ToolCallOpen)
	if !ok {
		return nil, strings.TrimSpace(out)
	}
	var calls []chatcore.ToolCall
	for {
		body, next, hasEnd := strings.Cut(rest, ToolCallClose)
		if !hasEnd {
			break
		}
		if c, ok := chatcore.CallFromJSON(strings.TrimSpace(body), "arguments"); ok {
			calls = append(calls, c)
		} else if c, ok := toolwire.ParseQwenXMLCall(body, tools); ok {
			calls = append(calls, c)
		}
		_, rest, ok = strings.Cut(next, ToolCallOpen)
		if !ok {
			break
		}
	}
	return calls, strings.TrimSpace(lead)
}
