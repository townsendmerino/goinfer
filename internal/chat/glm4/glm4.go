package glm4

import (
	"encoding/json"
	"strings"
	"unicode"

	"github.com/townsendmerino/goinfer/internal/chat/chatcore"
)

// GLM-4.5 control tokens.
const (
	Prefix       = "[gMASK]<sop>"
	System       = "<|system|>"
	User         = "<|user|>"
	Assistant    = "<|assistant|>"
	Observation  = "<|observation|>"
	EndOfText    = "<|endoftext|>"
	ThinkOpen    = "<think>"
	ThinkClose   = "</think>"
	ToolCallOpen = "<tool_call>"
	NoThink      = "/nothink"
)

var marks = []string{"[gMASK]", "<sop>", System, User, Assistant, Observation, EndOfText, ThinkOpen, ThinkClose,
	ToolCallOpen, "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>", "<tool_response>",
	"</tool_response>", NoThink}

const toolsHead = System + "\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" +
	"You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"

const toolsTail = "</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n" +
	"<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n" +
	"<arg_key>{arg-key-2}</arg_key>\n<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>"

// Segments renders a conversation as the template does with add_generation_prompt. thinkOff is the template's
// enable_thinking=false: each user turn gains "/nothink" and the prompt ends with an empty think block. An assistant
// turn's reasoning is written only after the last user turn, as the template's history rule keeps it. hasToken
// reports a marker the vocabulary holds as a token (nil: all of them).
func Segments(hasToken func(string) bool, thinkOff bool, system string, turns []chatcore.Turn, tools []chatcore.Tool) []chatcore.Segment {
	b := chatcore.NewToolBuf(hasToken, marks...)
	b.Lit(Prefix)
	if len(tools) > 0 {
		b.Lit(toolsHead)
		for _, t := range tools {
			b.Txt(toolJSON(t) + "\n")
		}
		b.Lit(toolsTail)
	}
	if system != "" {
		b.Lit(System + "\n")
		b.Txt(system)
	}
	lastUser := -1
	for i, m := range turns {
		if m.Role == "user" {
			lastUser = i
		}
	}
	for i, m := range turns {
		switch m.Role {
		case "user":
			b.Lit(User + "\n")
			b.Txt(m.Content)
			if thinkOff && !strings.HasSuffix(m.Content, NoThink) {
				b.Lit(NoThink)
			}
		case "assistant":
			assistant(b, m, i > lastUser)
		case "tool":
			if i == 0 || turns[i-1].Role != "tool" { // the template's loop.first or a turn after a non-tool one
				b.Lit(Observation)
			}
			b.Lit("\n<tool_response>\n")
			b.Txt(m.Content)
			b.Lit("\n</tool_response>")
		case "system", "developer":
			b.Lit(System + "\n")
			b.Txt(m.Content)
		}
	}
	b.Lit(Assistant)
	if thinkOff {
		b.Lit("\n" + ThinkOpen + ThinkClose)
	}
	return b.Out()
}

// assistant writes one assistant turn. Reasoning comes from the turn's own, or from a think block in its content;
// kept is whether the turn follows the last user turn.
func assistant(b *chatcore.ToolBuf, m chatcore.Turn, kept bool) {
	b.Lit(Assistant)
	reasoning, content := m.Reasoning, m.Content
	if reasoning == "" && strings.Contains(content, ThinkClose) {
		before, _, _ := strings.Cut(content, ThinkClose)
		before = strings.TrimRight(before, "\n")
		if i := strings.LastIndex(before, ThinkOpen); i >= 0 {
			before = before[i+len(ThinkOpen):]
		}
		reasoning = strings.TrimLeft(before, "\n")
		content = strings.TrimLeft(content[strings.LastIndex(content, ThinkClose)+len(ThinkClose):], "\n")
	}
	if kept && reasoning != "" {
		b.Lit("\n" + ThinkOpen)
		b.Txt(pyStrip(reasoning))
		b.Lit(ThinkClose)
	} else {
		b.Lit("\n" + ThinkOpen + ThinkClose)
	}
	if c := pyStrip(content); c != "" {
		b.Txt("\n" + c)
	}
	for _, c := range m.ToolCalls {
		b.Txt("\n")
		b.Lit(ToolCallOpen)
		b.Txt(c.Name + "\n")
		args, err := chatcore.ParseJV(c.Arguments)
		if err != nil || args.Kind != chatcore.JObj {
			b.Lit("</tool_call>")
			continue
		}
		for _, k := range args.Keys {
			b.Lit("<arg_key>")
			b.Txt(k)
			b.Lit("</arg_key>\n<arg_value>")
			if v := args.Vals[k]; v.Kind == chatcore.JStr {
				b.Txt(v.S)
			} else {
				b.Txt(chatcore.PyLoadsDumps(v))
			}
			b.Lit("</arg_value>\n")
		}
		b.Lit("</tool_call>")
	}
}

// toolJSON is a tool as the template's tojson(ensure_ascii=False) writes the OpenAI tool object: the client's own
// function object when it sent one, else its name, description and parameters.
func toolJSON(t chatcore.Tool) string {
	fn := string(t.Definition)
	if strings.TrimSpace(fn) == "" {
		var sb strings.Builder
		sb.WriteString(`{"name":` + quote(t.Name))
		if t.Description != "" {
			sb.WriteString(`,"description":` + quote(t.Description))
		}
		if p := strings.TrimSpace(string(t.Parameters)); p != "" {
			sb.WriteString(`,"parameters":` + p)
		}
		sb.WriteString("}")
		fn = sb.String()
	}
	v, err := chatcore.ParseJV([]byte(`{"type":"function","function":` + fn + `}`))
	if err != nil {
		return `{"type": "function", "function": {"name": ` + chatcore.PyQuote(t.Name) + `}}`
	}
	return chatcore.PyLoadsDumps(v)
}

func quote(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}

// pyStrip is Python's str.strip(), which also trims U+001C..U+001F.
func pyStrip(s string) string {
	return strings.TrimFunc(s, func(r rune) bool { return unicode.IsSpace(r) || (r >= 0x1c && r <= 0x1f) })
}
