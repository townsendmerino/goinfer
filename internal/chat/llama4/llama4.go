package llama4

import (
	"bytes"
	"encoding/json"
	"strings"

	"github.com/townsendmerino/goinfer/internal/chat/chatcore"
)

// Llama 4 control tokens.
const (
	BOS         = "<|begin_of_text|>"
	EndOfText   = "<|end_of_text|>"
	HeaderStart = "<|header_start|>"
	HeaderEnd   = "<|header_end|>"
	EOT         = "<|eot|>"
	EOM         = "<|eom|>"
	PythonStart = "<|python_start|>"
	PythonEnd   = "<|python_end|>"
)

const toolsHead = "Given the following functions, please respond with a JSON for a function call " +
	"with its proper arguments that best answers the given prompt.\n\n" +
	`Respond in the format {"name": function name, "parameters": dictionary of argument name and its value}.` +
	"Do not use variables.\n\n"

// Segments renders a conversation as the template does with add_generation_prompt. The tools go at the head of the first
// turn after the system prompt, which is written as a user turn. hasToken reports a marker the vocabulary holds as a
// token (nil: all of them).
func Segments(hasToken func(string) bool, system string, turns []chatcore.Turn, tools []chatcore.Tool) []chatcore.Segment {
	b := chatcore.NewToolBuf(hasToken)
	header := func(role string) {
		b.Mark(HeaderStart)
		b.Txt(role)
		b.Mark(HeaderEnd)
		b.Txt("\n\n")
	}
	b.Mark(BOS)
	if system == "" && len(turns) > 0 && turns[0].Role == "system" {
		system, turns = turns[0].Content, turns[1:]
	}
	if system != "" {
		header("system")
		if len(tools) > 0 {
			b.Txt("Environment: ipython\n")
		}
		b.Txt(strings.TrimSpace(system))
		b.Mark(EOT)
	}
	if len(tools) > 0 && len(turns) > 0 {
		header("user")
		b.Txt(toolsHead)
		for _, t := range tools {
			b.Txt(toolJSON(t) + "\n\n")
		}
		b.Txt(strings.TrimSpace(turns[0].Content))
		b.Mark(EOT)
		turns = turns[1:]
	}
	for _, m := range turns {
		switch {
		case m.Role == "tool":
			header("ipython")
			b.Txt(chatcore.PyQuote(m.Content))
		case len(m.ToolCalls) > 0:
			header("assistant")
			b.Mark(PythonStart)
			b.Txt(m.Content)
			b.Mark(PythonEnd)
			for _, c := range m.ToolCalls {
				b.Txt(`{"name": "` + c.Name + `", "parameters": ` + argsJSON(c.Arguments) + "}")
			}
		default:
			header(m.Role)
			b.Txt(m.Content)
		}
		b.Mark(EOT)
	}
	header("assistant")
	return b.Out()
}

// argsJSON is a call's arguments as the template's tojson writes them.
func argsJSON(raw json.RawMessage) string {
	if len(bytes.TrimSpace(raw)) == 0 {
		return "{}"
	}
	v, err := chatcore.ParseJV(raw)
	if err != nil {
		return chatcore.PyQuote(string(raw))
	}
	return chatcore.PyLoadsDumps(v)
}

// toolJSON is a tool as the template's tojson(indent=4) writes the OpenAI tool object.
func toolJSON(t chatcore.Tool) string {
	compact := chatcore.OpenAIToolJSON(t)
	var out bytes.Buffer
	if json.Indent(&out, []byte(compact), "", "    ") != nil {
		return compact
	}
	return out.String()
}

// ParseTools reads the calls of a reply, `{"name": NAME, "parameters": {…}}` objects one after another, and the prose
// before them, without its python markers.
func ParseTools(out string) ([]chatcore.ToolCall, string) {
	at := strings.IndexByte(out, '{')
	if at < 0 {
		return nil, out
	}
	var calls []chatcore.ToolCall
	for rest := out[at:]; strings.HasPrefix(rest, "{"); {
		c, ok := chatcore.CallFromJSON(rest, "parameters")
		if !ok {
			break
		}
		calls = append(calls, c)
		var obj json.RawMessage
		dec := json.NewDecoder(strings.NewReader(rest))
		if dec.Decode(&obj) != nil {
			break
		}
		rest = strings.TrimLeft(rest[dec.InputOffset():], "; \t\r\n")
	}
	if len(calls) == 0 {
		return nil, out
	}
	lead := strings.NewReplacer(PythonStart, "", PythonEnd, "").Replace(out[:at])
	return calls, strings.TrimSpace(lead)
}
