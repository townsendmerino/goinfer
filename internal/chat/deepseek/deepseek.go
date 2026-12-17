package deepseek

import (
	"encoding/json"
	"strings"

	"github.com/townsendmerino/goinfer/internal/chat/chatcore"
)

// DeepSeek-V3 control tokens.
const (
	BOS          = "<｜begin▁of▁sentence｜>"
	EOS          = "<｜end▁of▁sentence｜>"
	User         = "<｜User｜>"
	Assistant    = "<｜Assistant｜>"
	CallsBegin   = "<｜tool▁calls▁begin｜>"
	CallsEnd     = "<｜tool▁calls▁end｜>"
	CallBegin    = "<｜tool▁call▁begin｜>"
	CallEnd      = "<｜tool▁call▁end｜>"
	Sep          = "<｜tool▁sep｜>"
	OutputsBegin = "<｜tool▁outputs▁begin｜>"
	OutputsEnd   = "<｜tool▁outputs▁end｜>"
	OutputBegin  = "<｜tool▁output▁begin｜>"
	OutputEnd    = "<｜tool▁output▁end｜>"
)

var marks = []string{BOS, EOS, User, Assistant, CallsBegin, CallsEnd, CallBegin, CallEnd, Sep,
	OutputsBegin, OutputsEnd, OutputBegin, OutputEnd}

// CallPrefix and CallSuffix wrap one call's arguments: the tool's name follows CallPrefix, and the arguments are a
// JSON object fenced as the template writes them.
const (
	CallPrefix = CallBegin + "function" + Sep
	argsOpen   = "\n```json\n"
	argsClose  = "\n```" + CallEnd
)

// CallWrap is the text around one call's arguments, for name.
func CallWrap(name string) (prefix, suffix string) { return CallPrefix + name + argsOpen, argsClose }

// Segments renders a conversation as the template does with add_generation_prompt. Every system message, the
// system prompt first, is joined at the top with blank lines between; the template writes no tool declarations, so
// a caller describes the tools in the system prompt. hasToken reports a marker the vocabulary holds as a token (nil:
// all of them). The template's own quirks are kept: its first tool call opens the call block and does not close it,
// every later call closes it, and the tool outputs ending the prompt leave no assistant marker after them.
func Segments(hasToken func(string) bool, system string, turns []chatcore.Turn) []chatcore.Segment {
	b := chatcore.NewToolBuf(hasToken, marks...)
	var sys []string
	if system != "" {
		sys = append(sys, system)
	}
	for _, m := range turns {
		if m.Role == "system" || m.Role == "developer" {
			sys = append(sys, m.Content)
		}
	}
	b.Mark(BOS)
	b.Txt(strings.Join(sys, "\n\n"))
	isTool, firstCall, firstOutput := false, true, true
	for _, m := range turns {
		switch m.Role {
		case "user":
			isTool = false
			b.Mark(User)
			b.Txt(m.Content)
		case "assistant":
			if len(m.ToolCalls) > 0 && m.Content == "" { // the template's `content is none`
				isTool = false
				for _, c := range m.ToolCalls {
					if firstCall {
						b.Mark(Assistant)
						b.Mark(CallsBegin)
					} else {
						b.Txt("\n")
					}
					b.Lit(CallPrefix)
					b.Txt(c.Name + argsOpen + argsText(c.Arguments) + "\n```")
					b.Mark(CallEnd)
					if !firstCall {
						b.Mark(CallsEnd)
						b.Mark(EOS)
					}
					firstCall = false
				}
				continue
			}
			if isTool {
				b.Mark(OutputsEnd)
				isTool = false
			} else {
				b.Mark(Assistant)
			}
			b.Txt(m.Content)
			b.Mark(EOS)
		case "tool":
			isTool = true
			if firstOutput {
				b.Lit(OutputsBegin + OutputBegin)
				firstOutput = false
			} else {
				b.Txt("\n")
				b.Mark(OutputBegin)
			}
			b.Txt(m.Content)
			b.Mark(OutputEnd)
		}
	}
	if isTool {
		b.Mark(OutputsEnd)
	} else {
		b.Mark(Assistant)
	}
	return b.Out()
}

// argsText is a call's arguments as the template writes them: the JSON text, "{}" for none.
func argsText(raw json.RawMessage) string {
	if t := strings.TrimSpace(string(raw)); t != "" {
		return t
	}
	return "{}"
}

// ParseTools reads the calls in a reply and the prose before them. A call is
// `<｜tool▁call▁begin｜>function<｜tool▁sep｜>NAME` then its arguments fenced as ```json, up to `<｜tool▁call▁end｜>`; one
// whose arguments are not a JSON object gives no call, and one that does not close ends the scan.
func ParseTools(out string) ([]chatcore.ToolCall, string) {
	lead, rest, found := strings.Cut(out, CallsBegin)
	if !found {
		lead, rest, found = strings.Cut(out, CallBegin)
		rest = CallBegin + rest
	}
	if !found {
		return nil, out
	}
	var calls []chatcore.ToolCall
	for {
		_, after, ok := strings.Cut(rest, CallBegin)
		if !ok {
			break
		}
		body, next, ok := strings.Cut(after, CallEnd)
		if !ok {
			break
		}
		rest = next
		if c, ok := parseCall(body); ok {
			calls = append(calls, c)
		}
	}
	return calls, strings.TrimSpace(lead)
}

// parseCall reads one call's body: its type, the separator, the name, and the fenced arguments.
func parseCall(body string) (chatcore.ToolCall, bool) {
	_, rest, ok := strings.Cut(body, Sep)
	if !ok {
		return chatcore.ToolCall{}, false
	}
	name, args, ok := strings.Cut(rest, "\n")
	name = strings.TrimSpace(name)
	if !ok || name == "" {
		return chatcore.ToolCall{}, false
	}
	args = strings.TrimSpace(args)
	args = strings.TrimPrefix(args, "```json")
	args = strings.TrimSuffix(strings.TrimSpace(args), "```")
	args = strings.TrimSpace(args)
	var obj map[string]json.RawMessage
	if json.Unmarshal([]byte(args), &obj) != nil || obj == nil {
		return chatcore.ToolCall{}, false
	}
	return chatcore.ToolCall{Name: name, Arguments: json.RawMessage(args)}, true
}
