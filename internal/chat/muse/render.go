package muse

import (
	"bytes"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/townsendmerino/goinfer/internal/chat/chatcore"
)

// Muse Glimmer's control tokens and channel headers.
const (
	BOS        = "<|begin_of_text|>"
	EndOfText  = "<|end_of_text|>"
	Start      = "<|start|>"
	Message    = "<|message|>"
	EOM        = "<|eom|>" // ends a message; the turn goes on
	EOT        = "<|eot|>" // ends the turn
	SelfHeader = " to=self"
	SelfOpen   = SelfHeader + Message
	UserHeader = "assistant to=user"
)

// DefaultEffort is the reasoning effort the template takes when none is given.
const DefaultEffort = "xhigh"

// efforts is the number the prompt states for each reasoning effort.
var efforts = map[string]int{"low": 8, "medium": 32, "high": 256, "xhigh": 512}

// NormalizeEffort lower-cases s and reports whether the template takes it.
func NormalizeEffort(s string) (string, bool) {
	e := strings.ToLower(strings.TrimSpace(s))
	_, ok := efforts[e]
	return e, ok
}

const cutoffDate = "2026-02-28"

// esc is the template's own neutralising of control-token and media-placeholder text in caller data.
var esc = strings.NewReplacer("<|", "< |", "<image>", "< image>", "<video>", "< video>").Replace

func escHeader(s string) string {
	return strings.NewReplacer("\r", " ", "\n", " ").Replace(esc(s))
}

var attrEsc = strings.NewReplacer("&", "&amp;", `"`, "&quot;", "'", "&#39;", "<", "&lt;", ">", "&gt;")

func escAttr(s string) string { return attrEsc.Replace(escHeader(s)) }

var effortWording = strings.NewReplacer(
	"Reasoning effort", "Reasoning strength",
	"Reasoning Effort", "Reasoning Strength",
	"reasoning effort", "reasoning strength",
	"REASONING EFFORT", "REASONING STRENGTH",
)

func isSystem(role string) bool { return role == "system" || role == "developer" }

// Segments renders a conversation as the template does with add_generation_prompt. system (or a leading system or
// developer turn) becomes part of the one system message the template always writes; later ones stay in place. now dates
// the system message. hasToken reports a marker the vocabulary holds as a token (nil: all of them).
func Segments(hasToken func(string) bool, now time.Time, effort, system string, turns []chatcore.Turn, tools []chatcore.Tool) []chatcore.Segment {
	b := chatcore.NewToolBuf(hasToken)
	open := func(header string) {
		b.Mark(Start)
		b.Txt(header)
		b.Mark(Message)
	}
	if system == "" && len(turns) > 0 && isSystem(turns[0].Role) {
		system, turns = turns[0].Content, turns[1:]
	}
	instructions := effortWording.Replace(esc(system))

	parts := []string{
		"You are an open source large language model trained by Meta Superintelligence Labs",
		"Knowledge cutoff: " + cutoffDate + ".",
		"Current date: " + now.Format("2006-01-02") + ".",
	}
	if instructions != "" {
		parts = append(parts, instructions)
	}
	if len(tools) > 0 {
		parts = append(parts, toolDefs(tools))
	}
	if !strings.Contains(strings.ToLower(instructions), "reasoning strength:") {
		if _, ok := efforts[effort]; !ok {
			effort = DefaultEffort
		}
		parts = append(parts, "Reasoning strength: "+strconv.Itoa(efforts[effort])+".")
	}
	parts = append(parts, recipients(tools))

	b.Mark(BOS)
	open("system")
	b.Txt(strings.Join(parts, "\n\n"))
	b.Mark(EOT)

	names := callNames(turns)
	for i, m := range turns {
		end := EOT
		if i+1 < len(turns) && turns[i+1].Role == m.Role {
			end = EOM
		}
		switch {
		case isSystem(m.Role), m.Role == "user":
			open(m.Role)
			b.Txt(esc(m.Content))
			b.Mark(EOT)
		case m.Role == "tool":
			name := toolName(m, names)
			open("tool " + escHeader(name))
			b.Txt(`<tool_output name="` + escAttr(name) + "\">\n")
			b.Txt(esc(m.Content))
			b.Txt("\n</tool_output>")
			b.Mark(EOT)
		case m.Role == "assistant":
			if m.Reasoning != "" {
				open("assistant to=self")
				b.Txt(esc(m.Reasoning))
				b.Mark(EOM)
			}
			body := esc(m.Content)
			switch {
			case len(m.ToolCalls) > 0:
				if body != "" {
					open("assistant to=commentary")
					b.Txt(body)
					b.Mark(EOM)
				}
				for j, c := range m.ToolCalls {
					open("assistant to=" + escHeader(c.Name))
					b.Txt(atem(c))
					if j == len(m.ToolCalls)-1 {
						b.Mark(end)
					} else {
						b.Mark(EOM)
					}
				}
			case body != "" || m.Reasoning == "":
				open("assistant to=user")
				b.Txt(body)
				b.Mark(EOT)
			}
		}
	}
	b.Mark(Start)
	b.Txt("assistant")
	return b.Out()
}

// callNames maps each call id in the conversation to its function's name.
func callNames(turns []chatcore.Turn) map[string]string {
	names := map[string]string{}
	for _, t := range turns {
		for _, c := range t.ToolCalls {
			if c.ID != "" {
				names[c.ID] = c.Name
			}
		}
	}
	return names
}

// toolName is the name a tool result is written under: its own, else its call's, else the call id.
func toolName(t chatcore.Turn, names map[string]string) string {
	if t.ToolName != "" {
		return t.ToolName
	}
	if n, ok := names[t.ToolCallID]; ok {
		return n
	}
	return t.ToolCallID
}

// arguments is a call's arguments object, ok false when they are not one (the template refuses those).
func arguments(c chatcore.ToolCall) (chatcore.JV, bool) {
	if len(bytes.TrimSpace(c.Arguments)) == 0 {
		return chatcore.JV{Kind: chatcore.JObj}, true
	}
	v, err := chatcore.ParseJV(c.Arguments)
	return v, err == nil && v.Kind == chatcore.JObj
}

// atem is one call in the template's ATEM markup.
func atem(c chatcore.ToolCall) string {
	var b strings.Builder
	b.WriteString("<atem:function_calls>\n<atem:invoke name=\"" + escAttr(c.Name) + "\">\n")
	args, _ := arguments(c)
	for _, k := range args.Keys {
		b.WriteString(`<atem:parameter name="` + escAttr(k) + `">`)
		switch v := args.Vals[k]; v.Kind {
		case chatcore.JStr:
			b.WriteString(esc(v.S))
		case chatcore.JNum:
			b.WriteString(chatcore.PyNumber(v.S))
		case chatcore.JBool:
			b.WriteString(strconv.FormatBool(v.B))
		case chatcore.JNull:
			b.WriteString("null")
		default:
			b.WriteString(esc(chatcore.PyLoadsDumps(v)))
		}
		b.WriteString("</atem:parameter>\n")
	}
	b.WriteString("</atem:invoke>\n</atem:function_calls>")
	return b.String()
}

const toolsIntro = "In this environment you have access to a set of tools you can use to answer the user's question.\n\n" +
	`You can invoke a function by writing a "<atem:function_calls>" block like the following:` + "\n" +
	"<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n" +
	"String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n" +
	"Here are the functions available in JSONSchema format:\n"

const toolsExamples = "\n\n" +
	"Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n" +
	"(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n" +
	"to=example_tool_name_1.example_function_name_1\n\n" +
	"<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n" +
	"<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n" +
	"</atem:invoke>\n</atem:function_calls>\n\n" +
	"to=example_tool_name_2.example_function_name_2\n\n" +
	"<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n" +
	"<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n" +
	"<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n" +
	"</atem:invoke>\n</atem:function_calls>\n\n" +
	"Tool Use Constraints:\n" +
	"You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."

// toolDefs is the system message's tool section. goinfer's tools are plain functions, so the template's namespace form
// has no counterpart here.
func toolDefs(tools []chatcore.Tool) string {
	var b strings.Builder
	b.WriteString(toolsIntro)
	b.WriteString("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas")
	for _, t := range tools {
		b.WriteString(functionLine(t))
	}
	b.WriteString(toolsExamples)
	return b.String()
}

// functionLine is one schema line. It reads the client's own function object when there is one, as the template does.
func functionLine(t chatcore.Tool) string {
	var desc, params chatcore.JV
	deferred := false
	def, err := chatcore.ParseJV(t.Definition)
	if len(t.Definition) > 0 && err == nil {
		desc, _ = def.Get("description")
		params, _ = def.Get("parameters")
		d, _ := def.Get("defer_loading")
		deferred = d.Truthy()
	} else {
		desc = chatcore.JV{Kind: chatcore.JStr, S: t.Description}
		params, _ = chatcore.ParseJV(t.Parameters)
	}
	text := ""
	if desc.Kind == chatcore.JStr {
		text = desc.S
	}
	head := "\n{\"name\": " + esc(chatcore.PyQuote(t.Name)) + ", \"description\": "
	if deferred {
		text += " [deferred: use tool_search to load full schema]"
		return head + esc(chatcore.PyQuote(text)) + ", \"defer_loading\": true}"
	}
	var p string
	switch {
	case !params.Truthy() || params.Kind == chatcore.JObj && len(params.Keys) == 0:
		p = `{"type": "object", "properties": {}, "additionalProperties": false}`
	case params.Kind == chatcore.JObj && !slices.Contains(params.Keys, "additionalProperties"):
		p = chatcore.PyLoadsDumps(params)
		p = p[:len(p)-1] + `, "additionalProperties": false}`
	default:
		p = chatcore.PyLoadsDumps(params)
	}
	return head + esc(chatcore.PyQuote(text)) + ", \"parameters\": " + esc(p) + "}"
}

// recipients is the system message's closing list of who a reply's messages may address.
func recipients(tools []chatcore.Tool) string {
	var b strings.Builder
	list := []string{`"self"`, `"commentary"`}
	b.WriteString("Use the appropriate recipient for each message:\n\n" +
		"- \"self\": private reasoning and tool planning.\n" +
		"- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n")
	if len(tools) > 0 {
		list = append(list, `"`+escHeader("[func_name] (e.g., "+tools[0].Name+")")+`"`)
		b.WriteString("- \"tool\" or \"[tool name]\": the name of the tool to call.\n")
	}
	list = append(list, `"user"`)
	b.WriteString("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n")
	b.WriteString("\n# Valid recipients: " + strings.Join(list, ", ") + ".")
	return b.String()
}

// CheckTurns reports a conversation the template raises on: a tool result with neither a name nor a call id, or call
// arguments that are not a JSON object.
func CheckTurns(turns []chatcore.Turn) error {
	names := callNames(turns)
	for _, t := range turns {
		if t.Role == "tool" && toolName(t, names) == "" {
			return errUnnamedResult
		}
		if t.Role != "assistant" {
			continue
		}
		for _, c := range t.ToolCalls {
			if _, ok := arguments(c); !ok {
				return errArguments
			}
		}
	}
	return nil
}
