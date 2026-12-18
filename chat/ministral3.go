package chat

import (
	"strings"

	"github.com/townsendmerino/goinfer/constrain"
	"github.com/townsendmerino/goinfer/internal/chat/ministral3"
)

// Ministral is Ministral 3's own template (mistralai/Ministral-3-8B-Instruct-2512's chat_template.jinja), rendered natively
// with its tool calls: "[SYSTEM_PROMPT]" blocks, the tools as "[AVAILABLE_TOOLS]" before the first user turn, and calls as
// "[TOOL_CALLS]NAME[ARGS]{…}". Detect must not route it to Mistral(): the two share "[INST]" and differ in spacing, in
// where the system prompt goes and in the call form.
//
// The system block is rendered FIRST, right after "<s>": the real template writes it wherever a system message falls, and
// the caller's separate system parameter can only be the first message.
//
// NOT implemented: the template's default system message (injected only when the caller gives none: a long, Mistral-product-
// branded prompt naming the model and "Le Chat"). It is deliberately not replicated, as ChatML() leaves out Qwen's default;
// injecting Mistral's product identity into a self-hosted response would be wrong, not just an omission. So the no-system
// case is NOT byte-exact for this family.
//
// Every marker is a single control token of Ministral 3's tokenizer, so a marker a user types stays literal, and an image
// block in a user turn is a content gap the vision splice can find.
func Ministral() *Template { return templateFromEncoding(ministral3Encoding{}) }

type ministral3Encoding struct{}

func (ministral3Encoding) Name() string    { return "ministral" }
func (ministral3Encoding) Stops() []string { return []string{ministral3.EOS} }

func (ministral3Encoding) Render(_ encodingOpts, system string, turns []Turn, tools []Tool) []Segment {
	return ministral3.Segments(system, toCoreTurns(turns), toCoreTools(tools))
}

func (ministral3Encoding) ParseTools(out string, _ []Tool) ([]ToolCall, string) {
	calls, lead := ministral3.ParseTools(out)
	return fromCoreCalls(calls), lead
}

func (ministral3Encoding) ToolCallOpener() (string, bool) { return ministral3.CallOpen, true }

func (ministral3Encoding) CallsGrammar(tools []constrain.ToolSpec, _ bool) (constrain.Grammar, []string, error) {
	g, err := constrain.NamedToolCallsGrammar(tools, ministral3.CallWrap)
	return g, []string{ministral3.CallOpen}, err
}

// ministralFor is Ministral for a "[SYSTEM_PROMPT]" template t ("" for a checkpoint without one). Earlier Mistral releases
// write the same turns with another call form (Mistral Small 3.1 a JSON list after "[TOOL_CALLS]", 3.2 a "[CALL_ID]"), so
// only a template that writes Ministral 3's supports tools.
func ministralFor(t string) *Template {
	if strings.Contains(t, ministral3.ArgsOpen) && !strings.Contains(t, "[CALL_ID]") {
		return Ministral()
	}
	return templateFromEncoding(ministralTextEncoding{})
}

// ministralTextEncoding is ministral3Encoding without tools: a replayed call is dropped and its result is a user turn.
type ministralTextEncoding struct{}

func (ministralTextEncoding) Name() string    { return ministral3Encoding{}.Name() }
func (ministralTextEncoding) Stops() []string { return ministral3Encoding{}.Stops() }

func (ministralTextEncoding) Render(_ encodingOpts, system string, turns []Turn, _ []Tool) []Segment {
	core := toCoreTurns(turns)
	for i := range core {
		core[i].ToolCalls = nil
		if core[i].Role != "assistant" {
			core[i].Role = "user"
		}
	}
	return ministral3.Segments(system, core, nil)
}
