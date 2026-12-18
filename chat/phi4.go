package chat

import (
	"strings"

	"github.com/townsendmerino/goinfer/constrain"
	"github.com/townsendmerino/goinfer/internal/chat/phi4"
)

// Phi4 returns microsoft/phi-4's chat template, rendered natively: ChatML's markers with "<|im_sep|>" between a turn's role
// and its content. The template defines no tool form, so it supports no tools.
func Phi4() *Template { return templateFromEncoding(phi4Encoding{}) }

// Phi4Mini returns microsoft/Phi-4-mini-instruct's chat template, rendered natively, with the tool list its model card
// describes and the "<|tool_call|>[{"name", "arguments"}]<|/tool_call|>" calls the model replies with.
func Phi4Mini() *Template { return templateFromEncoding(phi4MiniEncoding{}) }

type phi4Encoding struct{}

func (phi4Encoding) Name() string    { return "phi4" }
func (phi4Encoding) Stops() []string { return []string{phi4.ImEnd, phi4.EndOfText} }

func (phi4Encoding) Render(_ encodingOpts, system string, turns []Turn, _ []Tool) []Segment {
	return phi4.Segments(system, toCoreTurns(turns))
}

type phi4MiniEncoding struct{}

func (phi4MiniEncoding) Name() string    { return "phi4_mini" }
func (phi4MiniEncoding) Stops() []string { return []string{phi4.End, phi4.EndOfText} }

func (phi4MiniEncoding) Render(opts encodingOpts, system string, turns []Turn, tools []Tool) []Segment {
	return phi4.MiniSegments(opts.has, system, toCoreTurns(turns), toCoreTools(tools))
}

func (phi4MiniEncoding) ParseTools(out string, _ []Tool) ([]ToolCall, string) {
	calls, lead := phi4.ParseTools(out)
	return fromCoreCalls(calls), lead
}

func (phi4MiniEncoding) ToolCallOpener() (string, bool) { return phi4.CallOpen, true }

func (phi4MiniEncoding) CallsGrammar(tools []constrain.ToolSpec, _ bool) (constrain.Grammar, []string, error) {
	g, err := constrain.ToolCallsGrammar(phi4.CallOpen, phi4.CallClose, "arguments", true, tools)
	return g, []string{phi4.CallOpen}, err
}

// isPhi4Meta recognizes phi-4's released template. Phi-4-reasoning's writes the same markers around a system prompt of
// its own and is not this one.
func isPhi4Meta(meta Meta) bool {
	t := meta.ChatTemplate
	return strings.Contains(t, "'<|im_start|>user<|im_sep|>' + message['content'] + '<|im_end|>'}}") &&
		strings.Contains(t, "'<|im_start|>system<|im_sep|>' + message['content'] + '<|im_end|>'}}")
}

// isPhi4MiniMeta recognizes Phi-4-mini's template by its tool markers and its <|role|> turns.
func isPhi4MiniMeta(meta Meta) bool {
	t := meta.ChatTemplate
	return strings.Contains(t, phi4.Tool) && strings.Contains(t, phi4.ToolClose) &&
		strings.Contains(t, "'<|' + message['role'] + '|>' + message['content']")
}
