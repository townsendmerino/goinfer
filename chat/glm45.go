package chat

import (
	"strings"

	"github.com/townsendmerino/goinfer/internal/chat/glm4"
	"github.com/townsendmerino/goinfer/internal/chat/reasoning"
	"github.com/townsendmerino/goinfer/internal/chat/toolwire"
)

// Glm45 returns GLM-4.5's chat template, rendered natively, with its XML tool calls and default-on thinking.
// WithThinking(ThinkOff) renders the template's enable_thinking=false.
func Glm45() *Template { return templateFromEncoding(glm45Encoding{}) }

type glm45Encoding struct{}

func (glm45Encoding) Name() string { return "glm45" }
func (glm45Encoding) Stops() []string {
	return []string{glm4.EndOfText, glm4.User, glm4.Observation}
}

func (glm45Encoding) Render(opts encodingOpts, system string, turns []Turn, tools []Tool) []Segment {
	return glm4.Segments(opts.has, opts.think == ThinkOff, system, toCoreTurns(turns), toCoreTools(tools))
}

func (glm45Encoding) ParseTools(out string, tools []Tool) ([]ToolCall, string) {
	calls, lead := toolwire.ParseFlint(out, toCoreTools(tools))
	return fromCoreCalls(calls), lead
}

func (glm45Encoding) ToolCallOpener() (string, bool) { return glm4.ToolCallOpen, true }

func (glm45Encoding) Reasoning(opts encodingOpts) *Reasoning {
	return wrapReasoning(&reasoning.Spec{
		OpenText: glm4.ThinkOpen, CloseText: glm4.ThinkClose,
		OpenTok: glm4.ThinkOpen, CloseTok: glm4.ThinkClose,
		DefaultIsOn: true,
	})
}

func (glm45Encoding) ThinkingPossible(opts encodingOpts) bool { return opts.think != ThinkOff }

func (glm45Encoding) PromptOpensThink(encodingOpts) bool { return false }

// isGLM45Meta recognizes GLM-4.5's text template: the `[gMASK]<sop>` opening, its XML tool-call pairs and its
// /nothink switch, without the image markers of GLM-OCR and the GLM-4.5V family.
func isGLM45Meta(meta Meta) bool {
	t := meta.ChatTemplate
	return strings.Contains(t, glm4.Prefix) && strings.Contains(t, "<arg_key>") && strings.Contains(t, glm4.Observation) &&
		strings.Contains(t, glm4.NoThink) && !strings.Contains(t, "<|begin_of_image|>")
}
