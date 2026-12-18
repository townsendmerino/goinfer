package chat

import (
	"strings"

	"github.com/townsendmerino/goinfer/internal/chat/llama4"
)

// Llama4 returns Llama 4's chat template in the form its first release carried, rendered natively: the tools as JSON
// in the first user turn, and a call as a bare `{"name", "parameters"}` object. The later release asks for
// `[name(key="value")]` calls instead; Detect does not match it.
func Llama4() *Template { return templateFromEncoding(llama4Encoding{}) }

type llama4Encoding struct{}

func (llama4Encoding) Name() string    { return "llama4" }
func (llama4Encoding) Stops() []string { return []string{llama4.EOT, llama4.EOM, llama4.EndOfText} }

func (llama4Encoding) Render(opts encodingOpts, system string, turns []Turn, tools []Tool) []Segment {
	return llama4.Segments(opts.has, system, toCoreTurns(turns), toCoreTools(tools))
}

func (llama4Encoding) ParseTools(out string, _ []Tool) ([]ToolCall, string) {
	calls, lead := llama4.ParseTools(out)
	return fromCoreCalls(calls), lead
}

// ToolCallOpener: a call is a bare object, so no literal bounds the prose before it.
func (llama4Encoding) ToolCallOpener() (string, bool) { return "", false }

// isLlama4Meta recognizes the first release's template by its turn markers and its JSON call form.
func isLlama4Meta(meta Meta) bool {
	t := meta.ChatTemplate
	return strings.Contains(t, llama4.HeaderStart) && strings.Contains(t, llama4.PythonStart) && strings.Contains(t, `"parameters": `)
}
