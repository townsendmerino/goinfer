package chat

import (
	"strings"

	"github.com/townsendmerino/goinfer/constrain"
	"github.com/townsendmerino/goinfer/internal/chat/deepseek"
)

// DeepSeekV3 returns DeepSeek-V3's chat template (the V2.5 and V3 releases), rendered natively. The template writes
// no tool declarations: describe the tools in the system prompt.
func DeepSeekV3() *Template { return templateFromEncoding(deepseekEncoding{}) }

type deepseekEncoding struct{}

func (deepseekEncoding) Name() string    { return "deepseek_v3" }
func (deepseekEncoding) Stops() []string { return []string{deepseek.EOS} }

func (deepseekEncoding) Render(opts encodingOpts, system string, turns []Turn, _ []Tool) []Segment {
	return deepseek.Segments(opts.has, system, toCoreTurns(turns))
}

func (deepseekEncoding) ParseTools(out string, _ []Tool) ([]ToolCall, string) {
	calls, lead := deepseek.ParseTools(out)
	return fromCoreCalls(calls), lead
}

func (deepseekEncoding) ToolCallOpener() (string, bool) { return deepseek.CallsBegin, true }

func (deepseekEncoding) CallsGrammar(tools []constrain.ToolSpec, fromStart bool) (constrain.Grammar, []string, error) {
	if fromStart {
		g, err := constrain.NamedToolCallsGrammar(tools, func(name string) (string, string) {
			prefix, suffix := deepseek.CallWrap(name)
			return deepseek.CallsBegin + prefix, suffix + deepseek.CallsEnd
		})
		return g, nil, err
	}
	g, err := constrain.NamedToolCallsGrammar(tools, deepseek.CallWrap)
	return g, []string{deepseek.CallBegin}, err
}

// isDeepSeekV3Meta recognizes DeepSeek-V3's template: its tool-call and role markers, and no think block, which
// R1's and V3.1's templates add and this renderer does not write.
func isDeepSeekV3Meta(meta Meta) bool {
	t := meta.ChatTemplate
	return strings.Contains(t, deepseek.CallsBegin) && strings.Contains(t, deepseek.Assistant) &&
		strings.Contains(t, deepseek.OutputsBegin) && !strings.Contains(t, "think>")
}
