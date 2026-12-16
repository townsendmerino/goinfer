package chat

import (
	"strings"

	"github.com/townsendmerino/goinfer/internal/chat/qwen4"
	"github.com/townsendmerino/goinfer/internal/chat/reasoning"
)

// Qwen4 returns Qwen 4's reference chat encoding (encoding_qwen4.py), defaulting to
// reasoning effort "high".
func Qwen4() *Template { return templateFromEncoding(qwen4Encoding{}) }

type qwen4Encoding struct{}

func (qwen4Encoding) Name() string    { return "qwen4" }
func (qwen4Encoding) Stops() []string { return []string{qwen4.ImEnd} }

func (qwen4Encoding) effectiveEffort(opts EncodingOpts) string {
	switch {
	case opts.Think == ThinkOff:
		return "off"
	case opts.Effort != "":
		if opts.Think == ThinkOn && opts.Effort == "off" {
			return "high"
		}
		return opts.Effort
	default:
		return "high"
	}
}

func (q qwen4Encoding) Render(opts EncodingOpts, system string, turns []Turn, tools []Tool) []Segment {
	return qwen4.Segments(q.effectiveEffort(opts), system, toCoreTurns(turns), toCoreTools(tools))
}

func (qwen4Encoding) ParseTools(out string, tools []Tool) ([]ToolCall, string) {
	calls, lead := qwen4.ParseTools(out, toCoreTools(tools))
	return fromCoreCalls(calls), lead
}

func (qwen4Encoding) ToolCallOpener() (string, bool) { return qwen4.ToolCallO, true }

func (q qwen4Encoding) Reasoning(opts EncodingOpts) *Reasoning {
	on := q.effectiveEffort(opts) != "off"
	return wrapReasoning(&reasoning.Spec{
		OpenText:    qwen4.ThinkO,
		CloseText:   qwen4.ThinkC,
		OpenTok:     qwen4.ThinkO,
		CloseTok:    qwen4.ThinkC,
		DefaultIsOn: true,
		OnOpens:     on,
	})
}

func (q qwen4Encoding) ThinkingPossible(opts EncodingOpts) bool {
	return q.effectiveEffort(opts) != "off"
}

func (q qwen4Encoding) PromptOpensThink(opts EncodingOpts) bool {
	return q.effectiveEffort(opts) != "off"
}

func (qwen4Encoding) NormalizeEffort(effort string) (string, bool) {
	return qwen4.NormalizeEffort(effort)
}

// isQwen4Meta recognizes Qwen 4 on both load paths:
//   - GGUF / compat Jinja: chat_template contains ChatML markers and Qwen 4's reasoning-effort header.
//   - Safetensors (tiktoken.model): tokenizer_config.json declares tokenizer_class "Qwen4Tokenizer".
func isQwen4Meta(meta Meta) bool {
	if t := meta.ChatTemplate; t != "" {
		return strings.Contains(t, "<|im_start|>") && strings.Contains(t, "Reasoning effort is set to ")
	}
	return meta.TokenizerClass == "Qwen4Tokenizer"
}
