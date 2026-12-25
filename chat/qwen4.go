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

func (q qwen4Encoding) Name() string    { return "qwen4" }
func (q qwen4Encoding) Stops() []string { return []string{qwen4.ImEnd} }

// effectiveEffort resolves ThinkMode and Effort into Qwen 4's reasoning effort ("xhigh", "high",
// "low", "off"). Conflict policy: explicit ThinkOff overrides any Effort to "off", and explicit
// ThinkOn overrides Effort "off" back to the default "high" (rather than returning an error, since
// Template.WithThinking / WithReasoningEffort are chainable value modifiers).
func (q qwen4Encoding) effectiveEffort(opts encodingOpts) string {
	switch {
	case opts.think == ThinkOff:
		return "off"
	case opts.effort != "":
		if opts.think == ThinkOn && opts.effort == "off" {
			return "high"
		}
		return opts.effort
	default:
		return "high"
	}
}

func (q qwen4Encoding) Render(opts encodingOpts, system string, turns []Turn, tools []Tool) []Segment {
	return qwen4.Segments(q.effectiveEffort(opts), system, toCoreTurns(turns), toCoreTools(tools))
}

func (q qwen4Encoding) ParseTools(out string, tools []Tool) ([]ToolCall, string) {
	calls, lead := qwen4.ParseTools(out, toCoreTools(tools))
	return fromCoreCalls(calls), lead
}

func (q qwen4Encoding) ToolCallOpener() (string, bool) { return qwen4.ToolCallOpen, true }

func (q qwen4Encoding) Reasoning(opts encodingOpts) *Reasoning {
	on := q.effectiveEffort(opts) != "off"
	return wrapReasoning(&reasoning.Spec{
		OpenText:    qwen4.ThinkOpen,
		CloseText:   qwen4.ThinkClose,
		OpenTok:     qwen4.ThinkOpen,
		CloseTok:    qwen4.ThinkClose,
		DefaultIsOn: true,
		OnOpens:     on,
	})
}

func (q qwen4Encoding) ThinkingPossible(opts encodingOpts) bool {
	return q.effectiveEffort(opts) != "off"
}

func (q qwen4Encoding) PromptOpensThink(opts encodingOpts) bool {
	return q.effectiveEffort(opts) != "off"
}

func (q qwen4Encoding) NormalizeEffort(effort string) (string, bool) {
	return qwen4.NormalizeEffort(effort)
}

func (q qwen4Encoding) EffortNames() string { return "xhigh, high, low or off" }

func (q qwen4Encoding) CheckTurns(turns []Turn) error { return qwen4.CheckTurns(toCoreTurns(turns)) }

func (q qwen4Encoding) SystemTurnsInPlace() bool { return true }

// isQwen4Meta recognizes Qwen 4 on both load paths:
//   - Safetensors (tiktoken.model): tokenizer_config.json declares tokenizer_class "Qwen4Tokenizer".
//   - GGUF / compat Jinja: chat_template contains ChatML markers and Qwen 4's reasoning-effort header, whose effort is
//     a variable. Qwen3.8's template has the same words with the effort spelled out ("... set to xhigh. Please think")
//     and is plain ChatML, so the phrase alone does not identify Qwen 4.
func isQwen4Meta(meta Meta) bool {
	if meta.TokenizerClass == "Qwen4Tokenizer" {
		return true
	}
	return strings.Contains(meta.ChatTemplate, "<|im_start|>") &&
		strings.Contains(meta.ChatTemplate, "'Reasoning effort is set to ' + effort")
}
