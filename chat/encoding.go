package chat

// EncodingOpts carries the per-request knobs a custom chat encoding reads when
// rendering a prompt or reporting its thinking state.
type EncodingOpts struct {
	Think  ThinkMode
	Effort string
}

// chatEncoding is the contract for a model-specific chat protocol whose prompt
// rendering, thinking controls, tool syntax, and response parsing are defined
// by a reference encoder rather than a Jinja template.
//
// Adding a new custom-encoded family requires implementing chatEncoding (backed
// by internal/chat/<family>) and registering a detector in customEncodings;
// Template dispatches rendering, reasoning, tool calling, and detection through
// this interface without per-family switches.
type chatEncoding interface {
	Name() string
	Stops() []string
	Render(opts EncodingOpts, system string, turns []Turn, tools []Tool) []Segment
	ParseTools(out string, tools []Tool) ([]ToolCall, string)
	ToolCallOpener() (string, bool)
	Reasoning(opts EncodingOpts) *Reasoning
	ThinkingPossible(opts EncodingOpts) bool
	PromptOpensThink(opts EncodingOpts) bool
	NormalizeEffort(effort string) (string, bool)
}

type encodingDetector struct {
	match func(Meta) bool
	build func() chatEncoding
}

// customEncodings lists model-specific chat protocols checked by Detect before
// generic Jinja/vocab fallbacks. Order matters when a more specific fingerprint
// shares control tokens (such as <|im_start|>) with a generic family.
var customEncodings = []encodingDetector{
	{match: isQwen4Meta, build: func() chatEncoding { return qwen4Encoding{} }},
}

func detectCustomEncoding(meta Meta) *Template {
	for _, d := range customEncodings {
		if d.match(meta) {
			return templateFromEncoding(d.build())
		}
	}
	return nil
}

func templateFromEncoding(enc chatEncoding) *Template {
	t := &Template{
		templateCore: templateCore{
			name:  enc.Name(),
			stops: enc.Stops(),
		},
		templateTools: templateTools{
			nativeTools:     true,
			nativeByDefault: true,
		},
		enc: enc,
	}
	t.reason = enc.Reasoning(t.encOpts())
	return t
}

func (t *Template) encOpts() EncodingOpts {
	return EncodingOpts{Think: t.think, Effort: t.effort}
}
