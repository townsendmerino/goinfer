package chat

// encodingOpts carries the per-request knobs a custom chat encoding reads when
// rendering a prompt or reporting its thinking state.
type encodingOpts struct {
	think  ThinkMode
	effort string
}

// chatEncoding is the narrow core contract for a model-specific chat protocol
// whose prompt rendering is defined by a reference encoder rather than a Jinja
// template. Tool calling, thinking controls, reasoning-effort knobs, and custom
// reply splitters are opt-in via toolEncoding, thinkingEncoding, effortEncoding,
// and replySplitterEncoding.
//
// Adding a new custom-encoded family requires implementing chatEncoding (plus
// whichever optional capability interfaces the protocol supports) and
// registering a detector in customEncodings.
type chatEncoding interface {
	Name() string
	Stops() []string
	Render(opts encodingOpts, system string, turns []Turn, tools []Tool) []Segment
}

type toolEncoding interface {
	ParseTools(out string, tools []Tool) ([]ToolCall, string)
	ToolCallOpener() (string, bool)
}

type thinkingEncoding interface {
	Reasoning(opts encodingOpts) *Reasoning
	ThinkingPossible(opts encodingOpts) bool
	PromptOpensThink(opts encodingOpts) bool
}

type effortEncoding interface {
	NormalizeEffort(effort string) (string, bool)
}

type replySplitterEncoding interface {
	NewReplySplitter(opts encodingOpts, turns []Turn) *ReplySplitter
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
	_, hasTools := enc.(toolEncoding)
	t := &Template{
		templateCore: templateCore{
			name:  enc.Name(),
			stops: enc.Stops(),
		},
		templateTools: templateTools{
			nativeTools:     hasTools,
			nativeByDefault: hasTools,
		},
		enc: enc,
	}
	if te, ok := enc.(thinkingEncoding); ok {
		t.reason = te.Reasoning(t.encOpts())
	}
	return t
}

func (t *Template) encOpts() encodingOpts {
	return encodingOpts{think: t.think, effort: t.effort}
}
