package chat

import (
	"errors"
	"fmt"

	"github.com/townsendmerino/goinfer/constrain"
)

// encodingOpts carries the per-request knobs a custom chat encoding reads when
// rendering a prompt or reporting its thinking state.
type encodingOpts struct {
	think  ThinkMode
	effort string
	has    func(string) bool // the vocabulary's tokens (Meta.HasToken); nil treats every marker as one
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
	EffortNames() string // the accepted efforts, for an error message
}

// turnCheckEncoding is an encoding whose reference encoder refuses some conversations outright.
type turnCheckEncoding interface {
	CheckTurns(turns []Turn) error
}

// systemTurnsEncoding is an encoding that renders every system message as its own turn where it
// stands, so callers must not merge or relabel them.
type systemTurnsEncoding interface {
	SystemTurnsInPlace() bool
}

// callGrammarEncoding is an encoding whose tool call is its own markup around a JSON arguments object, not
// ToolCallWrapper's {"name", "arguments"} object. CallsGrammar is the grammar of one call to any of tools: from the
// reply's first byte when fromStart, else from one of triggers, the texts that arm a lazy masker.
type callGrammarEncoding interface {
	CallsGrammar(tools []constrain.ToolSpec, fromStart bool) (g constrain.Grammar, triggers []string, err error)
}

// callTypingEncoding is an encoding whose reply splitter collects each call's parameter values as text, to be typed
// against the offered tools once the turn settles (Template.TypeRoutedCalls).
type callTypingEncoding interface {
	TypeCalls(calls []ToolCall, tools []Tool) []ToolCall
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
	{match: isDeepSeekV3Meta, build: func() chatEncoding { return deepseekEncoding{} }},
	{match: isGLM45Meta, build: func() chatEncoding { return glm45Encoding{} }},
	{match: isLlama4Meta, build: func() chatEncoding { return llama4Encoding{} }},
	{match: isPhi4Meta, build: func() chatEncoding { return phi4Encoding{} }},
	{match: isPhi4MiniMeta, build: func() chatEncoding { return phi4MiniEncoding{} }},
	{match: isMuseGlimmer15Meta, build: func() chatEncoding { return museEncoding{} }},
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
	return encodingOpts{think: t.think, effort: t.effort, has: t.has}
}

// ErrRefused is wrapped by the errors CheckTurns and CheckReasoningEffort return: the request, not
// the server, is at fault.
var ErrRefused = errors.New("chat: the template refuses this request")

// CheckTurns reports a conversation t's reference encoder refuses (Qwen 4: tool-call arguments
// that are not a JSON object or a list of objects). It is nil for every family without one. A
// refused conversation still renders, so the encode path checks before rendering.
func (t *Template) CheckTurns(turns []Turn) error {
	if t == nil || t.enc == nil {
		return nil
	}
	tc, ok := t.enc.(turnCheckEncoding)
	if !ok {
		return nil
	}
	if err := tc.CheckTurns(turns); err != nil {
		return fmt.Errorf("%w: %s: %w", ErrRefused, t.Name(), err)
	}
	return nil
}

// CheckReasoningEffort reports an effort t's family does not take when the family declares a fixed
// set (Qwen 4: xhigh, high, low, off). "" and every other family's input are nil: those families
// ignore an effort they do not know (WithReasoningEffort).
func (t *Template) CheckReasoningEffort(effort string) error {
	if t == nil || t.enc == nil || effort == "" {
		return nil
	}
	ee, ok := t.enc.(effortEncoding)
	if !ok {
		return nil
	}
	if _, ok := ee.NormalizeEffort(effort); !ok {
		return fmt.Errorf("%w: reasoning effort %q: %s takes %s", ErrRefused, effort, t.Name(), ee.EffortNames())
	}
	return nil
}

// SystemTurnsInPlace reports whether t renders each system (or developer) message as its own turn
// where it stands. Callers converting wire messages then pass them as Role "system" turns instead
// of merging the leading ones into the system prompt and turning a later one into a user turn.
func (t *Template) SystemTurnsInPlace() bool {
	if t == nil || t.enc == nil {
		return false
	}
	st, ok := t.enc.(systemTurnsEncoding)
	return ok && st.SystemTurnsInPlace()
}
