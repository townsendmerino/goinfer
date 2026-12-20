package chat

import (
	"strings"

	"github.com/townsendmerino/goinfer/internal/chat/muse"
	"github.com/townsendmerino/goinfer/internal/chat/reasoning"
)

// MuseGlimmer returns Muse Glimmer 1.5's chat template, rendered natively, at its default reasoning effort (xhigh).
func MuseGlimmer() *Template { return templateFromEncoding(museEncoding{}) }

type museEncoding struct{}

func (museEncoding) Name() string    { return "muse_glimmer" }
func (museEncoding) Stops() []string { return []string{muse.EOT, muse.EndOfText} }

func (museEncoding) Render(opts encodingOpts, system string, turns []Turn, tools []Tool) []Segment {
	return muse.Segments(opts.has, timeNow(), opts.effort, system, toCoreTurns(turns), toCoreTools(tools))
}

func (museEncoding) ParseTools(out string, tools []Tool) ([]ToolCall, string) {
	calls, lead := muse.ParseTools(out, toCoreTools(tools))
	return fromCoreCalls(calls), lead
}

func (museEncoding) ToolCallOpener() (string, bool) { return "", false }

func (museEncoding) NewReplySplitter(encodingOpts, []Turn) *ReplySplitter {
	return &ReplySplitter{ReplySplitter: reasoning.NewReplySplitter(muse.NewSplitter())}
}

func (museEncoding) TypeCalls(calls []ToolCall, tools []Tool) []ToolCall {
	return fromCoreCalls(muse.TypeCalls(toCoreCalls(calls), toCoreTools(tools)))
}

func (museEncoding) NormalizeEffort(effort string) (string, bool) {
	return muse.NormalizeEffort(effort)
}
func (museEncoding) EffortNames() string { return "low, medium, high or xhigh" }

func (museEncoding) CheckTurns(turns []Turn) error { return muse.CheckTurns(toCoreTurns(turns)) }

func (museEncoding) SystemTurnsInPlace() bool { return true }

// isMuseGlimmer15Meta recognizes the 1.5 template by its ATEM call form and its system preamble. 1.0's template shares
// the call form and not the preamble.
func isMuseGlimmer15Meta(meta Meta) bool {
	t := meta.ChatTemplate
	return strings.Contains(t, "<atem:function_calls>") && strings.Contains(t, "trained by Meta Superintelligence Labs")
}
