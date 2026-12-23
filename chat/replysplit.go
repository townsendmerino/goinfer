package chat

import (
	"github.com/townsendmerino/goinfer/internal/chat/harmony"
	"github.com/townsendmerino/goinfer/internal/chat/inkling2"
	"github.com/townsendmerino/goinfer/internal/chat/reasoning"
)

// ReplySplitter separates a streamed reply into UTF-8 rune-safe reasoning, raw answer text, and protocol tool calls.
type ReplySplitter struct {
	*reasoning.ReplySplitter
}

// NewReplySplitter returns a stream splitter for replies to prompts rendered by t, or nil when unmanaged.
func (t *Template) NewReplySplitter(turns []Turn) *ReplySplitter {
	if t != nil && t.enc != nil {
		if rse, ok := t.enc.(replySplitterEncoding); ok {
			return rse.NewReplySplitter(t.encOpts(), turns)
		}
	}
	if t != nil && t.name == "harmony" {
		return &ReplySplitter{ReplySplitter: reasoning.NewReplySplitter(harmony.NewSplitter())}
	}
	if t != nil && t.name == "inkling2" {
		if t.inklingOpensText(nil) {
			return &ReplySplitter{ReplySplitter: reasoning.NewReplySplitter(inkling2.NewSplitterInText())}
		}
		return &ReplySplitter{ReplySplitter: reasoning.NewReplySplitter(inkling2.NewSplitter())}
	}
	sp := t.NewReasoningSplitter(turns)
	if sp == nil {
		return nil
	}
	return &ReplySplitter{ReplySplitter: reasoning.NewReplySplitter(sp)}
}

// TypeRoutedCalls types the calls a reply splitter collected against the offered tools, for a family whose splitter
// keeps parameter values as text; every other family's calls come back as they are.
func (t *Template) TypeRoutedCalls(calls []ToolCall, tools []Tool) []ToolCall {
	if t != nil && len(calls) > 0 {
		if ct, ok := t.enc.(callTypingEncoding); ok {
			return ct.TypeCalls(calls, tools)
		}
	}
	return calls
}

// ToolCalls returns structured tool calls collected by a reply splitter that routes them (Harmony, Inkling 2, Muse
// Glimmer); see Template.TypeRoutedCalls.
func (r *ReplySplitter) ToolCalls() []ToolCall {
	if r == nil {
		return nil
	}
	return fromCoreCalls(r.CoreCalls())
}
