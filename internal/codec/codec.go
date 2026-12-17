// Package codec is the conversation codec: the one path from a conversation (system prompt, turns, tool declarations,
// image and audio blocks) to the token IDs a model reads. Its parts are the public packages chat (templates and tool-call
// dialects) and tokenizer; the serving routes and goinfer-chat call this package instead of composing them, so they
// cannot disagree about what a model sees.
//
// Every prompt is encoded with tokenizer.EncodeSegments and no added BOS: the template writes its own BOS marker, and the
// template's control tokens are Special segments while everything a user, a tool or the model wrote is plain text, so a
// marker typed into a message stays text instead of forging a turn.
//
// chat's TestCodecCensus_throughCodec runs the codec census through this package and checks it against the census goldens
// byte for byte.
package codec

import (
	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/multimodal"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// Template is the chat template tk's checkpoint declares, with tk prepared for it: chat.DetectFor. chat.ErrUnknownTemplate
// means the caller falls back to a raw completion. Call it once per tokenizer, at load.
func Template(tk *tokenizer.Tokenizer) (*chat.Template, error) { return chat.DetectFor(tk) }

// TemplateFor is Template under a chat template mode (chat.ResolveTemplate): a flag's choice of native renderer,
// the checkpoint's own Jinja template, a file, or none.
func TemplateFor(tk *tokenizer.Tokenizer, mode string) (*chat.Template, error) {
	return chat.ResolveTemplate(tk, mode)
}

// Segments renders system and turns through tm, with the tool declarations when tools is non-empty.
func Segments(tm *chat.Template, system string, turns []chat.Turn, tools []chat.Tool) []chat.Segment {
	if len(tools) > 0 {
		return tm.RenderToolsSegments(system, turns, tools)
	}
	return tm.RenderSegments(system, turns)
}

// ImageSegments renders a prompt whose last user turn already holds block (an image or audio placeholder) and re-tags the
// block as its own Special segment. It fails, rather than encode the block's sentinels as text, when the rendered prompt
// does not contain it.
func ImageSegments(tm *chat.Template, system string, turns []chat.Turn, block string) ([]chat.Segment, error) {
	if err := tm.CheckTurns(turns); err != nil {
		return nil, err
	}
	return multimodal.SpliceImageBlock(tm.RenderSegments(system, turns), block)
}

// ImagesSegments is ImageSegments for several blocks, in prompt order.
func ImagesSegments(tm *chat.Template, system string, turns []chat.Turn, blocks []string) ([]chat.Segment, error) {
	if err := tm.CheckTurns(turns); err != nil {
		return nil, err
	}
	return multimodal.SpliceImageBlocks(tm.RenderSegments(system, turns), blocks)
}

// Encode is the token IDs of a rendered prompt.
func Encode(tk *tokenizer.Tokenizer, segs []chat.Segment) ([]int, error) {
	return tk.EncodeSegments(segs, false)
}

// EncodePrompt is Encode of Segments, after tm.CheckTurns: a conversation the template refuses is
// an error wrapping chat.ErrRefused.
func EncodePrompt(tk *tokenizer.Tokenizer, tm *chat.Template, system string, turns []chat.Turn, tools []chat.Tool) ([]int, error) {
	if err := tm.CheckTurns(turns); err != nil {
		return nil, err
	}
	return Encode(tk, Segments(tm, system, turns, tools))
}
