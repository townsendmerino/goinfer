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

// Template is the chat template tk's checkpoint declares: chat.Detect over its chat template, with its vocabulary as the
// probe for a bare checkpoint. chat.ErrUnknownTemplate means the caller falls back to a raw completion. On success it
// also sets tk's content markers (tokenizer.SetContentMarkers) from MarkerSources, so content segments match tk's
// non-special added tokens except the template's own markup; call it once per tokenizer, at load.
func Template(tk *tokenizer.Tokenizer) (*chat.Template, error) {
	tm, err := chat.Detect(chat.Meta{ChatTemplate: tk.ChatTemplate(), HasToken: tk.Has})
	if err == nil {
		tk.SetContentMarkers(MarkerSources(tm, tk.ChatTemplate())...)
	}
	return tm, err
}

// MarkerSources is the text a chat template emits as markup, from which the markers kept literal in content are found:
// the special segments of a probe conversation rendered in every thinking mode, with and without tools (each branch a
// renderer has: system, user, assistant reasoning and tool calls, tool results); the reasoning tags, stop strings and
// tool-call opener; the model's own Jinja chat template, jinja; and the image and audio sentinels a multimodal block
// is spliced in with.
func MarkerSources(tm *chat.Template, jinja string) []string {
	src := []string{jinja}
	add := func(segs []chat.Segment) {
		for _, s := range segs {
			if s.Special {
				src = append(src, s.Text)
			}
		}
	}
	call := chat.ToolCall{ID: "call_0", Name: "probe", Arguments: []byte(`{"a":1}`)}
	turns := []chat.Turn{
		{Role: "user", Content: "u"},
		{Role: "assistant", Content: "a", Reasoning: "r", ToolCalls: []chat.ToolCall{call}},
		{Role: "tool", Content: "t", ToolName: "probe", ToolCallID: "call_0"},
		{Role: "assistant", Content: "a", Reasoning: "r"},
		{Role: "user", Content: "u"},
	}
	tools := []chat.Tool{{Name: "probe", Description: "d", Parameters: []byte(`{"type":"object","properties":{"a":{"type":"integer"}}}`)}}
	modes := []*chat.Template{tm}
	if r := tm.Reasoning(); r != nil {
		src = append(src, r.Open(), r.Close(), r.OpenToken(), r.CloseToken())
		for _, m := range []chat.ThinkMode{chat.ThinkTemplate, chat.ThinkOn, chat.ThinkOff} {
			modes = append(modes, tm.WithThinking(m))
		}
	}
	for _, t := range modes {
		add(t.RenderSegments("s", turns))
		add(t.RenderToolsSegments("s", turns, tools))
	}
	src = append(src, tm.Stops().Strings...)
	if opener, ok := tm.ToolCallOpener(); ok {
		src = append(src, opener)
	}
	return append(src, mediaSentinels...)
}

// mediaSentinels are the tokens multimodal blocks are built from.
var mediaSentinels = []string{
	multimodal.ImageSoftToken, multimodal.ImageBlockStart, multimodal.ImageBlockEnd,
	multimodal.Gemma4ImageSoftToken, multimodal.Gemma4ImageBlockStart, multimodal.Gemma4ImageBlockEnd,
	multimodal.Gemma4AudioSoftToken, multimodal.Gemma4AudioBlockStart, multimodal.Gemma4AudioBlockEnd,
	multimodal.QwenImagePad, multimodal.QwenVisionStart, multimodal.QwenVisionEnd,
	multimodal.PixtralImageToken, multimodal.PixtralImageBreak, multimodal.PixtralImageEnd,
	multimodal.GlmOcrImageStart, multimodal.GlmOcrImagePad, multimodal.GlmOcrImageEnd,
	multimodal.Lfm2VLImageToken, multimodal.Lfm2VLImageStart, multimodal.Lfm2VLImageEnd, multimodal.Lfm2VLThumbnail,
	"<|audio_start|>", "<|audio_pad|>", "<|audio_end|>", // Qwen3-ASR's prompt (multimodal.QwenASRPrompt)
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
	return multimodal.SpliceImageBlock(tm.RenderSegments(system, turns), block)
}

// ImagesSegments is ImageSegments for several blocks, in prompt order.
func ImagesSegments(tm *chat.Template, system string, turns []chat.Turn, blocks []string) ([]chat.Segment, error) {
	return multimodal.SpliceImageBlocks(tm.RenderSegments(system, turns), blocks)
}

// Encode is the token IDs of a rendered prompt.
func Encode(tk *tokenizer.Tokenizer, segs []chat.Segment) ([]int, error) {
	return tk.EncodeSegments(segs, false)
}

// EncodePrompt is Encode of Segments.
func EncodePrompt(tk *tokenizer.Tokenizer, tm *chat.Template, system string, turns []chat.Turn, tools []chat.Tool) ([]int, error) {
	return Encode(tk, Segments(tm, system, turns, tools))
}
