package chat

import "github.com/townsendmerino/goinfer/tokenizer"

// DetectFor is Detect over tk's own chat template, with tk.Has as the vocabulary probe, then t.PrepareTokenizer(tk).
// It is how a caller holding a tokenizer gets the template that tokenizes a prompt as goinfer's server does.
func DetectFor(tk *tokenizer.Tokenizer) (*Template, error) {
	t, err := Detect(Meta{ChatTemplate: tk.ChatTemplate(), HasToken: tk.Has, TokenizerClass: tk.TokenizerClass()})
	if err != nil {
		return nil, err
	}
	t.PrepareTokenizer(tk)
	return t, nil
}

// PrepareTokenizer sets tk's content markers (tokenizer.SetContentMarkers) from the markup t emits, so
// tk.EncodeSegments(t.RenderSegments(...)) gives the server's ids: user text matches tk's non-special added tokens, and
// t's own markers stay literal in it. Call once per tokenizer, before it is shared between goroutines.
func (t *Template) PrepareTokenizer(tk *tokenizer.Tokenizer) {
	tk.SetContentMarkers(t.markerSources(tk.ChatTemplate())...)
}

// markerSources is the text t emits as markup, from which the markers kept literal in content are found: the special
// segments of a probe conversation rendered in every thinking mode, with and without tools (each branch a renderer has:
// system, user, assistant reasoning and tool calls, tool results); the reasoning tags, stop strings and tool-call
// opener; the model's own Jinja chat template, jinja; and the image and audio sentinels a multimodal block is spliced
// in with.
func (t *Template) markerSources(jinja string) []string {
	src := []string{jinja}
	add := func(segs []Segment) {
		for _, s := range segs {
			if s.Special {
				src = append(src, s.Text)
			}
		}
	}
	call := ToolCall{ID: "call_0", Name: "probe", Arguments: []byte(`{"a":1}`)}
	turns := []Turn{
		{Role: "user", Content: "u"},
		{Role: "assistant", Content: "a", Reasoning: "r", ToolCalls: []ToolCall{call}},
		{Role: "tool", Content: "t", ToolName: "probe", ToolCallID: "call_0"},
		{Role: "assistant", Content: "a", Reasoning: "r"},
		{Role: "user", Content: "u"},
	}
	tools := []Tool{{Name: "probe", Description: "d", Parameters: []byte(`{"type":"object","properties":{"a":{"type":"integer"}}}`)}}
	modes := []*Template{t}
	if r := t.Reasoning(); r != nil {
		src = append(src, r.Open(), r.Close(), r.OpenToken(), r.CloseToken())
		for _, m := range []ThinkMode{ThinkTemplate, ThinkOn, ThinkOff} {
			modes = append(modes, t.WithThinking(m))
		}
	}
	for _, m := range modes {
		add(m.RenderSegments("s", turns))
		add(m.RenderToolsSegments("s", turns, tools))
	}
	src = append(src, t.Stops().Strings...)
	if opener, ok := t.ToolCallOpener(); ok {
		src = append(src, opener)
	}
	return append(src, mediaSentinels...)
}

// mediaSentinels are the tokens package multimodal builds image and audio blocks from (its exported sentinel constants
// and Qwen3-ASR's prompt tokens), kept here so chat need not import it; TestMediaSentinels_areMultimodals holds the two
// lists equal.
var mediaSentinels = []string{
	"<image_soft_token>", "<start_of_image>", "<end_of_image>",
	"<|image|>", "<|image>", "<image|>",
	"<|audio|>", "<|audio>", "<audio|>",
	"<|image_pad|>", "<|vision_start|>", "<|vision_end|>",
	"[IMG]", "[IMG_BREAK]", "[IMG_END]",
	"<|begin_of_image|>", "<|image|>", "<|end_of_image|>",
	"<image>", "<|image_start|>", "<|image_end|>", "<|img_thumbnail|>",
	"<|audio_start|>", "<|audio_pad|>", "<|audio_end|>",
}
