package chat

import (
	"encoding/json"
	"fmt"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/multimodal"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestMediaSentinels_areMultimodals holds mediaSentinels to the tokens package multimodal builds its blocks from.
func TestMediaSentinels_areMultimodals(t *testing.T) {
	want := []string{
		multimodal.ImageSoftToken, multimodal.ImageBlockStart, multimodal.ImageBlockEnd,
		multimodal.Gemma4ImageSoftToken, multimodal.Gemma4ImageBlockStart, multimodal.Gemma4ImageBlockEnd,
		multimodal.Gemma4AudioSoftToken, multimodal.Gemma4AudioBlockStart, multimodal.Gemma4AudioBlockEnd,
		multimodal.QwenImagePad, multimodal.QwenVisionStart, multimodal.QwenVisionEnd,
		multimodal.PixtralImageToken, multimodal.PixtralImageBreak, multimodal.PixtralImageEnd,
		multimodal.GlmOcrImageStart, multimodal.GlmOcrImagePad, multimodal.GlmOcrImageEnd,
		multimodal.Lfm2VLImageToken, multimodal.Lfm2VLImageStart, multimodal.Lfm2VLImageEnd, multimodal.Lfm2VLThumbnail,
		"<|audio_start|>", "<|audio_pad|>", "<|audio_end|>", // multimodal.QwenASRPrompt's literals
	}
	if got, w := slices.Compact(slices.Sorted(slices.Values(mediaSentinels))), slices.Compact(slices.Sorted(slices.Values(want))); !slices.Equal(got, w) {
		t.Errorf("mediaSentinels %q\nmultimodal's  %q", got, w)
	}
}

// TestMarkerSources_everyFamily renders the probe conversation through every family, in every thinking mode it has,
// and checks each yields its stop strings among the sources.
func TestMarkerSources_everyFamily(t *testing.T) {
	for _, tm := range []*Template{Gemma3(), Gemma4(), Harmony(), ChatML(), Phi3(), Phi3Orig(), GlmOCR(), Mellum2(), Llama3(),
		Mistral(), Ministral(), NemotronH(), Flint(), Inkling2()} {
		src := tm.markerSources("")
		for _, s := range tm.Stops().Strings {
			if !slices.Contains(src, s) {
				t.Errorf("%s: stop %q not among the marker sources", tm.Name(), s)
			}
		}
	}
}

// TestDetectFor_preparesTheTokenizer: DetectFor returns the template Detect finds for the tokenizer and leaves the
// tokenizer prepared for it, as PrepareTokenizer on a named template does: a non-special added token in user text is
// its single id, the template's image marker stays literal.
func TestDetectFor_preparesTheTokenizer(t *testing.T) {
	load := func() *tokenizer.Tokenizer {
		vocab := map[string]int{"<unk>": 0, "<s>": 1, "</s>": 2}
		for b := range 256 {
			vocab[fmt.Sprintf("<0x%02X>", b)] = len(vocab)
		}
		for _, r := range "▁abcdefghijklmnopqrstuvwxyz<>/_" {
			if _, ok := vocab[string(r)]; !ok {
				vocab[string(r)] = len(vocab)
			}
		}
		vocab["ab"] = len(vocab)
		added := []map[string]any{{"id": 0, "content": "<unk>", "special": true}, {"id": 1, "content": "<s>", "special": true},
			{"id": 2, "content": "</s>", "special": true}}
		for _, a := range []struct {
			s       string
			special bool
		}{{"<start_of_turn>", true}, {"<end_of_turn>", true}, {"<bos>", true}, {"<eos>", true}, {"<b>", false}, {"<start_of_image>", false}} {
			vocab[a.s] = len(vocab)
			added = append(added, map[string]any{"id": vocab[a.s], "content": a.s, "special": a.special})
		}
		raw, err := json.Marshal(map[string]any{
			"added_tokens": added,
			"normalizer":   map[string]any{"type": "Replace", "pattern": map[string]string{"String": " "}, "content": "▁"},
			"decoder":      map[string]any{"type": "Sequence", "decoders": []any{}},
			"model": map[string]any{"type": "BPE", "unk_token": "<unk>", "byte_fallback": true, "vocab": vocab,
				"merges": [][2]string{{"a", "b"}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		tk, err := tokenizer.LoadJSONBytes(raw)
		if err != nil {
			t.Fatal(err)
		}
		return tk
	}
	detected := load()
	tm, err := DetectFor(detected)
	if err != nil || tm.Name() != "gemma3" {
		t.Fatalf("DetectFor: %v, %v", tm, err)
	}
	named := load()
	Gemma3().PrepareTokenizer(named)
	turns := []Turn{{Role: "user", Content: "x <b> y <start_of_image>"}}
	for name, tk := range map[string]*tokenizer.Tokenizer{"DetectFor": detected, "PrepareTokenizer": named} {
		ids, err := tk.EncodeSegments(tm.RenderSegments("", turns), false)
		if err != nil {
			t.Fatal(err)
		}
		b, _ := tk.TokenID("<b>")
		img, _ := tk.TokenID("<start_of_image>")
		if !slices.Contains(ids, b) || slices.Contains(ids, img) {
			t.Errorf("%s: ids %v: want <b> (%d) as one id and no <start_of_image> (%d)", name, ids, b, img)
		}
	}
}
