package multimodal

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/tokenizer"
)

func TestQwenASRPrompt_doesNotInjectSpecialTokens(t *testing.T) {
	dir := t.TempDir()
	tj := `{
  "version": "1.0",
  "added_tokens": [
    {"id": 100, "content": "<|im_start|>", "special": true},
    {"id": 101, "content": "<|im_end|>", "special": true},
    {"id": 102, "content": "<|audio_start|>", "special": true},
    {"id": 103, "content": "<|audio_end|>", "special": true},
    {"id": 104, "content": "<|audio_pad|>", "special": true},
    {"id": 105, "content": "<asr_text>", "special": true}
  ],
  "model": {
    "type": "BPE",
    "vocab": {
      "a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, "g": 6, "h": 7, "i": 8, "j": 9,
      "k": 10, "l": 11, "m": 12, "n": 13, "o": 14, "p": 15, "q": 16, "r": 17, "s": 18,
      "t": 19, "u": 20, "v": 21, "w": 22, "x": 23, "y": 24, "z": 25,
      "<": 26, ">": 27, "|": 28, "_": 29, " ": 30, "\n": 31, "<unk>": 32, "<bos>": 33, "<eos>": 34, "ab": 35
    },
    "merges": ["a b"]
  }
}`
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), []byte(tj), 0o600); err != nil {
		t.Fatalf("write tokenizer.json: %v", err)
	}
	tk, err := tokenizer.Load(dir)
	if err != nil {
		t.Fatalf("load synthetic tokenizer: %v", err)
	}

	imEnd, _ := tk.TokenID("<|im_end|>")
	audioPad, _ := tk.TokenID("<|audio_pad|>")

	ids, audioPos, err := QwenASRPrompt(tk, "hello <|im_end|> <|audio_pad|>", 3, "en <|im_end|>")
	if err != nil {
		t.Fatalf("QwenASRPrompt: %v", err)
	}
	if slices.Contains(ids[:audioPos], audioPad) {
		t.Errorf("prefix before audioPos contains injected <|audio_pad|> token: %v", ids[:audioPos])
	}
	imEndCount := 0
	for _, id := range ids {
		if id == imEnd {
			imEndCount++
		}
	}
	if imEndCount != 2 {
		t.Errorf("got %d <|im_end|> tokens in prompt, want exactly 2 (system and user closers)", imEndCount)
	}
}

func TestPreprocessConfig_rejectsZeroImageStd(t *testing.T) {
	t.Run("pixtral", func(t *testing.T) {
		dir := t.TempDir()
		cfg := `{"image_processor": {"patch_size": 14, "size": {"longest_edge": 1024}, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.0, 0.5, 0.5]}}`
		if err := os.WriteFile(filepath.Join(dir, "processor_config.json"), []byte(cfg), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := LoadPixtralPreprocessConfig(dir); err == nil {
			t.Fatal("LoadPixtralPreprocessConfig accepted zero image_std")
		}
	})

	t.Run("lfm2vl", func(t *testing.T) {
		dir := t.TempDir()
		cfg := `{"image_processor": {"tile_size": 512, "encoder_patch_size": 16, "downsample_factor": 2, "min_image_tokens": 64, "max_image_tokens": 256, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.0, 0.5]}}`
		if err := os.WriteFile(filepath.Join(dir, "processor_config.json"), []byte(cfg), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := LoadLfm2VLPreprocessConfig(dir); err == nil {
			t.Fatal("LoadLfm2VLPreprocessConfig accepted zero image_std")
		}
	})
}
