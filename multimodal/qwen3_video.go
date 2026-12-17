package multimodal

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
)

// qwen3FamilyVideoPreprocessorJSON is the video_preprocessor_config.json Qwen3-VL-2B and Qwen3.5-0.8B ship, byte for byte
// in its fields; a tower loaded from a GGUF mmproj, which carries none, takes it.
const qwen3FamilyVideoPreprocessorJSON = `{"size": {"longest_edge": 25165824, "shortest_edge": 4096}, "patch_size": 16,
"temporal_patch_size": 2, "merge_size": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}`

// LoadQwen3VideoPreprocessConfig reads dir's video_preprocessor_config.json (Qwen3VLVideoProcessor's, for Qwen3-VL and
// Qwen3.5+), or the family's when dir has none (a GGUF mmproj). Its pixel budget covers the whole clip.
func LoadQwen3VideoPreprocessConfig(dir string) (QwenPreprocessConfig, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "video_preprocessor_config.json"))
	if os.IsNotExist(err) {
		raw, err = []byte(qwen3FamilyVideoPreprocessorJSON), nil
	}
	if err != nil {
		return QwenPreprocessConfig{}, fmt.Errorf("multimodal(qwen3 video): %w", err)
	}
	cfg, err := parseQwen3Preprocess(raw, true)
	if err != nil {
		return QwenPreprocessConfig{}, fmt.Errorf("multimodal(qwen3 video): %w", err)
	}
	return cfg, nil
}

// qwen3VideoResize is transformers' Qwen3-VL video smart_resize: the per-frame size of an n-frame h x w clip whose budget
// counts frames (n rounded to the temporal patch) as well as area. Fewer frames than the temporal patch is an error, as there.
func qwen3VideoResize(n, h, w int, cfg QwenPreprocessConfig) (hb, wb int, err error) {
	tp, factor := cfg.TemporalPatchSize, cfg.PatchSize*cfg.MergeSize
	switch {
	case n < tp:
		return 0, 0, fmt.Errorf("multimodal(qwen3 video): %d frame(s); this family takes at least %d", n, tp)
	case h <= 0 || w <= 0:
		return 0, 0, fmt.Errorf("multimodal(qwen3 video): %dx%d frames are empty", w, h)
	}
	if h < factor || w < factor {
		scale := max(float64(factor)/float64(h), float64(factor)/float64(w))
		h, w = int(float64(h)*scale), int(float64(w)*scale)
	}
	if max(h, w) > qwenMaxAspect*min(h, w) {
		return 0, 0, fmt.Errorf("multimodal(qwen3 video): %dx%d frames have an aspect ratio past %d", w, h, qwenMaxAspect)
	}
	roundTo := func(x, f int) int { return int(math.RoundToEven(float64(x)/float64(f))) * f }
	hb, wb = roundTo(h, factor), roundTo(w, factor)
	tb := roundTo(n, tp)
	area := float64(n) * float64(h) * float64(w)
	switch vol := int64(tb) * int64(hb) * int64(wb); {
	case vol > int64(cfg.MaxPixels):
		beta := math.Sqrt(area / float64(cfg.MaxPixels))
		hb = max(factor, int(math.Floor(float64(h)/beta/float64(factor)))*factor)
		wb = max(factor, int(math.Floor(float64(w)/beta/float64(factor)))*factor)
	case vol < int64(cfg.MinPixels):
		beta := math.Sqrt(float64(cfg.MinPixels) / area)
		hb = int(math.Ceil(float64(h)*beta/float64(factor))) * factor
		wb = int(math.Ceil(float64(w)*beta/float64(factor))) * factor
	}
	return hb, wb, nil
}

// Qwen3VideoPairTimes is Qwen3VLProcessor._calculate_timestamps: frame times (seconds) padded with the last to a
// multiple of the temporal patch, then each group's first and last averaged. One time per <|video_pad|> run.
func Qwen3VideoPairTimes(times []float64, temporalPatch int) []float64 {
	ts := append([]float64(nil), times...)
	for len(ts)%temporalPatch != 0 {
		ts = append(ts, ts[len(ts)-1])
	}
	out := make([]float64, 0, len(ts)/temporalPatch)
	for i := 0; i < len(ts); i += temporalPatch {
		out = append(out, (ts[i]+ts[i+temporalPatch-1])/2)
	}
	return out
}

// Qwen3VideoBlock is a Qwen3-VL / Qwen3.5 video's prompt text as transformers renders it with the shipped chat
// template: the template's own <|vision_start|>…<|vision_end|> around, per frame group, "<t seconds>" (one decimal)
// then <|vision_start|>, perGroup pads and <|vision_end|>. The outer pair is the template's and is kept, as there.
func Qwen3VideoBlock(perGroup int, pairTimes []float64) string {
	var b strings.Builder
	b.WriteString(QwenVisionStart)
	pads := strings.Repeat(QwenVideoPad, perGroup)
	for _, t := range pairTimes {
		fmt.Fprintf(&b, "<%.1f seconds>%s%s%s", t, QwenVisionStart, pads, QwenVisionEnd)
	}
	b.WriteString(QwenVisionEnd)
	return b.String()
}
