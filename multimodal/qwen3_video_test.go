package multimodal

import (
	"encoding/json"
	"math"
	"testing"
)

// TestQwen3VideoPreprocess_againstHF is G-S15a for Qwen3-VL and Qwen3.5: QwenVideoPreprocess with the family's video
// config on synthesised frames against transformers' Qwen3VLVideoProcessor (Qwen3-VL-2B's video_preprocessor_config.json,
// which Qwen3.5-0.8B ships too), and the prompt block against what Qwen3VLProcessor renders with its chat template
// (scripts/s15_video_hf_reference.py qwen3). The bar, as registered: timestamps and grids equal, every pixel within one
// 8-bit level. The cases: an odd count (padded), a resize at 3 fps, frames under the patch factor (scaled up), a wide clip.
func TestQwen3VideoPreprocess_againstHF(t *testing.T) {
	raw, err := readGolden("../testdata/qwen3vl_video_preprocess_golden.json.gz")
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		Cases []struct {
			Name                  string
			Frames, Height, Width int
			FPS                   float64
			Grid                  [3]int
			PairTimes             []float64 `json:"pair_times"`
			Block                 string
			PixelValues           string `json:"pixel_values"`
		}
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	cfg, err := parseQwen3Preprocess([]byte(qwen3FamilyVideoPreprocessorJSON), true)
	if err != nil {
		t.Fatal(err)
	}
	level := 1 / 255.0 / float64(cfg.Std[0])
	for _, c := range g.Cases {
		pv, grid, err := QwenVideoPreprocess(synthVideoPNGs(t, c.Frames, c.Height, c.Width), cfg)
		if err != nil {
			t.Fatalf("%s: %v", c.Name, err)
		}
		if grid != c.Grid {
			t.Fatalf("%s: grid %v, want %v", c.Name, grid, c.Grid)
		}
		times := make([]float64, c.Frames)
		for i := range times {
			times[i] = float64(i) / c.FPS
		}
		pair := Qwen3VideoPairTimes(times, cfg.TemporalPatchSize)
		if len(pair) != len(c.PairTimes) {
			t.Fatalf("%s: %d group times, want %d", c.Name, len(pair), len(c.PairTimes))
		}
		for i := range pair {
			if pair[i] != c.PairTimes[i] {
				t.Errorf("%s: group %d at %v s, want %v", c.Name, i, pair[i], c.PairTimes[i])
			}
		}
		if block := Qwen3VideoBlock(QwenMergedTokens([3]int{1, grid[1], grid[2]}, cfg.MergeSize), pair); block != c.Block {
			t.Errorf("%s: block\n %q\nwant\n %q", c.Name, block, c.Block)
		}
		want := decodeF32(t, c.PixelValues)
		if len(pv) != len(want) {
			t.Fatalf("%s: %d pixel values, want %d", c.Name, len(pv), len(want))
		}
		worst := 0.0
		for i := range pv {
			worst = math.Max(worst, math.Abs(float64(pv[i]-want[i])))
		}
		t.Logf("%s: %d frames %dx%d at %g fps -> grid %v, times %v, max |diff| %.4g (one level %.4g)", c.Name, c.Frames, c.Width, c.Height, c.FPS, grid, pair, worst, level)
		if worst > level+1e-5 {
			t.Errorf("%s: max |diff| %.4g is past one 8-bit level (%.4g)", c.Name, worst, level)
		}
	}
}

// TestQwen3VideoPreprocess_bounds: one frame is refused (transformers raises below the temporal patch), and the clip
// budget is the video config's, past the image limit.
func TestQwen3VideoPreprocess_bounds(t *testing.T) {
	cfg, err := parseQwen3Preprocess([]byte(qwen3FamilyVideoPreprocessorJSON), true)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.MaxPixels <= qwenMaxPixelBudget {
		t.Fatalf("the video budget %d is not past the image limit %d: this test no longer checks the clip cap", cfg.MaxPixels, qwenMaxPixelBudget)
	}
	if _, _, err := QwenVideoPreprocess(synthVideoPNGs(t, 1, 32, 32), cfg); err == nil {
		t.Error("one frame: want an error")
	}
	if _, err := ParseQwen3PreprocessConfig([]byte(qwen3FamilyVideoPreprocessorJSON)); err == nil {
		t.Error("the video budget read as an image config: want the image limit's refusal")
	}
}
