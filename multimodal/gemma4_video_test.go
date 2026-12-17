package multimodal

import (
	"encoding/base64"
	"encoding/json"
	"math"
	"strings"
	"testing"
)

// TestGemma4VideoPreprocess_againstHF is G-S15a for Gemma 4: three synthesised clips through Gemma4VideoPreprocess
// against transformers' Gemma4VideoProcessor (do_sample_frames=False, max_soft_tokens 70), each frame's patches
// within one 8-bit level and its positions equal, and the prompt block equal to Gemma4Processor's expansion; then the
// timestamp format over minute and hour boundaries.
func TestGemma4VideoPreprocess_againstHF(t *testing.T) {
	raw, err := readGolden("../testdata/gemma4_video_preprocess_golden.json.gz")
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		Cases []struct {
			Name         string
			Frames, H, W int
			FPS          float64
			Levels       []string
			Positions    [][][2]int
			Block        string
		}
		Stamps struct {
			Times []float64
			Soft  int
			Block string
		}
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	for _, c := range g.Cases {
		v, err := Gemma4VideoPreprocess(synthVideoPNGs(t, c.Frames, c.H, c.W))
		if err != nil {
			t.Fatalf("%s: %v", c.Name, err)
		}
		if len(v.Patches) != c.Frames {
			t.Fatalf("%s: %d frames, want %d", c.Name, len(v.Patches), c.Frames)
		}
		worst := 0.0
		for f := range c.Frames {
			lv, err := base64.StdEncoding.DecodeString(c.Levels[f])
			if err != nil {
				t.Fatal(err)
			}
			if len(v.Patches[f]) != len(lv) || len(v.Positions[f]) != len(c.Positions[f]) {
				t.Fatalf("%s frame %d: %d values and %d positions, want %d and %d", c.Name, f, len(v.Patches[f]), len(v.Positions[f]), len(lv), len(c.Positions[f]))
			}
			for i := range lv {
				worst = math.Max(worst, math.Abs(float64(v.Patches[f][i])-float64(lv[i])/255))
			}
			for i := range c.Positions[f] {
				if v.Positions[f][i] != c.Positions[f][i] {
					t.Fatalf("%s frame %d: position %d is %v, want %v", c.Name, f, i, v.Positions[f][i], c.Positions[f][i])
				}
			}
		}
		times := make([]float64, c.Frames)
		for i := range times {
			times[i] = float64(i) / c.FPS
		}
		t.Logf("%s: %d frames %dx%d at %v fps -> %d soft tokens a frame, max |diff| %.3g (one level %.3g)", c.Name, c.Frames, c.W, c.H, c.FPS, v.Soft, worst, 1/255.0)
		if worst > 1/255.0+1e-6 {
			t.Errorf("%s: max |diff| %.4g past one 8-bit level", c.Name, worst)
		}
		if block := Gemma4VideoBlock(v.Soft, times); block != c.Block {
			t.Errorf("%s: block\n %q\nwant\n %q", c.Name, block, c.Block)
		}
	}
	if block := Gemma4VideoBlock(g.Stamps.Soft, g.Stamps.Times); block != g.Stamps.Block {
		t.Errorf("timestamps: block\n %q\nwant\n %q", block, g.Stamps.Block)
	}
}

// TestGemma4VideoPreprocess_bounds: the frame limits VideoFrameHeaders shares across families hold here too.
func TestGemma4VideoPreprocess_bounds(t *testing.T) {
	two := synthVideoPNGs(t, 2, 30, 40)
	if _, err := Gemma4VideoPreprocess(append(two, synthVideoPNGs(t, 1, 32, 40)...)); err == nil || !strings.Contains(err.Error(), "share one size") {
		t.Errorf("mixed sizes: %v", err)
	}
	many := make([][]byte, MaxVideoFrames+1)
	for i := range many {
		many[i] = two[0]
	}
	if _, err := Gemma4VideoPreprocess(many); err == nil || !strings.Contains(err.Error(), "at most") {
		t.Errorf("%d frames: %v", len(many), err)
	}
}
