package multimodal

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"math"
	"testing"
)

// synthVideoFrame is frame f of the synthetic clip scripts/s15_video_hf_reference.py writes as synth_frame: a diagonal
// ramp drifting with f and a bright 12x12 square moving right. Both sides compute it in integers, so the frames match.
func synthVideoFrame(f, h, w int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	x0, y0 := (4+f*9)%max(1, w-12), h/3
	for y := range h {
		for x := range w {
			var px [3]uint8
			for c := range 3 {
				v := (x*5 + y*3 + f*17 + c*70) % 256
				if x >= x0 && x < x0+12 && y >= y0 && y < y0+12 {
					v = 255 - 60*c
				}
				px[c] = uint8(v)
			}
			img.SetRGBA(x, y, color.RGBA{px[0], px[1], px[2], 255})
		}
	}
	return img
}

func synthVideoPNGs(t *testing.T, n, h, w int) [][]byte {
	t.Helper()
	out := make([][]byte, n)
	for f := range n {
		var b bytes.Buffer
		if err := png.Encode(&b, synthVideoFrame(f, h, w)); err != nil {
			t.Fatal(err)
		}
		out[f] = b.Bytes()
	}
	return out
}

func decodeF32(t *testing.T, s string) []float32 {
	t.Helper()
	raw, err := base64.StdEncoding.DecodeString(s)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float32, len(raw)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return out
}

// TestQwenVideoPreprocess_againstHF is G-S15a for Qwen2.5-VL: QwenVideoPreprocess on synthesised frames against
// transformers' Qwen2VLVideoProcessor with the 3B checkpoint's processor config (scripts/s15_video_hf_reference.py).
// The bar, as registered: the grid equal and every pixel value within one 8-bit level (1/255 over the channel's std).
// The cases cover an odd frame count (padded with the last frame), a grid-aligned clip (no resize) and two resized ones.
func TestQwenVideoPreprocess_againstHF(t *testing.T) {
	raw, err := readGolden("../testdata/qwen25vl_video_preprocess_golden.json.gz")
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		Cases []struct {
			Name                  string
			Frames, Height, Width int
			Grid                  [3]int
			PixelValues           string `json:"pixel_values"`
		}
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	cfg := QwenDefaultPreprocess() // equal to the 3B's preprocessor_config.json
	level := 1 / 255.0 / float64(min(cfg.Std[0], cfg.Std[1], cfg.Std[2]))
	for _, c := range g.Cases {
		pv, grid, err := QwenVideoPreprocess(synthVideoPNGs(t, c.Frames, c.Height, c.Width), cfg)
		if err != nil {
			t.Fatalf("%s: %v", c.Name, err)
		}
		if grid != c.Grid {
			t.Fatalf("%s: grid %v, want %v", c.Name, grid, c.Grid)
		}
		want := decodeF32(t, c.PixelValues)
		if len(pv) != len(want) {
			t.Fatalf("%s: %d pixel values, want %d", c.Name, len(pv), len(want))
		}
		worst := 0.0
		for i := range pv {
			worst = math.Max(worst, math.Abs(float64(pv[i]-want[i])))
		}
		t.Logf("%s: %d frames %dx%d -> grid %v, max |diff| %.4g (one level %.4g)", c.Name, c.Frames, c.Width, c.Height, grid, worst, level)
		if worst > level+1e-5 {
			t.Errorf("%s: max |diff| %.4g is past one 8-bit level (%.4g)", c.Name, worst, level)
		}
	}
}

// TestQwenVideoPreprocess_bounds: the limits are refused from the frame headers, before any pixel is decoded.
func TestQwenVideoPreprocess_bounds(t *testing.T) {
	cfg := QwenDefaultPreprocess()
	if _, _, err := QwenVideoPreprocess(nil, cfg); err == nil {
		t.Error("no frames: want an error")
	}
	frames := synthVideoPNGs(t, 2, 56, 56)
	if _, _, err := QwenVideoPreprocess(append(frames, synthVideoPNGs(t, 1, 56, 84)...), cfg); err == nil {
		t.Error("frames of two sizes: want an error")
	}
	many := make([][]byte, MaxVideoFrames+1)
	for i := range many {
		many[i] = frames[0]
	}
	if _, _, err := QwenVideoPreprocess(many, cfg); err == nil {
		t.Errorf("%d frames: want an error", len(many))
	}
	if _, _, err := QwenVideoPreprocess([][]byte{[]byte("not an image")}, cfg); err == nil {
		t.Error("an undecodable frame: want an error")
	}
}
