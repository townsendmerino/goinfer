package multimodal

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"os"
	"testing"
)

// TestQwenVision_mmprojFeatures loads a real Qwen3.5+ mmproj (GOINFER_QWEN_MMPROJ, a llama.cpp GGUF projector) on the CPU and runs
// one image through it: QwenMergedTokens(grid, MergeSize()) rows come back, every one the same width and none of them NaN.
func TestQwenVision_mmprojFeatures(t *testing.T) {
	path := os.Getenv("GOINFER_QWEN_MMPROJ")
	if path == "" {
		t.Skip("GOINFER_QWEN_MMPROJ is not set")
	}
	v, err := LoadQwenVisionMMProj(path, "")
	if err != nil {
		t.Fatal(err)
	}
	defer v.Close()
	img := image.NewRGBA(image.Rect(0, 0, 320, 240))
	for y := range 240 {
		for x := range 320 {
			img.Set(x, y, color.RGBA{uint8(x), uint8(y), uint8(x ^ y), 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	pixels, grid, err := v.Preprocess(buf.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	n := QwenMergedTokens(grid, v.MergeSize())
	feats, err := v.Features(pixels, grid)
	if err != nil {
		t.Fatal(err)
	}
	if n == 0 || len(feats)%n != 0 {
		t.Fatalf("%d feature floats for %d image tokens (grid %v)", len(feats), n, grid)
	}
	for i, f := range feats {
		if f != f {
			t.Fatalf("feature %d is NaN", i)
		}
	}
	t.Logf("grid %v, merge %d: %d image tokens of %d floats", grid, v.MergeSize(), n, len(feats)/n)
}

// TestQwenVision_missingFile: a path that is not an mmproj is an error that names it, not a panic.
func TestQwenVision_missingFile(t *testing.T) {
	if _, err := LoadQwenVisionMMProj("/nonexistent/mmproj.gguf", ""); err == nil {
		t.Fatal("loaded a tower from a file that does not exist")
	}
}

// SetMaxPixels takes a cap from the family's minimum to its budget, both included, and refuses one outside them, leaving the cap
// as it was; the cap is what Preprocess resizes to.
func TestQwenVision_setMaxPixels(t *testing.T) {
	v := &QwenVision{pp: Qwen35FamilyPreprocessConfig()}
	lo, hi := v.pp.MinPixels, v.pp.MaxPixels
	for _, n := range []int{lo, 1 << 20, hi} {
		if err := v.SetMaxPixels(n); err != nil || v.pp.MaxPixels != n {
			t.Errorf("SetMaxPixels(%d): err %v, cap %d", n, err, v.pp.MaxPixels)
		}
	}
	for _, n := range []int{lo - 1, hi + 1, 0} {
		if err := v.SetMaxPixels(n); err == nil || v.pp.MaxPixels != hi {
			t.Errorf("SetMaxPixels(%d): err %v, cap %d; want an error and the cap left at %d", n, err, v.pp.MaxPixels, hi)
		}
	}
	img := image.NewRGBA(image.Rect(0, 0, 1600, 1200))
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	if err := v.SetMaxPixels(1 << 18); err != nil {
		t.Fatal(err)
	}
	if _, grid, err := v.Preprocess(buf.Bytes()); err != nil {
		t.Fatal(err)
	} else if px := grid[1] * grid[2] * v.pp.PatchSize * v.pp.PatchSize; px > 1<<18 {
		t.Errorf("a 1600x1200 image under a %d-pixel cap became a %v grid, %d pixels", 1<<18, grid, px)
	}
}
