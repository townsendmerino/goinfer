package multimodal

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"strings"
	"testing"
)

func TestMuseGlimmerSmartResize_andPreprocess(t *testing.T) {
	// 56x84 with unit=28 -> exact 2x3 merged tokens (4x6 patches).
	th, tw := MuseGlimmerSmartResize(56, 84, 28, 4096)
	if th != 56 || tw != 84 {
		t.Fatalf("smart_resize(56,84) = (%d,%d), want (56,84)", th, tw)
	}
	// Large image capped by maxTokens=16: product of merged units <= 16.
	th2, tw2 := MuseGlimmerSmartResize(1000, 2000, 28, 16)
	if (th2/28)*(tw2/28) > 16 || th2%28 != 0 || tw2%28 != 0 {
		t.Fatalf("smart_resize capped = (%d,%d), violates maxTokens=16 or unit=28", th2, tw2)
	}

	img := image.NewNRGBA(image.Rect(0, 0, 84, 56))
	for y := range 56 {
		for x := range 84 {
			img.SetNRGBA(x, y, color.NRGBA{R: uint8(x * 3), G: uint8(y * 4), B: 128, A: 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	cfg := MuseGlimmerDefaultPreprocess()
	patches, grid, err := MuseGlimmerPreprocess(buf.Bytes(), cfg)
	if err != nil {
		t.Fatal(err)
	}
	if grid != [3]int{1, 4, 6} {
		t.Fatalf("grid = %v, want [1 4 6]", grid)
	}
	wantLen := 4 * 6 * 2 * 3 * 14 * 14
	if len(patches) != wantLen {
		t.Fatalf("patches len = %d, want %d", len(patches), wantLen)
	}
	// Temporal frame 1 must duplicate temporal frame 0 inside each patch.
	frameDim := 3 * 14 * 14
	for i := range frameDim {
		if patches[i] != patches[frameDim+i] {
			t.Fatalf("temporal duplicate mismatch at %d: %v != %v", i, patches[i], patches[frameDim+i])
		}
	}
	block := MuseGlimmerImageBlock(6)
	if !strings.HasPrefix(block, MuseGlimmerImageStart) || !strings.HasSuffix(block, MuseGlimmerImageEnd) ||
		strings.Count(block, MuseGlimmerImageToken) != 6 {
		t.Fatalf("unexpected block %q", block)
	}
}
