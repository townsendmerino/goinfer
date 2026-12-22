package multimodal

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"strings"
	"testing"
)

func TestLlama4Preprocess_singleAndMultiTile(t *testing.T) {
	cfg := Llama4DefaultPreprocess()
	if got := cfg.PatchesPerTile(); got != 144 {
		t.Fatalf("PatchesPerTile = %d, want 144", got)
	}
	// Single tile (200x200 fits in 336x336).
	th, tw := Llama4BestFit(200, 200, 336, 16, false)
	if th != 336 || tw != 336 {
		t.Fatalf("BestFit(200,200) = (%d,%d), want (336,336)", th, tw)
	}
	// Wide image (300x600) fits in 1x2 tiles (336x672).
	th2, tw2 := Llama4BestFit(300, 600, 336, 16, false)
	if th2 != 336 || tw2 != 672 {
		t.Fatalf("BestFit(300,600) = (%d,%d), want (336,672)", th2, tw2)
	}

	makePNG := func(w, h int) []byte {
		img := image.NewNRGBA(image.Rect(0, 0, w, h))
		for y := range h {
			for x := range w {
				img.SetNRGBA(x, y, color.NRGBA{R: uint8(x % 256), G: uint8(y % 256), B: 64, A: 255})
			}
		}
		var buf bytes.Buffer
		if err := png.Encode(&buf, img); err != nil {
			t.Fatal(err)
		}
		return buf.Bytes()
	}

	// Single-tile image.
	lay1, err := Llama4Preprocess(makePNG(200, 200), cfg)
	if err != nil {
		t.Fatal(err)
	}
	if lay1.NumTiles != 1 || lay1.RatioH != 1 || lay1.RatioW != 1 || len(lay1.Pixels) != 3*336*336 {
		t.Fatalf("single-tile layout = %+v (pixels=%d)", lay1, len(lay1.Pixels))
	}
	blk1 := Llama4ImageBlock(lay1.RatioH, lay1.RatioW, lay1.PatchesPerTile)
	if strings.Contains(blk1, Llama4TileXSep) || strings.Count(blk1, Llama4ImageToken) != 144 {
		t.Fatalf("unexpected single-tile block (patches=%d)", strings.Count(blk1, Llama4ImageToken))
	}

	// Multi-tile image (1x2 local + 1 global = 3 tiles).
	lay2, err := Llama4Preprocess(makePNG(600, 300), cfg)
	if err != nil {
		t.Fatal(err)
	}
	if lay2.NumTiles != 3 || lay2.RatioH != 1 || lay2.RatioW != 2 || len(lay2.Pixels) != 3*3*336*336 {
		t.Fatalf("multi-tile layout = %+v (pixels=%d)", lay2, len(lay2.Pixels))
	}
	runs := Llama4RunLens(lay2.RatioH, lay2.RatioW, lay2.PatchesPerTile)
	if len(runs) != 3 || runs[0] != 144 || runs[2] != 144 {
		t.Fatalf("multi-tile runs = %v, want [144 144 144]", runs)
	}
	blk2 := Llama4ImageBlock(lay2.RatioH, lay2.RatioW, lay2.PatchesPerTile)
	if strings.Count(blk2, Llama4TileXSep) != 1 || strings.Count(blk2, Llama4TileYSep) != 1 ||
		strings.Count(blk2, Llama4ImageToken) != 3*144 {
		t.Fatalf("unexpected multi-tile block separators/patches")
	}
}
