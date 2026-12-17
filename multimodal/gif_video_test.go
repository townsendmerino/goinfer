package multimodal

import (
	"bytes"
	"image"
	"image/color"
	"image/gif"
	"testing"
)

var gifPalette = color.Palette{color.RGBA{0, 0, 0, 0}, color.RGBA{255, 0, 0, 255}, color.RGBA{0, 255, 0, 255}, color.RGBA{0, 0, 255, 255}}

// fillGIFFrame is a paletted frame over rect filled with palette index c.
func fillGIFFrame(rect image.Rectangle, c uint8) *image.Paletted {
	p := image.NewPaletted(rect, gifPalette)
	for i := range p.Pix {
		p.Pix[i] = c
	}
	return p
}

func encodeGIF(t *testing.T, g *gif.GIF) []byte {
	t.Helper()
	var b bytes.Buffer
	if err := gif.EncodeAll(&b, g); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func rgbAt(img image.Image, x, y int) [3]uint8 {
	r, g, b, _ := img.At(x, y).RGBA()
	return [3]uint8{uint8(r >> 8), uint8(g >> 8), uint8(b >> 8)}
}

// TestDecodeAnimatedGIF: frames are composited as a viewer shows them (sub-rectangles over what came before, transparent
// pixels letting it through, each disposal method honoured), and each frame starts at the sum of the delays before it.
func TestDecodeAnimatedGIF(t *testing.T) {
	full := image.Rect(0, 0, 8, 8)
	sub := image.Rect(2, 2, 6, 6)
	hole := fillGIFFrame(sub, 3)
	hole.Pix[0] = 0 // (2,2) transparent: the frame below shows through
	g := &gif.GIF{
		Image:    []*image.Paletted{fillGIFFrame(full, 1), fillGIFFrame(sub, 2), hole, fillGIFFrame(sub, 3)},
		Delay:    []int{10, 20, 0, 50},
		Disposal: []byte{gif.DisposalNone, gif.DisposalBackground, gif.DisposalPrevious, gif.DisposalNone},
		Config:   image.Config{Width: 8, Height: 8, ColorModel: gifPalette},
	}
	a, err := DecodeAnimatedGIF(encodeGIF(t, g))
	if err != nil {
		t.Fatal(err)
	}
	if a == nil || len(a.Starts) != 4 {
		t.Fatalf("want 4 frames, got %+v", a)
	}
	frames := a.Composite([]int{0, 1, 2, 3})
	red, green, blue, black := [3]uint8{255, 0, 0}, [3]uint8{0, 255, 0}, [3]uint8{0, 0, 255}, [3]uint8{}
	for _, c := range []struct {
		frame, x, y int
		want        [3]uint8
	}{
		{0, 0, 0, red}, {1, 0, 0, red}, {1, 3, 3, green},
		{2, 3, 3, blue}, {2, 2, 2, black}, // frame 1 was disposed to the background, so its hole shows the cleared canvas
		{3, 0, 0, red}, {3, 2, 2, blue}, // frame 2 restored the canvas before it; frame 3 then fills the square
	} {
		if got := rgbAt(frames[c.frame], c.x, c.y); got != c.want {
			t.Errorf("frame %d at (%d,%d): %v, want %v", c.frame, c.x, c.y, got, c.want)
		}
	}
	// A delay of 0 or 1 hundredths is shown as 10, as browsers do.
	if sub := a.Composite([]int{1, 3}); len(sub) != 2 || rgbAt(sub[0], 3, 3) != green || rgbAt(sub[1], 2, 2) != blue {
		t.Error("compositing a subset gives other frames than compositing all")
	}
	if want := []float64{0, 0.1, 0.3, 0.4}; !floatsNear(a.Starts, want) || !floatsNear([]float64{a.Duration}, []float64{0.9}) {
		t.Errorf("starts %v duration %v, want %v and 0.9", a.Starts, a.Duration, want)
	}

	still := &gif.GIF{Image: []*image.Paletted{fillGIFFrame(full, 1)}, Delay: []int{0}, Config: g.Config}
	if a, err := DecodeAnimatedGIF(encodeGIF(t, still)); err != nil || a != nil {
		t.Errorf("a one-frame GIF: got %v, %v; want nil, nil (it stays an image)", a, err)
	}
	if a, err := DecodeAnimatedGIF([]byte("\x89PNG not a gif")); err != nil || a != nil {
		t.Errorf("not a GIF: got %v, %v; want nil, nil", a, err)
	}
}

// TestAnimatedGIFSample: frames are sampled to a rate by time, as transformers' sample_frames does by index for a
// uniform clip (count = duration × fps, at least minFrames, at most maxFrames and the clip's own count, floored to
// the temporal factor), and the sampled rate is count / duration.
func TestAnimatedGIFSample(t *testing.T) {
	n := 20
	a := &AnimatedGIF{Duration: 2}
	for i := range n { // 10 fps for 2 s
		a.Starts = append(a.Starts, float64(i)/10)
	}
	idx, fps := a.SampleIndices(2, 4, 64, 2)
	if want := []int{0, 5, 10, 15}; !intsEqual(idx, want) || fps != 2 {
		t.Errorf("2 s at 2 fps: %v at %v fps, want %v at 2", idx, fps, want)
	}
	// transformers' indices on the same clip: arange(0, 20, 20/4).int() = 0, 5, 10, 15.
	idx, _ = a.SampleIndices(0.5, 4, 64, 2) // one frame by the rate, raised to the minimum
	if want := []int{0, 5, 10, 15}; !intsEqual(idx, want) {
		t.Errorf("the minimum: %v, want %v", idx, want)
	}
	idx, _ = a.SampleIndices(30, 4, 6, 2) // capped at maxFrames, floored to the factor
	if len(idx) != 6 {
		t.Errorf("the cap: %d frames, want 6", len(idx))
	}
}

func floatsNear(a, b []float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if d := a[i] - b[i]; d > 1e-9 || d < -1e-9 {
			return false
		}
	}
	return true
}

func intsEqual(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
