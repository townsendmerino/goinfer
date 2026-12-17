package multimodal

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"image"
	"image/draw"
	"image/gif"
	"math"
)

// Limits on an animated GIF taken as video, checked by scanning its blocks before any frame is decompressed: the frame
// count and the frames' total area bound what gif.DecodeAll allocates (one byte a pixel), and the canvas bounds the
// composited frames kept after sampling (four bytes a pixel each, at most MaxVideoFrames of them).
const (
	maxGIFFrames     = 1024
	maxGIFFrameArea  = 1 << 26
	maxGIFCanvasArea = 1 << 26 / MaxVideoFrames
)

// AnimatedGIF is a decoded animated GIF: its frames, the time each starts at in seconds, and the whole loop's length.
// Composite renders chosen frames as a viewer shows them.
type AnimatedGIF struct {
	Starts   []float64
	Duration float64
	g        *gif.GIF
}

// DecodeAnimatedGIF decodes data as an animated GIF. It returns nil and no error when data is not a GIF or has a single
// frame (an image, as before), and an error when the GIF is malformed or past the limits.
func DecodeAnimatedGIF(data []byte) (*AnimatedGIF, error) {
	if !bytes.HasPrefix(data, []byte("GIF8")) {
		return nil, nil
	}
	n, err := scanGIF(data)
	if err != nil || n < 2 {
		return nil, err
	}
	g, err := gif.DecodeAll(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("multimodal(gif): %w", err)
	}
	if len(g.Image) < 2 {
		return nil, nil
	}
	a := &AnimatedGIF{g: g}
	for i := range g.Image {
		a.Starts = append(a.Starts, a.Duration)
		delay := 0
		if i < len(g.Delay) {
			delay = g.Delay[i]
		}
		if delay <= 1 { // browsers show 0 and 1 hundredths as 10
			delay = 10
		}
		a.Duration += float64(delay) / 100
	}
	return a, nil
}

// Composite renders the frames at indices (ascending) as a viewer shows them: each frame drawn over what came before
// on a transparent canvas (sub-rectangles in place, transparent pixels letting it through), each frame's disposal
// method applied before the next. Only the requested frames are kept.
func (a *AnimatedGIF) Composite(indices []int) []image.Image {
	g := a.g
	canvas := image.NewRGBA(image.Rect(0, 0, g.Config.Width, g.Config.Height))
	out := make([]image.Image, 0, len(indices))
	var prev *image.RGBA
	for i, fr := range g.Image {
		if len(out) == len(indices) {
			break
		}
		disposal := byte(0)
		if i < len(g.Disposal) {
			disposal = g.Disposal[i]
		}
		if disposal == gif.DisposalPrevious {
			prev = cloneRGBA(canvas)
		}
		draw.Draw(canvas, fr.Bounds(), fr, fr.Bounds().Min, draw.Over)
		for len(out) < len(indices) && indices[len(out)] == i {
			out = append(out, cloneRGBA(canvas))
		}
		switch disposal {
		case gif.DisposalBackground:
			draw.Draw(canvas, fr.Bounds(), image.Transparent, image.Point{}, draw.Src)
		case gif.DisposalPrevious:
			canvas = prev
		}
	}
	return out
}

// SampleIndices picks frames at fps by time, the rule transformers' sample_frames applies by index to a uniform clip:
// the count is Duration × fps, at least minFrames, at most maxFrames and the clip's own count, floored to a multiple
// of factor; frame i is the one showing at i × Duration / count. It returns the indices and the sampled rate,
// count / Duration.
func (a *AnimatedGIF) SampleIndices(fps float64, minFrames, maxFrames, factor int) ([]int, float64) {
	total := len(a.Starts)
	hi := min(maxFrames, total) / factor * factor
	n := int(math.Floor(min(max(a.Duration*fps, float64(minFrames)), float64(hi), float64(total))))
	n = max(n/factor*factor, min(factor, total))
	idx := make([]int, n)
	k := 0
	for i := range n {
		at := float64(i) * a.Duration / float64(n)
		for k+1 < total && a.Starts[k+1] <= at+1e-9 {
			k++
		}
		idx[i] = k
	}
	return idx, float64(n) / a.Duration
}

func cloneRGBA(src *image.RGBA) *image.RGBA {
	dst := image.NewRGBA(src.Rect)
	copy(dst.Pix, src.Pix)
	return dst
}

// scanGIF walks a GIF's blocks without decompressing any, counting the frames and checking the canvas and every
// frame's rectangle against the limits.
func scanGIF(data []byte) (int, error) {
	bad := func(what string) (int, error) { return 0, fmt.Errorf("multimodal(gif): %s", what) }
	if len(data) < 13 {
		return bad("truncated header")
	}
	w, h := int(binary.LittleEndian.Uint16(data[6:])), int(binary.LittleEndian.Uint16(data[8:]))
	if w == 0 || h == 0 {
		return bad("an empty canvas")
	}
	p := 13
	if data[10]&0x80 != 0 {
		p += 3 << (data[10]&7 + 1)
	}
	skipSubBlocks := func() bool {
		for p < len(data) {
			n := int(data[p])
			p += 1 + n
			if n == 0 {
				return p <= len(data)
			}
		}
		return false
	}
	frames, area := 0, 0
	for p < len(data) {
		switch data[p] {
		case 0x3B: // trailer
			p = len(data)
		case 0x21: // extension: label, then sub-blocks
			p += 2
			if !skipSubBlocks() {
				return bad("truncated extension")
			}
		case 0x2C: // image descriptor
			if p+10 > len(data) {
				return bad("truncated image descriptor")
			}
			fw, fh := int(binary.LittleEndian.Uint16(data[p+5:])), int(binary.LittleEndian.Uint16(data[p+7:]))
			flags := data[p+9]
			p += 10
			if flags&0x80 != 0 {
				p += 3 << (flags&7 + 1)
			}
			p++ // LZW minimum code size
			if !skipSubBlocks() {
				return bad("truncated image data")
			}
			frames++
			area += fw * fh
			if frames > maxGIFFrames || area > maxGIFFrameArea {
				return bad(fmt.Sprintf("more than %d frames or %d pixels of frames", maxGIFFrames, maxGIFFrameArea))
			}
		default:
			return bad(fmt.Sprintf("unknown block 0x%02x", data[p]))
		}
	}
	if frames > 1 && w*h > maxGIFCanvasArea {
		return bad(fmt.Sprintf("a %dx%d animated canvas is past the %d-pixel limit for a GIF taken as video", w, h, maxGIFCanvasArea))
	}
	return frames, nil
}
