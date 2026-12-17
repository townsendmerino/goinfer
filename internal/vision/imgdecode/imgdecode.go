// Package imgdecode decodes an uploaded image: PNG, JPEG, WebP, or the first frame of a GIF. Every image entry point reads
// the header with Config, bounds the declared pixel area itself, and only then calls Decode, so a decompression bomb
// (a small file declaring a huge canvas) is refused before its bitmap is allocated.
package imgdecode

import (
	"bytes"
	"errors"
	"fmt"
	"image"
	"image/draw"
	_ "image/gif"  // register the GIF decoder; image.Decode returns a GIF's first frame only
	_ "image/jpeg" // register the JPEG decoder
	_ "image/png"  // register the PNG decoder

	_ "golang.org/x/image/webp" // register the WebP decoder (VP8 and VP8L stills)
)

// ErrUnsupported is returned for bytes in no format Decode takes; its text names the formats it does.
var ErrUnsupported = errors.New("unsupported image format: send PNG, JPEG, WebP or GIF")

// Config reads only the header of data and returns its declared dimensions and format name ("png", "jpeg", "webp",
// "gif"). For a GIF the dimensions are its logical screen's. Unrecognised bytes return ErrUnsupported.
func Config(data []byte) (image.Config, string, error) {
	ic, format, err := image.DecodeConfig(bytes.NewReader(data))
	if errors.Is(err, image.ErrFormat) {
		return image.Config{}, "", ErrUnsupported
	}
	return ic, format, err
}

// Decode decodes data, whose header Config returned as ic; the caller must already have bounded ic's area, since the
// result is at most ic.Width x ic.Height pixels. The image returned has bounds (0,0)-(ic.Width,ic.Height): a GIF's first
// frame is drawn onto a transparent canvas of its logical screen when the frame is smaller, and any other disagreement
// between the decoded bounds and the header is an error.
func Decode(data []byte, ic image.Config) (image.Image, error) {
	img, _, err := image.Decode(bytes.NewReader(data))
	if errors.Is(err, image.ErrFormat) {
		return nil, ErrUnsupported
	}
	if err != nil {
		return nil, err
	}
	canvas := image.Rect(0, 0, ic.Width, ic.Height)
	b := img.Bounds()
	if b == canvas {
		return img, nil
	}
	if _, ok := img.(*image.Paletted); !ok || !b.In(canvas) {
		return nil, fmt.Errorf("decoded image bounds %v disagree with its header's %dx%d", b, ic.Width, ic.Height)
	}
	out := image.NewNRGBA(canvas)
	draw.Draw(out, b, img, b.Min, draw.Src)
	return out, nil
}
