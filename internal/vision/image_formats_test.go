package vision

import (
	"bytes"
	"encoding/binary"
	"image"
	"image/color"
	"image/gif"
	"image/png"
	"slices"
	"strings"
	"testing"
)

// grad8x5LosslessWebP is an 8x5 lossless (VP8L) WebP of gradImage, written by Pillow 12.1.1:
// Image.save(f, "WEBP", lossless=True, exact=True). The x/image module has no WebP encoder.
var grad8x5LosslessWebP = []byte{
	0x52, 0x49, 0x46, 0x46, 0x2e, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x4c, 0x21, 0x00, 0x00, 0x00,
	0x2f, 0x07, 0x00, 0x01, 0x00, 0xb9, 0x8c, 0xe8, 0x7f, 0xec, 0x22, 0xa2, 0xff, 0x01, 0x85, 0x6c, 0x23, 0x40, 0xc7, 0x74,
	0xfe, 0x78, 0xbf, 0xc1, 0x78, 0x8c, 0x42, 0x4c, 0x00, 0xc0, 0x9a, 0xde, 0x00, 0x00,
}

// gradColor is the pixel the WebP fixture holds at (x, y).
func gradColor(x, y int) color.NRGBA {
	return color.NRGBA{R: uint8(x * 30), G: uint8(y * 50), B: uint8((x + y) * 10), A: 255}
}

// gradPaletted is the 8x5 gradient as a paletted image, so GIF and PNG encode the same pixels.
func gradPaletted() *image.Paletted {
	var pal color.Palette
	idx := map[color.NRGBA]uint8{}
	for y := range 5 {
		for x := range 8 {
			c := gradColor(x, y)
			if _, ok := idx[c]; !ok {
				idx[c] = uint8(len(pal))
				pal = append(pal, c)
			}
		}
	}
	m := image.NewPaletted(image.Rect(0, 0, 8, 5), pal)
	for y := range 5 {
		for x := range 8 {
			m.SetColorIndex(x, y, idx[gradColor(x, y)])
		}
	}
	return m
}

func encodePNG(t *testing.T, m image.Image) []byte {
	t.Helper()
	var b bytes.Buffer
	if err := png.Encode(&b, m); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

// forgedWebP is a WebP whose VP8X header declares a w x h canvas, followed by no pixel data.
func forgedWebP(w, h int) []byte {
	var b []byte
	b = append(b, "RIFF"...)
	b = binary.LittleEndian.AppendUint32(b, 4+8+10+8+4)
	b = append(b, "WEBPVP8X"...)
	b = binary.LittleEndian.AppendUint32(b, 10)
	b = append(b, 0, 0, 0, 0)
	b = append(b, byte(w-1), byte((w-1)>>8), byte((w-1)>>16), byte(h-1), byte((h-1)>>8), byte((h-1)>>16))
	b = append(b, "VP8 "...)
	b = binary.LittleEndian.AppendUint32(b, 4)
	return append(b, 0xde, 0xad, 0xbe, 0xef)
}

// forgedGIF is a GIF whose logical screen descriptor declares w x h, followed by junk.
func forgedGIF(w, h int) []byte {
	b := []byte("GIF89a")
	b = binary.LittleEndian.AppendUint16(b, uint16(w))
	b = binary.LittleEndian.AppendUint16(b, uint16(h))
	return append(b, 0, 0, 0, 0xde, 0xad, 0xbe, 0xef)
}

// A WebP and a GIF go through Preprocess and Gemma4Preprocess to the same pixel_values as the PNG of the same pixels, and
// a GIF's later frames are ignored.
func TestPreprocess_webpAndGIFMatchPNG(t *testing.T) {
	rgba := image.NewNRGBA(image.Rect(0, 0, 8, 5))
	for y := range 5 {
		for x := range 8 {
			rgba.SetNRGBA(x, y, gradColor(x, y))
		}
	}
	pal := gradPaletted()
	var gifOne, gifAnim bytes.Buffer
	if err := gif.Encode(&gifOne, pal, nil); err != nil {
		t.Fatal(err)
	}
	second := image.NewPaletted(pal.Rect, pal.Palette) // all index 0: a different picture
	if err := gif.EncodeAll(&gifAnim, &gif.GIF{Image: []*image.Paletted{pal, second}, Delay: []int{0, 0}}); err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		name      string
		png, data []byte
	}{
		{"webp-lossless", encodePNG(t, rgba), grad8x5LosslessWebP},
		{"gif", encodePNG(t, pal), gifOne.Bytes()},
		{"gif-animated-first-frame", encodePNG(t, pal), gifAnim.Bytes()},
	}
	cfg := Config{Size: 16, Mean: [3]float32{0.5, 0.5, 0.5}, Std: [3]float32{0.5, 0.5, 0.5}}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			want, err := Preprocess(c.png, cfg)
			if err != nil {
				t.Fatalf("PNG: %v", err)
			}
			got, err := Preprocess(c.data, cfg)
			if err != nil {
				t.Fatalf("Preprocess: %v", err)
			}
			if !slices.Equal(got.Data, want.Data) {
				t.Fatalf("Preprocess pixel_values differ from the PNG's")
			}
			wantG, _, err := Gemma4Preprocess(c.png, 70)
			if err != nil {
				t.Fatalf("Gemma4 PNG: %v", err)
			}
			gotG, _, err := Gemma4Preprocess(c.data, 70)
			if err != nil {
				t.Fatalf("Gemma4Preprocess: %v", err)
			}
			if !slices.Equal(gotG, wantG) {
				t.Fatalf("Gemma4Preprocess patches differ from the PNG's")
			}
		})
	}
}

// A WebP or GIF header declaring a canvas past the pixel limit is refused from the header, before any pixel is decoded:
// the forged files carry no valid pixel data, so a later refusal would be a decode error instead.
func TestPreprocess_refusesWebPAndGIFBombsFromHeader(t *testing.T) {
	cfg := Config{Size: 16, Mean: [3]float32{0.5, 0.5, 0.5}, Std: [3]float32{0.5, 0.5, 0.5}}
	for name, data := range map[string][]byte{
		"webp": forgedWebP(16384, 16384),
		"gif":  forgedGIF(65535, 65535),
	} {
		if _, err := Preprocess(data, cfg); err == nil || !strings.Contains(err.Error(), "pixel limit") {
			t.Errorf("%s: Preprocess err = %v, want the pre-decode pixel-limit refusal", name, err)
		}
		if _, _, err := Gemma4Preprocess(data, 70); err == nil || !strings.Contains(err.Error(), "pixel limit") {
			t.Errorf("%s: Gemma4Preprocess err = %v, want the pre-decode pixel-limit refusal", name, err)
		}
	}
}

// An image in a format goinfer does not decode is refused with the formats it does.
func TestPreprocess_unsupportedFormatNamesAccepted(t *testing.T) {
	bmp := append([]byte("BM"), make([]byte, 64)...)
	cfg := Config{Size: 16, Mean: [3]float32{0.5, 0.5, 0.5}, Std: [3]float32{0.5, 0.5, 0.5}}
	if _, err := Preprocess(bmp, cfg); err == nil || !strings.Contains(err.Error(), "PNG, JPEG, WebP or GIF") {
		t.Fatalf("Preprocess(BMP) err = %v, want it to name PNG, JPEG, WebP or GIF", err)
	}
}
