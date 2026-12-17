package multimodal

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

// grad8x5LosslessWebP is an 8x5 lossless (VP8L) WebP whose pixel (x, y) is gradColor(x, y), written by Pillow 12.1.1:
// Image.save(f, "WEBP", lossless=True, exact=True). The x/image module has no WebP encoder.
var grad8x5LosslessWebP = []byte{
	0x52, 0x49, 0x46, 0x46, 0x2e, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x4c, 0x21, 0x00, 0x00, 0x00,
	0x2f, 0x07, 0x00, 0x01, 0x00, 0xb9, 0x8c, 0xe8, 0x7f, 0xec, 0x22, 0xa2, 0xff, 0x01, 0x85, 0x6c, 0x23, 0x40, 0xc7, 0x74,
	0xfe, 0x78, 0xbf, 0xc1, 0x78, 0x8c, 0x42, 0x4c, 0x00, 0xc0, 0x9a, 0xde, 0x00, 0x00,
}

func gradColor(x, y int) color.NRGBA {
	return color.NRGBA{R: uint8(x * 30), G: uint8(y * 50), B: uint8((x + y) * 10), A: 255}
}

// gradImages returns the 8x5 gradient as RGBA PNG bytes and as a GIF with the same pixels plus the PNG of the GIF's
// (paletted) image.
func gradImages(t testing.TB) (rgbaPNG, gifData, palPNG []byte) {
	t.Helper()
	rgba := image.NewNRGBA(image.Rect(0, 0, 8, 5))
	var pal color.Palette
	for y := range 5 {
		for x := range 8 {
			rgba.SetNRGBA(x, y, gradColor(x, y))
			if !slices.Contains(pal, color.Color(gradColor(x, y))) {
				pal = append(pal, gradColor(x, y))
			}
		}
	}
	p := image.NewPaletted(rgba.Rect, pal)
	for y := range 5 {
		for x := range 8 {
			p.Set(x, y, gradColor(x, y))
		}
	}
	enc := func(m image.Image) []byte {
		var b bytes.Buffer
		if err := png.Encode(&b, m); err != nil {
			t.Fatal(err)
		}
		return b.Bytes()
	}
	var g bytes.Buffer
	if err := gif.Encode(&g, p, nil); err != nil {
		t.Fatal(err)
	}
	return enc(rgba), g.Bytes(), enc(p)
}

// forgedWebP is a WebP whose VP8X header declares a w x h canvas, followed by no pixel data.
func forgedWebP(w, h int) []byte {
	b := append([]byte("RIFF"), 0, 0, 0, 0)
	binary.LittleEndian.PutUint32(b[4:], 4+8+10+8+4)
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

// A WebP and a GIF give QwenPreprocess the same pixel_values and grid as the PNG of the same pixels.
func TestQwenPreprocess_webpAndGIFMatchPNG(t *testing.T) {
	rgbaPNG, gifData, palPNG := gradImages(t)
	cfg := QwenDefaultPreprocess()
	for _, c := range []struct {
		name      string
		png, data []byte
	}{{"webp", rgbaPNG, grad8x5LosslessWebP}, {"gif", palPNG, gifData}} {
		want, wantGrid, err := QwenPreprocess(c.png, cfg)
		if err != nil {
			t.Fatalf("%s: PNG: %v", c.name, err)
		}
		got, gotGrid, err := QwenPreprocess(c.data, cfg)
		if err != nil {
			t.Fatalf("%s: QwenPreprocess: %v", c.name, err)
		}
		if gotGrid != wantGrid || !slices.Equal(got, want) {
			t.Errorf("%s: pixel_values or grid %v differ from the PNG's (grid %v)", c.name, gotGrid, wantGrid)
		}
	}
}

// Qwen, LFM2-VL and Pixtral refuse a WebP or GIF header declaring a canvas past visionMaxInputPixels from the header,
// before decoding: the forged files carry no valid pixel data, so a later refusal would be a decode error instead.
func TestImagePreprocessors_refuseWebPAndGIFBombsFromHeader(t *testing.T) {
	for name, bomb := range map[string][]byte{"webp": forgedWebP(16384, 16384), "gif": forgedGIF(16000, 16000)} {
		if _, _, err := QwenPreprocess(bomb, QwenDefaultPreprocess()); err == nil || !strings.Contains(err.Error(), "pixel input limit") {
			t.Errorf("%s: QwenPreprocess err = %v, want the pre-decode pixel-limit refusal", name, err)
		}
		if _, err := Lfm2VLPreprocess(bomb, Lfm2VLPreprocessConfig{}); err == nil || !strings.Contains(err.Error(), "out of range") {
			t.Errorf("%s: Lfm2VLPreprocess err = %v, want the pre-decode 'out of range' refusal", name, err)
		}
		if _, _, _, err := PixtralPreprocess(bomb, PixtralPreprocessConfig{}); err == nil || !strings.Contains(err.Error(), "out of range") {
			t.Errorf("%s: PixtralPreprocess err = %v, want the pre-decode 'out of range' refusal", name, err)
		}
	}
}

// An image in a format goinfer does not decode is refused with the formats it does.
func TestQwenPreprocess_unsupportedFormatNamesAccepted(t *testing.T) {
	bmp := append([]byte("BM"), make([]byte, 64)...)
	if _, _, err := QwenPreprocess(bmp, QwenDefaultPreprocess()); err == nil || !strings.Contains(err.Error(), "PNG, JPEG, WebP or GIF") {
		t.Fatalf("QwenPreprocess(BMP) err = %v, want it to name PNG, JPEG, WebP or GIF", err)
	}
}
