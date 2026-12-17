package imgdecode

import (
	"bytes"
	"encoding/binary"
	"errors"
	"image"
	"image/color"
	"image/gif"
	"image/png"
	"testing"
)

// grad8x5LosslessWebP and grad8x5LossyWebP are 8x5 WebPs (VP8L and VP8) of the pixel (x*30, y*50, (x+y)*10), written by
// Pillow 12.1.1: Image.save(f, "WEBP", lossless=True, exact=True) and Image.save(f, "WEBP", quality=90).
var (
	grad8x5LosslessWebP = []byte{
		0x52, 0x49, 0x46, 0x46, 0x2e, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x4c, 0x21, 0x00, 0x00, 0x00,
		0x2f, 0x07, 0x00, 0x01, 0x00, 0xb9, 0x8c, 0xe8, 0x7f, 0xec, 0x22, 0xa2, 0xff, 0x01, 0x85, 0x6c, 0x23, 0x40, 0xc7, 0x74,
		0xfe, 0x78, 0xbf, 0xc1, 0x78, 0x8c, 0x42, 0x4c, 0x00, 0xc0, 0x9a, 0xde, 0x00, 0x00,
	}
	grad8x5LossyWebP = []byte{
		0x52, 0x49, 0x46, 0x46, 0x60, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50, 0x56, 0x50, 0x38, 0x20, 0x54, 0x00, 0x00, 0x00,
		0xf0, 0x02, 0x00, 0x9d, 0x01, 0x2a, 0x08, 0x00, 0x05, 0x00, 0x00, 0xc0, 0x12, 0x25, 0xa8, 0x02, 0x74, 0xba, 0x01, 0xf8,
		0x01, 0xf8, 0x01, 0x2e, 0x01, 0x84, 0x00, 0x07, 0x56, 0xb5, 0xd5, 0x40, 0x00, 0xfe, 0xfe, 0xeb, 0xed, 0x3f, 0xd0, 0xd2,
		0x5d, 0xda, 0x99, 0x91, 0xdd, 0x74, 0x46, 0x23, 0xff, 0xac, 0xda, 0xf0, 0x31, 0x52, 0x3b, 0x3f, 0x4e, 0xff, 0xcd, 0x6f,
		0xd5, 0x3f, 0xf8, 0xc5, 0xff, 0x89, 0x8e, 0x8f, 0x3c, 0x2c, 0xc3, 0xf1, 0x31, 0xd1, 0xba, 0xbf, 0xff, 0x8a, 0x56, 0x77,
		0x64, 0x00, 0x00, 0x00,
	}
)

func decodeAll(t *testing.T, data []byte) (image.Image, string) {
	t.Helper()
	ic, format, err := Config(data)
	if err != nil {
		t.Fatalf("Config: %v", err)
	}
	img, err := Decode(data, ic)
	if err != nil {
		t.Fatalf("Decode: %v", err)
	}
	return img, format
}

// The lossless WebP decodes to its exact pixels, and the lossy one to its size and format.
func TestDecode_webp(t *testing.T) {
	img, format := decodeAll(t, grad8x5LosslessWebP)
	if format != "webp" || img.Bounds() != image.Rect(0, 0, 8, 5) {
		t.Fatalf("format %q bounds %v, want webp 8x5", format, img.Bounds())
	}
	for y := range 5 {
		for x := range 8 {
			want := color.NRGBA{R: uint8(x * 30), G: uint8(y * 50), B: uint8((x + y) * 10), A: 255}
			if got := color.NRGBAModel.Convert(img.At(x, y)); got != want {
				t.Fatalf("pixel (%d,%d) = %v, want %v", x, y, got, want)
			}
		}
	}
	img, format = decodeAll(t, grad8x5LossyWebP)
	if format != "webp" || img.Bounds() != image.Rect(0, 0, 8, 5) {
		t.Fatalf("lossy: format %q bounds %v, want webp 8x5", format, img.Bounds())
	}
}

// A GIF whose first frame covers part of its logical screen decodes to the whole screen, the frame at its offset and
// transparent elsewhere; a second frame is not read.
func TestDecode_gifFirstFrameOnLogicalScreen(t *testing.T) {
	pal := color.Palette{color.NRGBA{255, 0, 0, 255}, color.NRGBA{0, 0, 255, 255}}
	first := image.NewPaletted(image.Rect(2, 1, 4, 3), pal) // red, at (2,1)-(4,3)
	second := image.NewPaletted(image.Rect(0, 0, 6, 4), pal)
	for i := range second.Pix {
		second.Pix[i] = 1 // blue everywhere
	}
	var b bytes.Buffer
	g := &gif.GIF{Image: []*image.Paletted{first, second}, Delay: []int{0, 0}, Config: image.Config{ColorModel: pal, Width: 6, Height: 4}}
	if err := gif.EncodeAll(&b, g); err != nil {
		t.Fatal(err)
	}
	img, format := decodeAll(t, b.Bytes())
	if format != "gif" || img.Bounds() != image.Rect(0, 0, 6, 4) {
		t.Fatalf("format %q bounds %v, want gif 6x4", format, img.Bounds())
	}
	for y := range 4 {
		for x := range 6 {
			want := color.NRGBA{}
			if image.Pt(x, y).In(first.Rect) {
				want = color.NRGBA{255, 0, 0, 255}
			}
			if got := color.NRGBAModel.Convert(img.At(x, y)); got != want {
				t.Fatalf("pixel (%d,%d) = %v, want %v", x, y, got, want)
			}
		}
	}
}

// Bytes in no accepted format are ErrUnsupported, whose text names the accepted formats.
func TestConfig_unsupported(t *testing.T) {
	_, _, err := Config(append([]byte("BM"), make([]byte, 64)...))
	if !errors.Is(err, ErrUnsupported) {
		t.Fatalf("Config(BMP) err = %v, want ErrUnsupported", err)
	}
}

// A decoded image whose bounds disagree with the header the caller bounded is refused.
func TestDecode_refusesBoundsTheHeaderDidNotDeclare(t *testing.T) {
	var b bytes.Buffer
	if err := png.Encode(&b, image.NewGray(image.Rect(0, 0, 4, 4))); err != nil {
		t.Fatal(err)
	}
	if _, err := Decode(b.Bytes(), image.Config{Width: 2, Height: 2}); err == nil {
		t.Fatal("a 4x4 PNG decoded against a 2x2 header was accepted")
	}
}

// FuzzDecode feeds arbitrary bytes through Config, a pixel-area bound, and Decode: a typed error or an image of the
// header's size, never a panic. The small bound keeps each exec's allocation small.
func FuzzDecode(f *testing.F) {
	f.Add(grad8x5LosslessWebP)
	f.Add(grad8x5LossyWebP)
	var g bytes.Buffer
	_ = gif.Encode(&g, image.NewPaletted(image.Rect(0, 0, 3, 2), color.Palette{color.Black, color.White}), nil)
	f.Add(g.Bytes())
	var p bytes.Buffer
	_ = png.Encode(&p, image.NewGray(image.Rect(0, 0, 3, 2)))
	f.Add(p.Bytes())
	f.Add(binary.LittleEndian.AppendUint16(binary.LittleEndian.AppendUint16([]byte("GIF89a"), 65535), 65535))
	f.Add([]byte("RIFF\x00\x00\x00\x00WEBPVP8X"))
	f.Add([]byte{})
	f.Fuzz(func(t *testing.T, data []byte) {
		ic, _, err := Config(data)
		if err != nil || ic.Width <= 0 || ic.Height <= 0 || int64(ic.Width)*int64(ic.Height) > 1<<16 {
			return
		}
		img, err := Decode(data, ic)
		if err != nil {
			return
		}
		if img.Bounds() != image.Rect(0, 0, ic.Width, ic.Height) {
			t.Fatalf("decoded bounds %v, header %dx%d", img.Bounds(), ic.Width, ic.Height)
		}
	})
}
