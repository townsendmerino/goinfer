package quant

import (
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/safetensors"
)

// packedBitNet writes one projection of the given packed bytes ([rows/4, cols]) and scale bits (BF16) and opens it.
func packedBitNet(t *testing.T, packed []byte, quarter, cols int, scale uint16) *safetensors.SafetensorsFile {
	t.Helper()
	n := len(packed)
	hdr, err := json.Marshal(map[string]any{
		"p.weight":       map[string]any{"dtype": "U8", "shape": []int{quarter, cols}, "data_offsets": []int{0, n}},
		"p.weight_scale": map[string]any{"dtype": "BF16", "shape": []int{1}, "data_offsets": []int{n, n + 2}},
	})
	if err != nil {
		t.Fatal(err)
	}
	buf := binary.LittleEndian.AppendUint64(nil, uint64(len(hdr)))
	buf = append(append(buf, hdr...), packed...)
	buf = binary.LittleEndian.AppendUint16(buf, scale)
	path := filepath.Join(t.TempDir(), "model.safetensors")
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		t.Fatal(err)
	}
	st, err := safetensors.OpenSafetensorsFromFS(os.DirFS(filepath.Dir(path)), "model.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	return st
}

// TestBitNetCodes_bandOrder pins the layout: a byte's four values belong to rows a quarter of the matrix apart, not to
// four neighbouring rows or columns.
func TestBitNetCodes_bandOrder(t *testing.T) {
	// 8 rows, 1 column: rows 0..7 hold -1 0 1 -1 1 1 0 -1. Byte 0 is rows 0, 2, 4, 6 and byte 1 rows 1, 3, 5, 7.
	pack := func(a, b, c, d int) byte { return byte(a + 1 | (b+1)<<2 | (c+1)<<4 | (d+1)<<6) }
	st := packedBitNet(t, []byte{pack(-1, 1, 1, 0), pack(0, -1, 1, -1)}, 2, 1, 0x3fc0) // 1.5
	codes, scale, err := BitNetCodes(st, "p.weight", 8, 1)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int8{-1, 0, 1, -1, 1, 1, 0, -1}; !slices.Equal(codes, want) || scale != 1.5 {
		t.Errorf("codes %v scale %v, want %v and 1.5", codes, scale, want)
	}
}

func TestBitNetCodes_refusals(t *testing.T) {
	for _, tc := range []struct {
		name, want string
		b          byte
		rows       int
		scale      uint16
	}{
		{"a fourth value in the low bits", "not a ternary code", 0x03, 4, 0x3f80},
		{"a fourth value in the high bits", "not a ternary code", 0xc0, 4, 0x3f80},
		{"rows that do not match", "want U8", 0, 8, 0x3f80},
		{"a zero scale", "weight_scale", 0, 4, 0},
		{"a NaN scale", "weight_scale", 0, 4, 0x7fc0},
	} {
		if _, _, err := BitNetCodes(packedBitNet(t, []byte{tc.b}, 1, 1, tc.scale), "p.weight", tc.rows, 1); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: %v, want an error naming %q", tc.name, err, tc.want)
		}
	}
	// Codes 1 and 2 side by side across a pair boundary are valid: only both bits of one pair are not.
	if _, _, err := BitNetCodes(packedBitNet(t, []byte{0b01_10_01_10}, 1, 1, 0x3f80), "p.weight", 4, 1); err != nil {
		t.Errorf("valid codes refused: %v", err)
	}
}
