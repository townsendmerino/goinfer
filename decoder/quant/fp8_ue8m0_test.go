package quant

import (
	"encoding/binary"
	"math"
	"slices"
	"testing"
)

func TestUE8M0ToF32_boundaries(t *testing.T) {
	for _, tc := range []struct {
		b    byte
		want float32
	}{
		{0x00, float32(math.Ldexp(1, -127))},
		{0x01, float32(math.Ldexp(1, -126))},
		{0x7E, 0.5},
		{0x7F, 1.0},
		{0x80, 2.0},
		{0x82, 8.0},
		{0xFE, float32(math.Ldexp(1, 127))},
	} {
		if got := UE8M0ToF32(tc.b); got != tc.want {
			t.Errorf("UE8M0ToF32(0x%02x) = %g, want %g", tc.b, got, tc.want)
		}
		if got := UE8M0Table[tc.b]; got != tc.want {
			t.Errorf("UE8M0Table[0x%02x] = %g, want %g", tc.b, got, tc.want)
		}
	}
	if !math.IsNaN(float64(UE8M0ToF32(0xFF))) {
		t.Fatal("UE8M0ToF32(0xFF) must be NaN")
	}
}

func TestParseConfig_fp8ScaleFmt(t *testing.T) {
	cfg, err := ParseConfig([]byte(`{"quant_method":"fp8","fmt":"e4m3","weight_block_size":[128,128],"scale_fmt":"ue8m0"}`))
	if err != nil {
		t.Fatalf("ParseConfig(ue8m0): %v", err)
	}
	want := Config{Method: "fp8", BlockR: 128, BlockC: 128, ScaleFmt: "ue8m0"}
	if *cfg != want {
		t.Fatalf("got %+v, want %+v", *cfg, want)
	}
	if _, err := ParseConfig([]byte(`{"quant_method":"fp8","fmt":"e4m3","weight_block_size":[128,128],"scale_fmt":"bogus"}`)); err == nil {
		t.Fatal("expected error for unknown scale_fmt")
	}
}

func TestFP8Reconstruct_ue8m0(t *testing.T) {
	// [out=2, in=5] at 1x1 blocks -> scale grid [2, 5].
	// Weights: all 0x38 (1.0) on row 0, all 0x40 (2.0) on row 1.
	w := []byte{
		0x38, 0x38, 0x38, 0x38, 0x38,
		0x40, 0x40, 0x40, 0x40, 0x40,
	}
	// Row 0 scales: 2^-1, 2^0, 2^1, 2^2, 2^3 -> 0.5, 1, 2, 4, 8
	// Row 1 scales: 2^0, 2^1, 2^2, 2^-1, 2^0 -> 1, 2, 4, 0.5, 1
	u8Scales := []byte{
		0x7E, 0x7F, 0x80, 0x81, 0x82,
		0x7F, 0x80, 0x81, 0x7E, 0x7F,
	}
	// Packed I32: [2, ceil(5/4)] = [2, 2] words (little-endian 4 bytes/word, tail bytes padded with 0xFF to verify they are ignored).
	words := []uint32{
		uint32(0x7E) | uint32(0x7F)<<8 | uint32(0x80)<<16 | uint32(0x81)<<24,
		uint32(0x82) | 0xFFFFFF00,
		uint32(0x7F) | uint32(0x80)<<8 | uint32(0x81)<<16 | uint32(0x7E)<<24,
		uint32(0x7F) | 0xFFFFFF00,
	}
	i32Bytes := make([]byte, len(words)*4)
	for i, wd := range words {
		binary.LittleEndian.PutUint32(i32Bytes[i*4:], wd)
	}

	st := openST(t, map[string]stTensor{
		"u8.weight":            {"F8_E4M3", []int{2, 5}, w},
		"u8.weight_scale_inv":  {"U8", []int{2, 5}, u8Scales},
		"i32.weight":           {"F8_E4M3", []int{2, 5}, w},
		"i32.weight_scale_inv": {"I32", []int{2, 2}, i32Bytes},
		"f32.weight":           {"F8_E4M3", []int{2, 5}, w},
		"f32.weight_scale_inv": f32T([]int{2, 5}, 0.5, 1, 2, 4, 8, 1, 2, 4, 0.5, 1),
	})

	want := []float32{
		0.5, 1, 2, 4, 8,
		2, 4, 8, 1, 2,
	}
	cfg := &Config{Method: "fp8", BlockR: 1, BlockC: 1, ScaleFmt: "ue8m0"}
	for _, name := range []string{"u8.weight", "i32.weight", "f32.weight"} {
		got, fresh, err := ReconstructMat2D(st, cfg, name, 2, 5)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if !fresh || !slices.Equal(got, want) {
			t.Errorf("%s: got %v (fresh=%v), want %v", name, got, fresh, want)
		}
	}
}
