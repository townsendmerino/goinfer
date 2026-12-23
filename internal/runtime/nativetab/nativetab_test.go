package nativetab

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
)

func TestMetalBlob_prefixAndLayout(t *testing.T) {
	base, err := Blob()
	if err != nil {
		t.Fatalf("Blob: %v", err)
	}
	if len(base) != Bytes || Bytes != 36112 {
		t.Fatalf("len(Blob) = %d (Bytes=%d), want 36112", len(base), Bytes)
	}
	metal, err := MetalBlob()
	if err != nil {
		t.Fatalf("MetalBlob: %v", err)
	}
	if len(metal) != MetalBytes || MetalBytes != Bytes {
		t.Fatalf("len(MetalBlob) = %d (MetalBytes=%d), want %d", len(metal), MetalBytes, Bytes)
	}
	if !bytes.Equal(metal, base) {
		t.Fatal("MetalBlob differs from Blob()")
	}
	for _, off := range []struct {
		name string
		val  int
	}{
		{"IQ3XXS", IQ3XXS},
		{"IQ3S", IQ3S},
		{"IQ4NL", IQ4NL},
		{"Bytes", Bytes},
	} {
		if off.val%16 != 0 {
			t.Errorf("%s = %d is not 16-byte aligned", off.name, off.val)
		}
	}
	if len(Kernels) != 12 {
		t.Fatalf("len(Kernels) = %d, want 12", len(Kernels))
	}
	if len(MetalKernels) != 12 {
		t.Fatalf("len(MetalKernels) = %d, want 12", len(MetalKernels))
	}
	for kind, k := range Kernels {
		if mk, ok := MetalKernels[kind]; !ok || mk != k {
			t.Errorf("MetalKernels[%s] = %+v (ok=%v), want %+v", kind, mk, ok, k)
		}
	}
	for kind, k := range MetalKernels {
		if k.SharedBytes <= 0 || k.SharedBytes%16 != 0 {
			t.Errorf("MetalKernels[%s].SharedBytes = %d, want positive multiple of 16", kind, k.SharedBytes)
		}
		if k.Table[0] < 0 || k.Table[0]+k.Table[1] > MetalBytes {
			t.Errorf("MetalKernels[%s].Table = %v exceeds MetalBytes=%d", kind, k.Table, MetalBytes)
		}
	}
}

// TestMetalBlob_GSQRCOTablesMatchWrapGGML independently verifies every entry of the IQ3_XXS, IQ3_S, and IQ4_NL/IQ4_XS
// lookup tables (plus IQ1_M reuse of IQ1S) against aikit's linalg.WrapGGML dequantization.
func TestMetalBlob_GSQRCOTablesMatchWrapGGML(t *testing.T) {
	blob, err := MetalBlob()
	if err != nil {
		t.Fatalf("MetalBlob: %v", err)
	}
	const f16one, f16four = 0x3C00, 0x4400

	t.Run("IQ3_XXS", func(t *testing.T) {
		raw := make([]byte, 98)
		binary.LittleEndian.PutUint16(raw, f16four)
		dst := make([]float32, 256)
		for idx := range 256 {
			// Place idx at every slot of block 0 with scale=0, signs=0 (db=1), checking element 0..3.
			raw[2] = byte(idx)
			wm, err := linalg.WrapGGML(linalg.KindIQ3XXS, raw, 1, 256, 1)
			if err != nil {
				t.Fatalf("WrapGGML(iq3_xxs): %v", err)
			}
			wm.Row(0, dst)
			for j := range 4 {
				got := float32(int8(blob[IQ3XXS+4*idx+j]))
				if got != dst[j] {
					t.Fatalf("IQ3_XXS[%d][%d] = %v, want %v", idx, j, got, dst[j])
				}
			}
		}
	})

	t.Run("IQ3_S", func(t *testing.T) {
		raw := make([]byte, 110)
		binary.LittleEndian.PutUint16(raw, f16one)
		dst := make([]float32, 256)
		for idx := range 512 {
			raw[2] = byte(idx)
			raw[66] = byte((idx >> 8) & 1)
			wm, err := linalg.WrapGGML(linalg.KindIQ3S, raw, 1, 256, 1)
			if err != nil {
				t.Fatalf("WrapGGML(iq3_s): %v", err)
			}
			wm.Row(0, dst)
			for j := range 4 {
				got := float32(int8(blob[IQ3S+4*idx+j]))
				if got != dst[j] {
					t.Fatalf("IQ3_S[%d][%d] = %v, want %v", idx, j, got, dst[j])
				}
			}
		}
	})

	t.Run("IQ4_NL_and_IQ4_XS", func(t *testing.T) {
		// Check every nibble 0..15 against both IQ4_NL (d=1) and IQ4_XS (d=1, ls=33 -> dl=1).
		nlRaw := make([]byte, 18)
		binary.LittleEndian.PutUint16(nlRaw, f16one)
		xsRaw := make([]byte, 136)
		binary.LittleEndian.PutUint16(xsRaw, f16one)
		// Sub-block 0: ls = 33 = 0b10_0001 -> scales_l[0] low nibble = 1, scales_h bits 1:0 = 2.
		binary.LittleEndian.PutUint16(xsRaw[2:], 2)
		xsRaw[4] = 1
		for j := range 16 {
			nlRaw[2+j] = byte(j) | byte(15-j)<<4
			xsRaw[8+j] = byte(j) | byte(15-j)<<4
		}
		wmNL, err := linalg.WrapGGML(linalg.KindIQ4NL, nlRaw, 1, 32, 1)
		if err != nil {
			t.Fatalf("WrapGGML(iq4_nl): %v", err)
		}
		wmXS, err := linalg.WrapGGML(linalg.KindIQ4XS, xsRaw, 1, 256, 1)
		if err != nil {
			t.Fatalf("WrapGGML(iq4_xs): %v", err)
		}
		nlDst, xsDst := make([]float32, 32), make([]float32, 256)
		wmNL.Row(0, nlDst)
		wmXS.Row(0, xsDst)
		for j := range 16 {
			got := math.Float32frombits(binary.LittleEndian.Uint32(blob[IQ4NL+4*j:]))
			if got != nlDst[j] || got != nlDst[16+(15-j)] {
				t.Fatalf("IQ4_NL[%d] = %v, want nl low=%v high=%v", j, got, nlDst[j], nlDst[16+(15-j)])
			}
			if got != xsDst[j] || got != xsDst[16+(15-j)] {
				t.Fatalf("IQ4_XS[%d] = %v, want xs low=%v high=%v", j, got, xsDst[j], xsDst[16+(15-j)])
			}
		}
	})

	t.Run("IQ1_M_reuses_IQ1S", func(t *testing.T) {
		// Construct one IQ1_M block with d = 1.0 (0x3C00: sc3 top nibble = 3, sc2 top nibble = 0xC, sc1 = 0, sc0 = 0),
		// sub-block scale 0 (dl = 1), positive delta (+0.125), sweeping all 2048 indices across 64 blocks.
		raw := make([]byte, 64*56)
		for b := range 64 {
			blk := raw[b*56 : (b+1)*56]
			binary.LittleEndian.PutUint16(blk[52:], 0xC000)
			binary.LittleEndian.PutUint16(blk[54:], 0x3000)
			for ib := range 8 {
				for l := range 4 {
					idx := b*32 + ib*4 + l
					blk[4*ib+l] = byte(idx)
					blk[32+2*ib+l/2] |= byte((idx>>8)&7) << (4 * (l % 2))
				}
			}
		}
		wm, err := linalg.WrapGGML(linalg.KindIQ1M, raw, 1, 64*256, 1)
		if err != nil {
			t.Fatalf("WrapGGML(iq1_m): %v", err)
		}
		dst := make([]float32, 64*256)
		wm.Row(0, dst)
		for i := range 2048 * 8 {
			got := float32(int8(blob[IQ1S+i])) + 0.125
			if got != dst[i] {
				t.Fatalf("IQ1_M grid[%d] = %v, want %v", i, got, dst[i])
			}
		}
	})
}
