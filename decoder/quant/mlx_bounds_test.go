package quant

import "testing"

func TestMLXDequant_shortDstReturnsError(t *testing.T) {
	if err := MLXDequantNVFP4Row(make([]uint32, 2), make([]byte, 1), 16, make([]float32, 8)); err == nil {
		t.Error("MLXDequantNVFP4Row accepted short dst without error")
	}
	if err := MLXDequantMXFP4Row(make([]uint32, 4), make([]byte, 1), 32, make([]float32, 8)); err == nil {
		t.Error("MLXDequantMXFP4Row accepted short dst without error")
	}
}
