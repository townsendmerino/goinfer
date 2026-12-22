package quant

import (
	"fmt"
	"math"

	"github.com/townsendmerino/aikit/v2/safetensors"
)

const (
	fp8E4M3Bias     = 7
	fp8E4M3MantBits = 3
)

// FP8E4M3ToF32 decodes one OCP e4m3fn byte into float32. NaN (0x7F/0xFF) maps to NaN;
// there are no infinities (max finite is 448 at 0x7E).
func FP8E4M3ToF32(b byte) float32 {
	sign := float64(1)
	if b&0x80 != 0 {
		sign = -1
	}
	exp := int((b >> fp8E4M3MantBits) & 0x0F)
	mant := int(b & 0x07)
	switch {
	case exp == 0x0F && mant == 0x07:
		return float32(math.NaN())
	case exp == 0:
		return float32(sign * math.Ldexp(float64(mant)/8, 1-fp8E4M3Bias))
	default:
		return float32(sign * math.Ldexp(1+float64(mant)/8, exp-fp8E4M3Bias))
	}
}

// FP8E4M3Table is the 256-entry lookup table for FP8 E4M3 (e4m3fn) bytes.
var FP8E4M3Table = func() [256]float32 {
	var t [256]float32
	for i := range t {
		t[i] = FP8E4M3ToF32(byte(i))
	}
	return t
}()

// UE8M0ToF32 decodes one OCP MX E8M0 unsigned 8-bit exponent byte into float32:
// 0xFF maps to NaN; 0x00..0xFE map to 2^(b-127).
func UE8M0ToF32(b byte) float32 {
	if b == 0xFF {
		return float32(math.NaN())
	}
	if b == 0 {
		return float32(math.Ldexp(1, -127))
	}
	return math.Float32frombits(uint32(b) << 23)
}

// UE8M0Table is the 256-entry lookup table for OCP MX E8M0 scale bytes.
var UE8M0Table = func() [256]float32 {
	var t [256]float32
	for i := range t {
		t[i] = UE8M0ToF32(byte(i))
	}
	return t
}()

// FP8DequantBlocked expands a block-quantized fp8 weight matrix [rows, cols] into float32
// using the [ceil(rows/blockR), ceil(cols/blockC)] scale grid.
func FP8DequantBlocked(w []byte, scales []float32, rows, cols, blockR, blockC int) ([]float32, error) {
	if blockR <= 0 || blockC <= 0 {
		return nil, fmt.Errorf("decoder(fp8): block size %dx%d must be positive", blockR, blockC)
	}
	if len(w) != rows*cols {
		return nil, fmt.Errorf("decoder(fp8): %d payload bytes for a [%d,%d] tensor (want %d)", len(w), rows, cols, rows*cols)
	}
	sR, sC := (rows+blockR-1)/blockR, (cols+blockC-1)/blockC
	if len(scales) != sR*sC {
		return nil, fmt.Errorf("decoder(fp8): %d scales for a [%d,%d] tensor at %dx%d blocks (want %d = %dx%d)",
			len(scales), rows, cols, blockR, blockC, sR*sC, sR, sC)
	}
	out := make([]float32, rows*cols)
	for r := range rows {
		srow := (r / blockR) * sC
		wrow, orow := r*cols, r*cols
		for c := range cols {
			out[orow+c] = FP8E4M3Table[w[wrow+c]] * scales[srow+c/blockC]
		}
	}
	return out, nil
}

// FP8Reconstruct reads one block-quantized fp8 linear from a safetensors checkpoint
// and returns it as a [out, in] row-major float32 matrix.
func FP8Reconstruct(st *safetensors.SafetensorsFile, name string, in, out, blockR, blockC int) ([]float32, error) {
	return FP8ReconstructWithFormat(st, name, in, out, blockR, blockC, "")
}

// FP8ReconstructWithFormat reads one block-quantized fp8 linear from a safetensors checkpoint
// using scaleFmt ("" for float scales, "ue8m0" for OCP MX E8M0 power-of-two scales stored as
// U8/F8_E8M0, packed I32/U32, or float).
func FP8ReconstructWithFormat(st *safetensors.SafetensorsFile, name string, in, out, blockR, blockC int, scaleFmt string) ([]float32, error) {
	wT, err := st.Tensor(name)
	if err != nil {
		return nil, fmt.Errorf("fp8 %q: %w", name, err)
	}
	if wT.DType != "F8_E4M3" {
		return nil, fmt.Errorf("fp8 %q: dtype %s, want F8_E4M3", name, wT.DType)
	}
	raw, err := wT.Uint8s()
	if err != nil {
		return nil, fmt.Errorf("fp8 %q payload: %w", name, err)
	}
	if len(wT.Shape) != 2 || wT.Shape[0] != out || wT.Shape[1] != in {
		return nil, fmt.Errorf("fp8 %q: shape %v, arch expects [%d,%d] — a transposed tensor has "+
			"the same element count and would load silently", name, wT.Shape, out, in)
	}
	if len(raw) != out*in {
		return nil, fmt.Errorf("fp8 %q: %d payload bytes for [%d,%d]", name, len(raw), out, in)
	}
	sName := name + "_scale_inv"
	sR, sC := (out+blockR-1)/blockR, (in+blockC-1)/blockC
	var scales []float32
	if scaleFmt == "ue8m0" {
		scales, err = decodeUE8M0Scales(st, sName, sR, sC)
	} else {
		scales, err = st.TensorF32(sName, sR, sC)
	}
	if err != nil {
		return nil, fmt.Errorf("fp8 %q scales: %w", sName, err)
	}
	return FP8DequantBlocked(raw, scales, out, in, blockR, blockC)
}

func decodeUE8M0Scales(st *safetensors.SafetensorsFile, sName string, sR, sC int) ([]float32, error) {
	sT, err := st.Tensor(sName)
	if err != nil {
		return nil, err
	}
	switch sT.DType {
	case "F32", "BF16", "F16":
		return st.TensorF32(sName, sR, sC)
	case "U8", "F8_E8M0":
		if len(sT.Shape) != 2 || sT.Shape[0] != sR || sT.Shape[1] != sC {
			return nil, fmt.Errorf("ue8m0 shape %v, want [%d,%d]", sT.Shape, sR, sC)
		}
		raw, err := sT.Uint8s()
		if err != nil {
			return nil, err
		}
		if len(raw) != sR*sC {
			return nil, fmt.Errorf("ue8m0 payload %d bytes, want %d", len(raw), sR*sC)
		}
		out := make([]float32, len(raw))
		for i, b := range raw {
			out[i] = UE8M0Table[b]
		}
		return out, nil
	case "I32", "U32":
		packedCols := (sC + 3) / 4
		if len(sT.Shape) != 2 || sT.Shape[0] != sR || sT.Shape[1] != packedCols {
			return nil, fmt.Errorf("packed ue8m0 shape %v, want [%d,%d]", sT.Shape, sR, packedCols)
		}
		raw, err := sT.Int32s()
		if err != nil {
			return nil, err
		}
		if len(raw) != sR*packedCols {
			return nil, fmt.Errorf("packed ue8m0 payload %d words, want %d", len(raw), sR*packedCols)
		}
		out := make([]float32, sR*sC)
		for r := range sR {
			for c := range sC {
				word := uint32(raw[r*packedCols+c/4])
				b := byte((word >> ((c % 4) * 8)) & 0xFF)
				out[r*sC+c] = UE8M0Table[b]
			}
		}
		return out, nil
	default:
		return nil, fmt.Errorf("ue8m0 scale dtype %s unsupported (want unsigned 8-bit, packed 32-bit int, or float)", sT.DType)
	}
}

// FP8Reconstructor implements Reconstructor for block-quantized FP8 E4M3 tensors.
type FP8Reconstructor struct {
	BlockR, BlockC int
	ScaleFmt       string
}

func (FP8Reconstructor) Method() string { return "fp8" }

func (r FP8Reconstructor) ReconstructMat2D(st *safetensors.SafetensorsFile, name string, out, in int) ([]float32, error) {
	return FP8ReconstructWithFormat(st, name, in, out, r.BlockR, r.BlockC, r.ScaleFmt)
}
