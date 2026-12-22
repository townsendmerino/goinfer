package quant

import (
	"fmt"
	"strings"

	"github.com/townsendmerino/aikit/v2/safetensors"
)

// PackedQ4DequantRow dequantizes one row of in 4-bit fractional-offset weights
// from packed bytes (len(packed) == in/2, low nibble even, high nibble odd) and
// per-group scales and offsets (len == in/groupSize) into dst[:in]:
//
//	w = (float32(q) + offset) * scale
func PackedQ4DequantRow(packed []byte, scales, offsets []float32, in int, dst []float32) error {
	if in <= 0 || in%2 != 0 {
		return fmt.Errorf("decoder(packed_q4): row width %d must be a positive even integer", in)
	}
	if len(packed) != in/2 {
		return fmt.Errorf("decoder(packed_q4): %d packed bytes for row width %d (want %d)", len(packed), in, in/2)
	}
	nGroups := len(scales)
	if nGroups == 0 || len(offsets) != nGroups || in%nGroups != 0 {
		return fmt.Errorf("decoder(packed_q4): %d scales and %d offsets do not divide row width %d", len(scales), len(offsets), in)
	}
	if len(dst) < in {
		return fmt.Errorf("decoder(packed_q4): dst len %d < %d", len(dst), in)
	}
	groupSize := in / nGroups
	if groupSize%2 == 0 {
		groupBytes := groupSize / 2
		for g := range nGroups {
			s := scales[g]
			o := offsets[g]
			qs := packed[g*groupBytes : (g+1)*groupBytes]
			out := dst[g*groupSize : (g+1)*groupSize]
			for j, b := range qs {
				out[2*j] = (float32(b&0x0F) + o) * s
				out[2*j+1] = (float32(b>>4) + o) * s
			}
		}
		return nil
	}
	for j, b := range packed {
		c := 2 * j
		g0 := c / groupSize
		g1 := (c + 1) / groupSize
		dst[c] = (float32(b&0x0F) + offsets[g0]) * scales[g0]
		dst[c+1] = (float32(b>>4) + offsets[g1]) * scales[g1]
	}
	return nil
}

// PackedQ4RowReader2D validates a 2-D fractional-offset 4-bit tensor triplet
// (<prefix>.weight_packed U8 [out, in/2] + <prefix>.weight_scale [out, in/G] +
// <prefix>.weight_offset [out, in/G] in F16/BF16/F32) and returns a goroutine-safe
// closure that dequantizes row r (0 <= r < out) into dst[:in].
func PackedQ4RowReader2D(st *safetensors.SafetensorsFile, name string, out, in int) (func(r int, dst []float32) error, error) {
	if out <= 0 || in <= 0 || in%2 != 0 {
		return nil, fmt.Errorf("packed_q4 %q: out=%d in=%d; out must be positive and in a positive even integer", name, out, in)
	}
	prefix := name
	if p, ok := strings.CutSuffix(name, ".weight"); ok {
		prefix = p
	} else if p, ok := strings.CutSuffix(name, ".weight_packed"); ok {
		prefix = p
	}
	pName := prefix + ".weight_packed"
	pT, err := st.Tensor(pName)
	if err != nil {
		return nil, fmt.Errorf("packed_q4 %q: %w", pName, err)
	}
	if pT.DType != "U8" {
		return nil, fmt.Errorf("packed_q4 %q: dtype %s, want U8", pName, pT.DType)
	}
	packedCols := in / 2
	if len(pT.Shape) != 2 || pT.Shape[0] != out || pT.Shape[1] != packedCols {
		return nil, fmt.Errorf("packed_q4 %q: shape %v, want [%d,%d] for logical [%d,%d]", pName, pT.Shape, out, packedCols, out, in)
	}
	raw, err := pT.Uint8s()
	if err != nil {
		return nil, fmt.Errorf("packed_q4 %q payload: %w", pName, err)
	}
	sName := prefix + ".weight_scale"
	sT, err := st.Tensor(sName)
	if err != nil {
		return nil, fmt.Errorf("packed_q4 %q: %w", sName, err)
	}
	if len(sT.Shape) != 2 || sT.Shape[0] != out || sT.Shape[1] <= 0 || in%sT.Shape[1] != 0 {
		return nil, fmt.Errorf("packed_q4 %q: shape %v incompatible with logical [%d,%d]", sName, sT.Shape, out, in)
	}
	scaleCols := sT.Shape[1]
	scales, err := st.TensorF32(sName, out, scaleCols)
	if err != nil {
		return nil, fmt.Errorf("packed_q4 %q: %w", sName, err)
	}
	oName := prefix + ".weight_offset"
	offsets, err := st.TensorF32(oName, out, scaleCols)
	if err != nil {
		return nil, fmt.Errorf("packed_q4 %q: %w", oName, err)
	}
	return func(r int, dst []float32) error {
		if r < 0 || r >= out {
			return fmt.Errorf("packed_q4 %q: row %d out of range [0,%d)", name, r, out)
		}
		pRow := raw[r*packedCols : (r+1)*packedCols]
		sRow := scales[r*scaleCols : (r+1)*scaleCols]
		oRow := offsets[r*scaleCols : (r+1)*scaleCols]
		return PackedQ4DequantRow(pRow, sRow, oRow, in, dst)
	}, nil
}

// PackedQ4Reconstruct reads one fractional-offset 4-bit weight matrix from st
// and returns it as a row-major [out, in] []float32. Unquantized float tensors
// (F32/BF16/F16) at name fall back to st.TensorF32(name, out, in).
func PackedQ4Reconstruct(st *safetensors.SafetensorsFile, name string, out, in int) ([]float32, error) {
	if wT, err := st.Tensor(name); err == nil && (wT.DType == "F32" || wT.DType == "BF16" || wT.DType == "F16") {
		return st.TensorF32(name, out, in)
	}
	rowInto, err := PackedQ4RowReader2D(st, name, out, in)
	if err != nil {
		return nil, err
	}
	dst := make([]float32, out*in)
	for r := range out {
		if err := rowInto(r, dst[r*in:(r+1)*in]); err != nil {
			return nil, fmt.Errorf("packed_q4 %q row %d: %w", name, r, err)
		}
	}
	return dst, nil
}

// PackedQ4Reconstructor implements Reconstructor and RowStreamReconstructor for
// fractional-offset 4-bit safetensors weights (.weight_packed + .weight_scale + .weight_offset).
type PackedQ4Reconstructor struct{}

func (PackedQ4Reconstructor) Method() string { return "packed_q4" }

func (PackedQ4Reconstructor) ReconstructMat2D(st *safetensors.SafetensorsFile, name string, out, in int) ([]float32, error) {
	return PackedQ4Reconstruct(st, name, out, in)
}

func (PackedQ4Reconstructor) RowReader2D(st *safetensors.SafetensorsFile, name string, out, in int) (func(r int, dst []float32) error, error) {
	return PackedQ4RowReader2D(st, name, out, in)
}
