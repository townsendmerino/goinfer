package quant

import (
	"fmt"
	"math"
	"strings"

	"github.com/townsendmerino/aikit/v2/safetensors"
)

// BitNetCodes reads a packed BitNet b1.58 projection (name is its .weight) as the [out, in] row-major ternary codes -1, 0
// and 1 and the one scale its .weight_scale holds, so the weight is codes*scale exactly.
//
// The file holds U8 [out/4, in]. Byte row r carries four output rows, one in each pair of bits: bits 2b and 2b+1 are row
// b*(out/4)+r, stored as the code plus 1. The fourth value a pair of bits can hold is no code and is refused.
func BitNetCodes(st *safetensors.SafetensorsFile, name string, out, in int) (codes []int8, scale float32, err error) {
	prefix, ok := strings.CutSuffix(name, ".weight")
	if !ok {
		return nil, 0, fmt.Errorf("decoder(bitnet): %q is not a .weight tensor", name)
	}
	t, err := st.Tensor(name)
	if err != nil {
		return nil, 0, err
	}
	if out%4 != 0 || t.DType != "U8" || len(t.Shape) != 2 || t.Shape[0] != out/4 || t.Shape[1] != in {
		return nil, 0, fmt.Errorf("decoder(bitnet): %s is %s %v, want U8 [%d/4, %d] (ternary, four rows a byte)", name, t.DType, t.Shape, out, in)
	}
	s, err := st.TensorF32(prefix+".weight_scale", 1)
	if err != nil {
		return nil, 0, err
	}
	if scale = s[0]; !(scale > 0) || math.IsInf(float64(scale), 0) {
		return nil, 0, fmt.Errorf("decoder(bitnet): %s.weight_scale = %v, want finite and > 0", prefix, scale)
	}
	packed, err := t.Uint8s()
	if err != nil {
		return nil, 0, err
	}
	band := len(packed)
	codes = make([]int8, 4*band)
	for i, b := range packed {
		if b&(b>>1)&0x55 != 0 {
			return nil, 0, fmt.Errorf("decoder(bitnet): %s byte %d is %#02x, which holds a value that is not a ternary code", name, i, b)
		}
		codes[i] = int8(b&3) - 1
		codes[band+i] = int8(b>>2&3) - 1
		codes[2*band+i] = int8(b>>4&3) - 1
		codes[3*band+i] = int8(b>>6) - 1
	}
	return codes, scale, nil
}

// bitnetReconstructor refuses the float route every other method takes: a BitNet projection also quantizes its input, which
// a float matrix would silently drop. The loader reads BitNetCodes instead.
type bitnetReconstructor struct{}

func (bitnetReconstructor) Method() string { return "bitnet" }

func (bitnetReconstructor) ReconstructMat2D(_ *safetensors.SafetensorsFile, name string, _, _ int) ([]float32, error) {
	return nil, fmt.Errorf("decoder(bitnet): %s is ternary with a quantized input and has no float form", name)
}
