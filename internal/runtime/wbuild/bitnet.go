package wbuild

import (
	"fmt"
	"strings"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/safetensors"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/decoder/config"
	"github.com/townsendmerino/goinfer/decoder/quant"
)

// errOnePrecision refuses a weight quant for a BitNet checkpoint.
func errOnePrecision() error {
	return fmt.Errorf("decoder(bitnet): the weights are ternary with int8 inputs and have no other precision: leave the weight quant unset")
}

// CheckNamedQuant refuses a weight quant named for a BitNet checkpoint, "f32" included: that name resolves to the same mode as
// none at all, and would run int8 inputs under it. name is Options.Quant, "" when the caller set none.
func CheckNamedQuant(cfg *config.Config, name string) error {
	if cfg.ModelType == "bitnet" && name != "" {
		return errOnePrecision()
	}
	return nil
}

// checkBitNetLoad refuses a BitNet load that would not be the model: packed ternary weights under another architecture or
// the architecture without them, a requested weight quant (the projections are already at their only precision), and a LoRA
// merge (there is no float weight to add a delta to).
func checkBitNetLoad(arch *darch.Architecture, qc *quant.Config, q QuantMode, lora bool) error {
	packed := qc != nil && qc.Method == "bitnet"
	switch {
	case packed != (arch.Name == "bitnet"):
		return fmt.Errorf("decoder(%s): packed BitNet weights (quantization_config quant_method bitnet) load with model_type bitnet only, and that type with nothing else", arch.Name)
	case packed && q != QuantNone:
		return errOnePrecision()
	case packed && lora:
		return fmt.Errorf("decoder(bitnet): LoRA merge unsupported: a ternary projection has no float weight to merge into")
	}
	return nil
}

// loadBitNetProj loads a ternary projection as a W8A8 weight: int8 codes with the projection's one scale on every row. That
// matmul is the model's own arithmetic (its input quantized per row to int8 by absolute maximum, an integer product, then
// the scale), so nothing is requantized.
func loadBitNetProj(st *safetensors.SafetensorsFile, name string, out, in int) (linalg.WeightMat, error) {
	codes, scale, err := quant.BitNetCodes(st, name, out, in)
	if err != nil {
		return linalg.WeightMat{}, err
	}
	scales := make([]float32, out)
	for i := range scales {
		scales[i] = scale
	}
	return linalg.WrapInt8(codes, scales, out, in, true), nil
}

// StoredRates is what a checkpoint's own quantization_config says of its price, as fit.Rates' MLXBits and Kept: an MLX file's
// bits (0 for none), and for a BitNet file its projections at int8Rate bytes an element in place of kept. A config that does
// not parse changes nothing: the load reports it.
func StoredRates(cfg *config.Config, kept func(string, []int) (float64, bool), int8Rate float64) (mlxBits int, _ func(string, []int) (float64, bool)) {
	qc, err := ParseCheckpointQuantConfig(cfg)
	if err != nil || qc == nil {
		return 0, kept
	}
	switch qc.Method {
	case "mlx":
		mlxBits = qc.Bits
	case "bitnet":
		kept = bitNetKept(int8Rate)
	}
	return mlxBits, kept
}

// bitNetKept is fit.Rates.Kept for a BitNet checkpoint: a packed projection holds four weights a byte on disk and one a
// byte resident, at int8Rate bytes an element with the row scales.
func bitNetKept(int8Rate float64) func(name string, dims []int) (float64, bool) {
	return func(name string, dims []int) (float64, bool) {
		if len(dims) != 2 || !strings.HasSuffix(name, "_proj.weight") {
			return 0, false
		}
		return int8Rate * 4 * float64(dims[0]) * float64(dims[1]), true
	}
}
