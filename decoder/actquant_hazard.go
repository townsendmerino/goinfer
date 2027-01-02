package decoder

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
)

// ActivationQuantHazard names why a family's output is unusable under per-row int8 ACTIVATION quantization,
// or "" when none is known. Every W4A8/W8A8 path (int4, int8int8, int4mix on the CPU, and GPU W4A8/W8A8
// projections; Metal's f32-activation q4k lane and plain-dense f16-activation W4F16 int4 lane avoid int8
// activations, with backend/metal enforcing all-layer W4F16 eligibility at build time) scales each activation
// row by one max/127. A family whose projection inputs carry massive outliers loses nearly all of each row.
//
// Phi-3-mini is the measured case: the down_proj input's max/rms is about 80-90 in most
// layers, so a per-row scale rounds nearly the whole row to zero, and int4 and int8int8 lose the logits while weight-only
// int8 holds. Keyed on model type, so Phi-4 (also "phi3") is covered without having been measured. This is a guard until
// per-group activation scales land in the kernels; it is not the fix.
func ActivationQuantHazard(modelType string) string {
	if modelType == "phi3" {
		return "Phi-3's activation outliers are rounded to zero by the per-row int8 activation scale every int4/int8int8/int4mix path uses (queue-engineering.md H2)"
	}
	return ""
}

// FixedWeightPrecision names why a family's checkpoint loads at its own precision only, or "". The loader refuses any weight
// quant for it, so a caller whose quant is a default rather than a request passes none.
func FixedWeightPrecision(modelType string) string {
	if modelType == "bitnet" {
		return "BitNet's weights are ternary with int8 inputs and have no other precision"
	}
	return ""
}

// QuantizesActivations reports whether a --quant runs its projections with int8 activations.
// "int8" (weight-only) and f32 keep activations in f32 on the CPU.
func QuantizesActivations(quant string) bool {
	switch quant {
	case "int4", "int8int8", "int4mix", "q4k":
		return true
	}
	return false
}

// PeekModelType reads a source's model type without loading any weights: a .gguf's
// general.architecture, or a safetensors directory's config.json model_type. "" when it cannot tell
// (a .giw, an unreadable file); callers treat that as "no known hazard".
func PeekModelType(path string) string {
	if strings.HasSuffix(path, ".gguf") {
		g, err := OpenGGUFMmap(path)
		if err != nil {
			return ""
		}
		defer g.Close()
		arch, _ := g.Str("general.architecture")
		return arch
	}
	raw, err := os.ReadFile(filepath.Join(path, "config.json"))
	if err != nil {
		return ""
	}
	var c struct {
		ModelType string `json:"model_type"`
	}
	if json.Unmarshal(raw, &c) != nil {
		return ""
	}
	return c.ModelType
}

// ActQuantGroup is the activation quantization group this model was loaded with
// (Options.ActQuantGroup): 0 = one scale per activation vector, 32 = one per 32 inputs.
func (m *Model) ActQuantGroup() int { return m.opts.ActQuantGroup }
