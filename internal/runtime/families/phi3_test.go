package families

import (
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// TestPhi3_descriptor checks the phi3 adapter resolves the llama-like descriptor: RMSNorm
// no-offset, Pre2, SwiGLU, no QK-norm, no bias, full rotary (no partial_rotary_factor),
// single-base RoPE, untied head finalized at load.
func TestPhi3_descriptor(t *testing.T) {
	cfg := &Config{
		ModelType: "phi3", HiddenDim: 64, NumLayers: 3, NumHeads: 4, NumKVHeads: 2,
		VocabSize: 128, IntermediateDim: 128, RMSNormEps: 1e-5, RoPEGlobalBase: 10000,
	}
	arch, schema, err := Resolve(cfg)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if schema != &Phi3TensorSchema {
		t.Fatalf("schema mismatch")
	}
	if arch.Name != "phi3" || arch.Norm != darch.NormRMS || arch.RMSAddOne || arch.NormPlacement != darch.NormPre2 {
		t.Errorf("descriptor wrong: %+v", arch)
	}
	if arch.QKNorm || arch.QKVBias || arch.MoE != nil {
		t.Errorf("phi3 dense: QKNorm=%v QKVBias=%v MoE=%v", arch.QKNorm, arch.QKVBias, arch.MoE != nil)
	}
	if arch.HeadDim != 16 || arch.RotaryDim != 0 { // 64/4=16; full rotary
		t.Errorf("HeadDim=%d RotaryDim=%d, want 16/0", arch.HeadDim, arch.RotaryDim)
	}
}
