package families

import (
	"encoding/json"
	"testing"
)

// TestGlm4Moe_descriptor checks the glm4_moe adapter resolves the GLM-specific
// seams from config alone (no checkpoint): DeepSeek-style routing flags, the dense
// prefix, partial RoPE, QK-norm, and the ungated shared expert.
func TestGlm4Moe_descriptor(t *testing.T) {
	cfg := &Config{
		ModelType: "glm4_moe", HiddenDim: 64, NumLayers: 3, NumHeads: 4,
		NumKVHeads: 2, HeadDim: 16, VocabSize: 256, IntermediateDim: 128,
		RMSNormEps: 1e-6, NRoutedExperts: 8, NumExpertsPerTok: 2, NSharedExperts: 1,
		MoeIntermediateSize: 32, FirstKDenseReplace: 1, RoutedScalingFactor: 1.0,
		UseQKNorm: true, PartialRotaryFactor: 0.5,
		RopeParameters: json.RawMessage(`{"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":0.5}`),
	}
	arch, schema, err := Resolve(cfg)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if schema != &Glm4MoETensorSchema {
		t.Fatalf("schema = %p, want Glm4MoETensorSchema", schema)
	}
	if arch.MoE == nil {
		t.Fatal("MoE descriptor nil")
	}
	if !arch.MoE.RouterSigmoid || !arch.MoE.SharedUngated {
		t.Errorf("RouterSigmoid=%v SharedUngated=%v, want both true", arch.MoE.RouterSigmoid, arch.MoE.SharedUngated)
	}
	if arch.MoE.NumExperts != 8 || arch.MoE.TopK != 2 {
		t.Errorf("experts=%d topk=%d, want 8/2", arch.MoE.NumExperts, arch.MoE.TopK)
	}
	if want := 1 * 32; arch.MoE.SharedIntermediateDim != want {
		t.Errorf("SharedIntermediateDim=%d, want %d (n_shared × moe_inter)", arch.MoE.SharedIntermediateDim, want)
	}
	if arch.FirstKDense != 1 {
		t.Errorf("FirstKDense=%d, want 1", arch.FirstKDense)
	}
	if !arch.QKNorm || arch.QKVBias {
		t.Errorf("QKNorm=%v QKVBias=%v, want true/false", arch.QKNorm, arch.QKVBias)
	}
	if want := int(0.5 * 16); arch.RotaryDim != want {
		t.Errorf("RotaryDim=%d, want %d (partial_rotary · head_dim)", arch.RotaryDim, want)
	}
	if arch.RoPEGlobalBase != 10000 {
		t.Errorf("RoPEGlobalBase=%v, want 10000 (from rope_parameters)", arch.RoPEGlobalBase)
	}
}
