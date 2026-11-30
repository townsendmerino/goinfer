package families

import (
	"encoding/json"
	"testing"
)

// TestLlama4_descriptor checks the llama4_text adapter resolves the iRoPE seams from config:
// per-layer RoPE/NoPE (no_rope_layers), per-layer dense/MoE (moe_layers), top-1 sigmoid
// routing + ungated shared expert, parameter-free L2 QK-norm flag, attn-temperature params,
// and the dense-vs-expert width split (intermediate_size_mlp vs intermediate_size).
func TestLlama4_descriptor(t *testing.T) {
	cfg := &Config{
		ModelType: "llama4_text", HiddenDim: 64, NumLayers: 4, NumHeads: 8, NumKVHeads: 4, HeadDim: 8,
		VocabSize: 128, IntermediateDim: 128, IntermediateSizeMLP: 192, RMSNormEps: 1e-5,
		NumLocalExperts: 4, NumExpertsPerTok: 1, MoeLayers: []int{1, 3}, NoRopeLayers: []int{1, 1, 0, 1},
		UseQKNorm: true, AttnTemperatureTuning: true, FloorScale: 4, AttnScaleL4: 0.1,
		RopeParameters: json.RawMessage(`{"rope_theta":10000.0,"rope_type":"default"}`),
	}
	arch, schema, err := Resolve(cfg)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if schema != &Llama4TensorSchema || arch.Llama4 == nil {
		t.Fatalf("schema/llama4 mismatch")
	}
	lp := arch.Llama4
	if got := []bool{lp.UseRope[0], lp.UseRope[1], lp.UseRope[2], lp.UseRope[3]}; got[2] != false || !got[0] || !got[1] || !got[3] {
		t.Errorf("useRope = %v, want layer 2 NoPE", got)
	}
	if !lp.IsMoE[1] || !lp.IsMoE[3] || lp.IsMoE[0] || lp.IsMoE[2] {
		t.Errorf("isMoE = %v, want layers 1,3", lp.IsMoE)
	}
	if !lp.UseQKNorm || !lp.AttnTemp || lp.FloorScale != 4 || lp.AttnScale != 0.1 {
		t.Errorf("iRoPE params wrong: %+v", lp)
	}
	if !arch.MoE.RouterSigmoid || arch.MoE.NormTopKProb || !arch.MoE.SharedUngated || arch.MoE.RoutedScale != 1 {
		t.Errorf("MoE routing wrong: %+v", arch.MoE)
	}
	if arch.IntermediateDim != 192 || arch.MoE.IntermediateDim != 128 || arch.MoE.SharedIntermediateDim != 128 {
		t.Errorf("width split wrong: dense=%d expert=%d shared=%d", arch.IntermediateDim, arch.MoE.IntermediateDim, arch.MoE.SharedIntermediateDim)
	}
}
