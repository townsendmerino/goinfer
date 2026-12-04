package families

import (
	"encoding/json"
	"math"
	"testing"
)

// TestDeepseek_descriptor checks the deepseek_v3 adapter resolves the MLA + DeepSeekMoE
// seams from config alone: the split MLA head dims, the q-LoRA bottleneck, the latent
// width, sigmoid group-limited routing (n_group/topk_group + routed scaling), the ungated
// shared expert, and the first_k_dense_replace dense prefix.
func TestDeepseek_descriptor(t *testing.T) {
	cfg := &Config{
		ModelType: "deepseek_v3", HiddenDim: 64, NumLayers: 4, NumHeads: 4, NumKVHeads: 4,
		VocabSize: 128, IntermediateDim: 128, MoeIntermediateSize: 32, RMSNormEps: 1e-6,
		QLoRARank: 24, KVLoRARank: 16, QKNopeHeadDim: 16, QKRopeHeadDim: 8, VHeadDim: 16,
		NRoutedExperts: 8, NSharedExperts: 1, NumExpertsPerTok: 2, NGroup: 2, TopkGroup: 1,
		FirstKDenseReplace: 1, RoutedScalingFactor: 2.5,
		RopeParameters: json.RawMessage(`{"rope_theta":10000.0,"rope_type":"default"}`),
	}
	arch, schema, err := Resolve(cfg)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if schema != &DeepseekTensorSchema || arch.MLA == nil {
		t.Fatalf("schema/mla mismatch")
	}
	p := arch.MLA
	if p.QLoRARank != 24 || p.KVLoRARank != 16 || p.QKNopeHeadDim != 16 || p.QKRopeHeadDim != 8 || p.VHeadDim != 16 {
		t.Errorf("MLA dims wrong: %+v", p)
	}
	if p.QKHeadDim() != 24 || arch.HeadDim != 24 {
		t.Errorf("qk_head_dim=%d arch.HeadDim=%d, want 24", p.QKHeadDim(), arch.HeadDim)
	}
	if arch.RotaryDim != 8 {
		t.Errorf("RotaryDim=%d, want 8 (rope rotates only the rope-carrying dims)", arch.RotaryDim)
	}
	if !p.RoPEInterleave {
		t.Errorf("rope_interleave should default true (V3)")
	}
	if !arch.MoE.RouterSigmoid || arch.MoE.NGroup != 2 || arch.MoE.TopkGroup != 1 || !arch.MoE.SharedUngated {
		t.Errorf("MoE routing wrong: %+v", arch.MoE)
	}
	if arch.MoE.RoutedScale != 2.5 || arch.FirstKDense != 1 {
		t.Errorf("RoutedScale=%v FirstKDense=%d, want 2.5/1", arch.MoE.RoutedScale, arch.FirstKDense)
	}
}

// TestDeepseek_v2lite_descriptor checks the deepseek_v2 routing defaults differ from V3:
// softmax scoring (not sigmoid), no q-LoRA (V2-Lite drops it), n_group≤1 ⇒ plain top-k.
func TestDeepseek_v2lite_descriptor(t *testing.T) {
	cfg := &Config{
		ModelType: "deepseek_v2", HiddenDim: 64, NumLayers: 3, NumHeads: 4, NumKVHeads: 4,
		VocabSize: 128, IntermediateDim: 128, MoeIntermediateSize: 32, RMSNormEps: 1e-6,
		QLoRARank: 0, KVLoRARank: 16, QKNopeHeadDim: 16, QKRopeHeadDim: 8, VHeadDim: 16,
		NRoutedExperts: 8, NSharedExperts: 2, NumExpertsPerTok: 2, FirstKDenseReplace: 1,
		RoPEGlobalBase: 10000.0,
	}
	arch, _, err := Resolve(cfg)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if arch.MLA.QLoRARank != 0 {
		t.Errorf("V2-Lite should have no q-LoRA, got %d", arch.MLA.QLoRARank)
	}
	if arch.MoE.RouterSigmoid {
		t.Errorf("V2 should use softmax scoring, not sigmoid")
	}
	if arch.MoE.NGroup > 1 {
		t.Errorf("V2-Lite has no group routing, got NGroup=%d", arch.MoE.NGroup)
	}
}

// TestDeepseek_yarnAttnScale checks the attention softmax scale under YaRN: DeepSeek's modeling code multiplies qk_head_dim^-0.5 by
// yarn_get_mscale(factor, mscale_all_dim)² when mscale_all_dim is set and non-zero, and leaves it plain otherwise.
func TestDeepseek_yarnAttnScale(t *testing.T) {
	plain := math.Pow(24, -0.5)
	m := 0.1*0.707*math.Log(40) + 1
	for _, tc := range []struct {
		name, scaling string
		want          float64
	}{
		{"mscale_all_dim", `{"type":"yarn","factor":40,"original_max_position_embeddings":4096,"mscale":0.707,"mscale_all_dim":0.707}`, plain * m * m},
		{"mscale only", `{"type":"yarn","factor":40,"original_max_position_embeddings":4096,"mscale":0.707}`, plain},
		{"zero mscale_all_dim", `{"type":"yarn","factor":40,"original_max_position_embeddings":4096,"mscale_all_dim":0}`, plain},
		{"factor 1", `{"type":"yarn","factor":1,"original_max_position_embeddings":4096,"mscale_all_dim":0.707}`, plain},
		{"no scaling", "", plain},
	} {
		cfg := &Config{
			ModelType: "deepseek_v2", HiddenDim: 64, NumLayers: 3, NumHeads: 4, NumKVHeads: 4,
			VocabSize: 128, IntermediateDim: 128, MoeIntermediateSize: 32, RMSNormEps: 1e-6,
			KVLoRARank: 16, QKNopeHeadDim: 16, QKRopeHeadDim: 8, VHeadDim: 16,
			NRoutedExperts: 8, NSharedExperts: 2, NumExpertsPerTok: 2, FirstKDenseReplace: 1,
			RoPEGlobalBase: 10000.0,
		}
		if tc.scaling != "" {
			cfg.RopeScaling = json.RawMessage(tc.scaling)
		}
		arch, _, err := Resolve(cfg)
		if err != nil {
			t.Fatalf("%s: Resolve: %v", tc.name, err)
		}
		if math.Abs(arch.AttnScale-tc.want) > 1e-12 {
			t.Errorf("%s: AttnScale=%v, want %v", tc.name, arch.AttnScale, tc.want)
		}
	}
}
