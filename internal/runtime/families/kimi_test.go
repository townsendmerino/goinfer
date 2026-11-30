package families

import (
	"encoding/json"
	"testing"
)

// TestKimi_descriptor checks the kimi_k2 model_type resolves to the DeepSeek MLA descriptor
// with V3-style routing — sigmoid + e_score_correction_bias, no group limiting (n_group=1),
// q-LoRA, the asymmetric MLA head dims — driven entirely by config (Kimi rides the
// deepseek_v3 path; the deltas vs V3 are scalars: more experts, fewer heads).
func TestKimi_descriptor(t *testing.T) {
	cfg := &Config{
		ModelType: "kimi_k2", HiddenDim: 64, NumLayers: 4, NumHeads: 8, NumKVHeads: 8,
		VocabSize: 128, IntermediateDim: 128, MoeIntermediateSize: 32, RMSNormEps: 1e-6,
		QLoRARank: 24, KVLoRARank: 16, QKNopeHeadDim: 16, QKRopeHeadDim: 8, VHeadDim: 16,
		NRoutedExperts: 16, NSharedExperts: 1, NumExpertsPerTok: 4, NGroup: 1, TopkGroup: 1,
		FirstKDenseReplace: 1, RoutedScalingFactor: 2.827, ScoringFunc: "sigmoid",
		RopeParameters: json.RawMessage(`{"rope_theta":50000.0,"rope_type":"default"}`),
	}
	arch, schema, err := Resolve(cfg)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if schema != &DeepseekTensorSchema || arch.MLA == nil {
		t.Fatalf("kimi_k2 should resolve to the deepseek MLA descriptor")
	}
	if !arch.MoE.RouterSigmoid || arch.MoE.NGroup > 1 || !arch.MoE.SharedUngated {
		t.Errorf("kimi routing wrong: sigmoid=%v nGroup=%d sharedUngated=%v", arch.MoE.RouterSigmoid, arch.MoE.NGroup, arch.MoE.SharedUngated)
	}
	if arch.MoE.RoutedScale != 2.827 || arch.MoE.NumExperts != 16 || arch.MoE.TopK != 4 {
		t.Errorf("kimi MoE scalars wrong: scale=%v experts=%d topk=%d", arch.MoE.RoutedScale, arch.MoE.NumExperts, arch.MoE.TopK)
	}
	if arch.MLA.QLoRARank != 24 || arch.MLA.QKHeadDim() != 24 {
		t.Errorf("kimi MLA dims wrong: qLoRA=%d qkHead=%d", arch.MLA.QLoRARank, arch.MLA.QKHeadDim())
	}
}

// TestKimi_routingDefault checks the sigmoid default fires for kimi_k2 even if a variant's
// config omits scoring_func (the silent-softmax-fallback gotcha — Kimi is always sigmoid).
func TestKimi_routingDefault(t *testing.T) {
	cfg := &Config{
		ModelType: "kimi_k2", HiddenDim: 64, NumLayers: 4, NumHeads: 8, NumKVHeads: 8,
		VocabSize: 128, IntermediateDim: 128, MoeIntermediateSize: 32, RMSNormEps: 1e-6,
		QLoRARank: 24, KVLoRARank: 16, QKNopeHeadDim: 16, QKRopeHeadDim: 8, VHeadDim: 16,
		NRoutedExperts: 16, NSharedExperts: 1, NumExpertsPerTok: 4, FirstKDenseReplace: 1,
		RoPEGlobalBase: 50000, // no ScoringFunc set
	}
	arch, _, err := Resolve(cfg)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if !arch.MoE.RouterSigmoid {
		t.Errorf("kimi_k2 must default to sigmoid routing when scoring_func is absent")
	}
}
