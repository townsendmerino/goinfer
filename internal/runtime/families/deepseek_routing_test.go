package families

import "testing"

// topk_method reaches the MoE descriptor: DeepSeek-V2/V2.5's group_limited_greedy scores a group by its best expert, and
// V3's noaux_tc, or a config that names no method, by the sum of its best two.
func TestDeepseek_topkMethodSetsGroupScore(t *testing.T) {
	mk := func(method string) *Config {
		return &Config{
			ModelType: "deepseek_v2", HiddenDim: 64, NumLayers: 3, NumHeads: 4, NumKVHeads: 4,
			VocabSize: 128, IntermediateDim: 128, MoeIntermediateSize: 32, RMSNormEps: 1e-6,
			KVLoRARank: 16, QKNopeHeadDim: 16, QKRopeHeadDim: 8, VHeadDim: 16,
			NRoutedExperts: 8, NSharedExperts: 2, NumExpertsPerTok: 2, FirstKDenseReplace: 1,
			NGroup: 4, TopkGroup: 2, ScoringFunc: "softmax", TopkMethod: method,
			RoPEGlobalBase: 10000.0,
		}
	}
	for method, want := range map[string]bool{"group_limited_greedy": true, "noaux_tc": false, "": false} {
		a, _, err := Resolve(mk(method))
		if err != nil {
			t.Fatalf("Resolve %q: %v", method, err)
		}
		if a.MoE.GroupMaxScore != want || a.MoE.NGroup != 4 || a.MoE.TopkGroup != 2 {
			t.Errorf("topk_method %q: MoE %+v, want GroupMaxScore %v over 4 groups keeping 2", method, *a.MoE, want)
		}
	}
}
