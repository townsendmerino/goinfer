package families

import (
	"strings"
	"testing"
)

// miniCPM5Cfg is a small valid minicpm5_moe config: 4 layers, the first dense, 8 routed experts.
func miniCPM5Cfg() *Config {
	return &Config{
		ModelType: "minicpm5_moe", HiddenDim: 32, NumLayers: 4, NumHeads: 4, NumKVHeads: 2, HeadDim: 8,
		VocabSize: 128, IntermediateDim: 64, MoeIntermediateSize: 16, RMSNormEps: 1e-6,
		NRoutedExperts: 8, NSharedExperts: 1, NumExpertsPerTok: 2, FirstKDenseReplace: 1,
	}
}

// TestMiniCPM5_groupRouting: n_group and topk_group reach the MoE descriptor (HF's MiniCPM5MoeTopkRouter limits selection to
// the topk_group best of n_group groups, each scored by its two best experts), and a topk_group out of range or an n_group
// that does not divide the experts is refused.
func TestMiniCPM5_groupRouting(t *testing.T) {
	cfg := miniCPM5Cfg()
	cfg.NGroup, cfg.TopkGroup = 4, 2
	a, _, err := Resolve(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if a.MoE.NGroup != 4 || a.MoE.TopkGroup != 2 || a.MoE.GroupMaxScore {
		t.Errorf("MoE group routing = NGroup %d TopkGroup %d GroupMaxScore %v, want 4, 2, false", a.MoE.NGroup, a.MoE.TopkGroup, a.MoE.GroupMaxScore)
	}
	for _, bad := range []struct{ nGroup, topkGroup int }{{4, 5}, {4, 0}, {3, 1}} {
		cfg := miniCPM5Cfg()
		cfg.NGroup, cfg.TopkGroup = bad.nGroup, bad.topkGroup
		if _, _, err := Resolve(cfg); err == nil {
			t.Errorf("n_group %d topk_group %d: resolved, want a refusal", bad.nGroup, bad.topkGroup)
		}
	}
}

// TestMiniCPM5_mlpLayerTypes: a config re-saved by transformers 5 carries mlp_layer_types and no first_k_dense_replace; the
// dense prefix comes from it, and a dense layer after a sparse one is refused.
func TestMiniCPM5_mlpLayerTypes(t *testing.T) {
	cfg := miniCPM5Cfg()
	cfg.FirstKDenseReplace = 0
	cfg.MlpLayerTypes = []string{"dense", "dense", "sparse", "sparse"}
	a, _, err := Resolve(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if a.FirstKDense != 2 {
		t.Errorf("FirstKDense = %d, want 2 from mlp_layer_types", a.FirstKDense)
	}
	cfg.MlpLayerTypes = []string{"dense", "sparse", "dense", "sparse"}
	if _, _, err := Resolve(cfg); err == nil || !strings.Contains(err.Error(), "mlp_layer_types") {
		t.Errorf("non-prefix dense layer: err = %v, want an mlp_layer_types refusal", err)
	}
}

// TestMiniCPM5_schemaInterleavesQGate: the minicpm5_moe schema marks q_proj as per-head [query ‖ gate], the flag the
// safetensors loader splits on; GLM-4-MoE, whose tensor names it shares, does not.
func TestMiniCPM5_schemaInterleavesQGate(t *testing.T) {
	_, s, err := Resolve(miniCPM5Cfg())
	if err != nil {
		t.Fatal(err)
	}
	if !s.QGateInterleaved || Glm4MoETensorSchema.QGateInterleaved {
		t.Errorf("QGateInterleaved: minicpm5_moe %v, glm4_moe %v; want true, false", s.QGateInterleaved, Glm4MoETensorSchema.QGateInterleaved)
	}
}
