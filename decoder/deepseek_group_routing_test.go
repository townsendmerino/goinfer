package decoder

import (
	"strings"
	"testing"
)

// A DeepSeek-V2 config with group_limited_greedy routing has no resident router on any GPU backend (each scores a group by
// the sum of its best two experts, V3's rule), so admission keeps it on the CPU path, whose router implements it; the reason
// names the router. The same config with noaux_tc, or with one group, is not refused for its routing.
func TestAdmit_deepseekV2GroupLimitedGreedyStaysOnCPU(t *testing.T) {
	mk := func(method string, nGroup int) *Config {
		return &Config{
			ModelType: "deepseek_v2", HiddenDim: 64, NumLayers: 3, NumHeads: 4, NumKVHeads: 4,
			VocabSize: 128, IntermediateDim: 128, MoeIntermediateSize: 32, RMSNormEps: 1e-6,
			KVLoRARank: 16, QKNopeHeadDim: 16, QKRopeHeadDim: 8, VHeadDim: 16,
			NRoutedExperts: 8, NSharedExperts: 2, NumExpertsPerTok: 2, FirstKDenseReplace: 1,
			NGroup: nGroup, TopkGroup: 1, ScoringFunc: "softmax", TopkMethod: method,
			RoPEGlobalBase: 10000.0,
		}
	}
	routerGap := func(backend string, cfg *Config) string {
		t.Helper()
		a, _, err := resolveArchitecture(cfg)
		if err != nil {
			t.Fatalf("resolve: %v", err)
		}
		for _, g := range Admit(archAdmitFacts(a, backend)).Gates {
			if strings.Contains(g.Reason, "best expert") || strings.Contains(g.Reason, "moe-group-max") {
				return g.Reason
			}
		}
		return ""
	}
	for _, backend := range []string{"cuda", "metal", "webgpu"} {
		if why := routerGap(backend, mk("group_limited_greedy", 4)); why == "" {
			t.Errorf("%s: a group_limited_greedy config over 4 groups is admitted resident; its router scores groups by V3's rule", backend)
		}
		if why := routerGap(backend, mk("noaux_tc", 4)); why != "" {
			t.Errorf("%s: noaux_tc refused for its routing: %s", backend, why)
		}
		if why := routerGap(backend, mk("group_limited_greedy", 1)); why != "" {
			t.Errorf("%s: one group refused for its routing: %s", backend, why)
		}
	}
}
