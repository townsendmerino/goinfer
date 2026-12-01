package families

import (
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// TestNemotron3NanoMoE_descriptor checks the nemotron_h adapter resolves a FOURTH
// block kind (moe) from the real released spelling — hybrid_override_pattern's "E"
// character, not layers_block_type's "moe" string (every released NemotronH
// checkpoint carries the former, per TestNemotron_descriptor's own precedent) — and
// that arch.MoE is populated from the real Nemotron 3 Nano config field names,
// including the one field verified NOT to alias an existing one:
// moe_shared_expert_intermediate_size is its own field, not
// NSharedExperts*MoeIntermediateSize (DeepSeek's derivation), because the real
// checkpoint ships n_shared_experts=1, moe_intermediate_size=1856 but
// moe_shared_expert_intermediate_size=3712 — 2x, not 1x.
func TestNemotron3NanoMoE_descriptor(t *testing.T) {
	cfg := &Config{
		ModelType: "nemotron_h", HiddenDim: 64, NumHeads: 4, NumKVHeads: 2, HeadDim: 16,
		VocabSize: 256, IntermediateDim: 128, LayerNormEpsilon: 1e-5,
		MambaNumHeads: 8, MambaHeadDim: 8, SSMStateSize: 16, NGroups: 1, ConvKernel: 4,
		HybridOverridePattern: "M*E",
		NRoutedExperts:        4, NumExpertsPerTok: 2, MoeIntermediateSize: 8,
		NSharedExperts: 1, MoeSharedExpertIntermediateSize: 16, // 2x MoeIntermediateSize, deliberately NOT 1x
		RoutedScalingFactor: 2.5, NGroup: 1, TopkGroup: 1,
	}
	arch, schema, err := Resolve(cfg)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if schema != &NemotronTensorSchema || arch.Nemotron == nil {
		t.Fatalf("schema/nemotron mismatch")
	}
	want := []uint8{archparts.NemoMamba, archparts.NemoAttn, archparts.NemoMoE}
	for i, k := range want {
		if arch.Nemotron.BlockKind[i] != k {
			t.Errorf("blockKind[%d]=%d, want %d", i, arch.Nemotron.BlockKind[i], k)
		}
	}
	if arch.MoE == nil {
		t.Fatal("arch.MoE is nil, want populated (pattern has an moe block)")
	}
	m := arch.MoE
	switch {
	case m.NumExperts != 4:
		t.Errorf("NumExperts=%d, want 4", m.NumExperts)
	case m.TopK != 2:
		t.Errorf("TopK=%d, want 2", m.TopK)
	case m.IntermediateDim != 8:
		t.Errorf("IntermediateDim=%d, want 8", m.IntermediateDim)
	case m.SharedIntermediateDim != 16:
		t.Errorf("SharedIntermediateDim=%d, want 16 (moe_shared_expert_intermediate_size, NOT NSharedExperts*MoeIntermediateSize=8)", m.SharedIntermediateDim)
	case !m.RouterSigmoid:
		t.Error("RouterSigmoid=false, want true (unconditional for nemotron_h, no scoring_func key exists)")
	case m.RoutedScale != 2.5:
		t.Errorf("RoutedScale=%v, want 2.5", m.RoutedScale)
	case !m.SharedUngated:
		t.Error("SharedUngated=false, want true (plain additive shared expert)")
	case m.NGroup != 1 || m.TopkGroup != 1:
		t.Errorf("NGroup=%d TopkGroup=%d, want 1/1", m.NGroup, m.TopkGroup)
	}
	// Plain (non-MoE) Nemotron-H must be completely unaffected: no "E" in the
	// pattern ⇒ arch.MoE stays nil, exactly as before this change.
	plainCfg := &Config{
		ModelType: "nemotron_h", HiddenDim: 64, NumHeads: 4, NumKVHeads: 2, HeadDim: 16,
		VocabSize: 256, IntermediateDim: 128, LayerNormEpsilon: 1e-5,
		MambaNumHeads: 8, MambaHeadDim: 8, SSMStateSize: 16, NGroups: 1, ConvKernel: 4,
		HybridOverridePattern: "M*-",
	}
	plainArch, _, err := Resolve(plainCfg)
	if err != nil {
		t.Fatalf("Resolve (plain): %v", err)
	}
	if plainArch.MoE != nil {
		t.Errorf("plain Nemotron-H got arch.MoE=%+v, want nil", plainArch.MoE)
	}
}
