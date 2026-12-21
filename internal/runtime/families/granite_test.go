package families

import (
	"encoding/json"
	"testing"
)

// TestGranite_descriptor checks the granitemoehybrid adapter resolves the Granite
// seams from config alone: per-layer mamba/attention split, the four multipliers,
// MoE-on-every-layer with an ungated shared expert, attention scale = multiplier.
func TestGranite_descriptor(t *testing.T) {
	cfg := &Config{
		ModelType: "granitemoehybrid", HiddenDim: 64, NumLayers: 4, NumHeads: 4, NumKVHeads: 2,
		VocabSize: 256, IntermediateDim: 128, RMSNormEps: 1e-6,
		MambaNHeads: 8, MambaDHead: 16, MambaDState: 16, MambaDConv: 4, MambaNGroups: 1,
		NumLocalExperts: 8, NumExpertsPerTok: 2, SharedIntermediateSize: 128,
		LayerTypes:          []string{"mamba", "attention", "mamba", "mamba"},
		EmbeddingMultiplier: 12.0, AttentionMultiplier: 0.5, ResidualMultiplier: 0.22, LogitsScaling: 6.0,
		RopeParameters: json.RawMessage(`{"rope_type":"default","rope_theta":10000.0}`),
	}
	arch, schema, err := Resolve(cfg)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if schema != &GraniteTensorSchema {
		t.Fatalf("schema mismatch")
	}
	if !arch.IsMambaLayer(0) || arch.IsMambaLayer(1) || !arch.IsMambaLayer(2) {
		t.Errorf("layer kinds wrong: L0=%v L1=%v L2=%v", arch.IsMambaLayer(0), arch.IsMambaLayer(1), arch.IsMambaLayer(2))
	}
	if arch.Granite.EmbMul != 12 || arch.Granite.ResidMul != 0.22 {
		t.Errorf("multipliers EmbMul=%v ResidMul=%v", arch.Granite.EmbMul, arch.Granite.ResidMul)
	}
	if arch.AttnScale != 0.5 {
		t.Errorf("AttnScale=%v, want 0.5 (attention_multiplier)", arch.AttnScale)
	}
	if arch.LogitScale != 6 {
		t.Errorf("LogitScale=%v, want 6", arch.LogitScale)
	}
	if arch.MoE == nil || !arch.MoE.SharedUngated || !arch.MoE.NormTopKProb {
		t.Errorf("MoE config wrong: %+v", arch.MoE)
	}
}

func TestGraniteDense_residualMultiplier(t *testing.T) {
	cfg := &Config{
		ModelType:           "granite",
		HiddenDim:           1024,
		NumLayers:           28,
		NumHeads:            16,
		NumKVHeads:          4,
		VocabSize:           133800,
		IntermediateDim:     2048,
		RMSNormEps:          1e-5,
		RoPEGlobalBase:      10000000,
		EmbeddingMultiplier: 12,
		AttentionMultiplier: 0.015625,
		ResidualMultiplier:  0.263,
		LogitsScaling:       4,
	}
	arch, _, err := Resolve(cfg)
	if err != nil {
		t.Fatalf("Resolve(granite with residual_multiplier=0.263): %v", err)
	}
	if arch.Granite == nil || arch.Granite.ResidMul != float32(0.263) || arch.Granite.EmbMul != 12 {
		t.Fatalf("Granite params = %+v, want EmbMul=12 ResidMul=0.263", arch.Granite)
	}
	// Default residual_multiplier=1.0 leaves Granite nil so standard dense Granite stays on the uniform path.
	cfg.ResidualMultiplier = 1.0
	arch1, _, err := Resolve(cfg)
	if err != nil {
		t.Fatalf("Resolve(granite with residual_multiplier=1.0): %v", err)
	}
	if arch1.Granite != nil {
		t.Fatalf("expected Granite == nil for residual_multiplier=1.0, got %+v", arch1.Granite)
	}
}
