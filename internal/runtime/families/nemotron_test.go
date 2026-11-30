package families

import (
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// TestNemotron_descriptor checks the nemotron_h adapter resolves the single-op-block
// seams from config alone: per-layer kind (mamba | attention | mlp), no RoPE, relu²
// non-gated MLP, plain RMSNorm, no multipliers.
func TestNemotron_descriptor(t *testing.T) {
	cfg := &Config{
		ModelType: "nemotron_h", HiddenDim: 64, NumLayers: 5, NumHeads: 4, NumKVHeads: 2, HeadDim: 16,
		VocabSize: 256, IntermediateDim: 128, LayerNormEpsilon: 1e-5,
		MambaNumHeads: 8, MambaHeadDim: 8, SSMStateSize: 16, NGroups: 1, ConvKernel: 4,
		LayersBlockType: []string{"mamba", "attention", "mlp", "mamba", "attention"},
	}
	arch, schema, err := Resolve(cfg)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if schema != &NemotronTensorSchema || arch.Nemotron == nil {
		t.Fatalf("schema/nemotron mismatch")
	}
	want := []uint8{archparts.NemoMamba, archparts.NemoAttn, archparts.NemoMLP, archparts.NemoMamba, archparts.NemoAttn}
	for i, k := range want {
		if arch.Nemotron.BlockKind[i] != k {
			t.Errorf("blockKind[%d]=%d, want %d", i, arch.Nemotron.BlockKind[i], k)
		}
	}
	if arch.Act != darch.ActReLU2 || !arch.NonGatedMLP {
		t.Errorf("Act=%v NonGatedMLP=%v, want ReLU2/true", arch.Act, arch.NonGatedMLP)
	}
	if arch.RotaryDim != 0 || arch.QKNorm || arch.QKVBias {
		t.Errorf("NoPE/plain attention expected: RotaryDim=%d QKNorm=%v QKVBias=%v", arch.RotaryDim, arch.QKNorm, arch.QKVBias)
	}
	if arch.LogitScale != 0 {
		t.Errorf("Nemotron has no logit scaling, got %v", arch.LogitScale)
	}
}
