package families

import (
	"math"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// validGemma3Config is a tiny but ValidateAssumptions-clean gemma3 config for
// descriptor tests (no checkpoint needed).
func validGemma3Config() *Config {
	return &Config{
		ModelType: "gemma3_text", VocabSize: 100, HiddenDim: 8, NumLayers: 2,
		NumHeads: 2, NumKVHeads: 1, HeadDim: 4, IntermediateDim: 16, RMSNormEps: 1e-6,
		RoPELocalBase: 10000, RoPEGlobalBase: 1000000, SlidingWindow: 512,
		SlidingWindowPattern: 6, QueryPreAttnScalar: 4, HiddenActivation: "gelu_pytorch_tanh",
	}
}

func TestResolveArchitecture_gemma3(t *testing.T) {
	a, _, err := Resolve(validGemma3Config())
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	checks := []struct {
		name string
		got  any
		want any
	}{
		{"Name", a.Name, "gemma3"},
		{"Norm", a.Norm, darch.NormRMS},
		{"RMSAddOne", a.RMSAddOne, true},
		{"NormPlacement", a.NormPlacement, darch.NormSandwich4},
		{"Act", a.Act, darch.ActGeluTanh},
		{"QKNorm", a.QKNorm, true},
		{"TiedLMHead", a.TiedLMHead, true},
		{"AttnScale", a.AttnScale, 0.5},                 // 4^-0.5
		{"EmbedScale", a.EmbedScale, math.Sqrt(8)},      // √hidden
		{"FinalLogitSoftcap", a.FinalLogitSoftcap, 0.0}, // Gemma 3 = none
	}
	for _, c := range checks {
		if c.got != c.want {
			t.Errorf("%s = %v, want %v", c.name, c.got, c.want)
		}
	}
	if b := a.RoPEBase(0); b != 10000 { // layer 0 is local under pattern 6
		t.Errorf("ropeBase(0) = %v, want local 10000", b)
	}
}
