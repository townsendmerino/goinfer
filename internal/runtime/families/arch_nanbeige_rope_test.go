package families

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder/config"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

func nanbeigeTestConfig() *Config {
	return &Config{
		ModelType: "nanbeige", VocabSize: 128, HiddenDim: 32, NumLayers: 2, NumHeads: 4, NumKVHeads: 2, HeadDim: 8,
		IntermediateDim: 64, RMSNormEps: 1e-5, RoPEGlobalBase: 1.2e8, LoopConfig: config.LoopConfig{NumLoops: 2}, HiddenAct: "silu",
	}
}

// Nanbeige's rotary embedding reads linear rope_scaling (positions divided by factor), in the flat rope_scaling object or in
// transformers' rope_parameters; a resolved architecture carries it rather than dropping it. dynamic is refused by name.
func TestNanbeigeArchitecture_ropeScaling(t *testing.T) {
	flat := nanbeigeTestConfig()
	flat.RopeScaling = json.RawMessage(`{"type":"linear","factor":4.0}`)
	nested := nanbeigeTestConfig()
	nested.RoPEGlobalBase = 0
	nested.RopeParameters = json.RawMessage(`{"rope_type":"linear","rope_theta":5e7,"factor":4.0}`)
	for _, tc := range []struct {
		name     string
		cfg      *Config
		wantBase float64
	}{{"rope_scaling", flat, 1.2e8}, {"rope_parameters", nested, 5e7}} {
		a, _, err := Resolve(tc.cfg)
		if err != nil {
			t.Fatalf("%s: Resolve: %v", tc.name, err)
		}
		if a.RoPEScaling == nil || a.RoPEScaling.Kind != rope.ScaleLinear || a.RoPEScaling.Factor != 4 {
			t.Errorf("%s: RoPEScaling = %+v, want linear factor 4", tc.name, a.RoPEScaling)
		}
		if a.RoPEGlobalBase != tc.wantBase || a.RoPELocalBase != tc.wantBase {
			t.Errorf("%s: RoPE bases = %v/%v, want %v", tc.name, a.RoPEGlobalBase, a.RoPELocalBase, tc.wantBase)
		}
	}

	plain, _, err := Resolve(nanbeigeTestConfig())
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if plain.RoPEScaling != nil {
		t.Errorf("no rope_scaling: RoPEScaling = %+v, want nil", plain.RoPEScaling)
	}

	dyn := nanbeigeTestConfig()
	dyn.RopeScaling = json.RawMessage(`{"type":"dynamic","factor":2.0}`)
	if _, _, err := Resolve(dyn); err == nil || !strings.Contains(err.Error(), `rope type "dynamic"`) {
		t.Errorf("dynamic rope_scaling: err = %v, want a refusal naming it", err)
	}
}
