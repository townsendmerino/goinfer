package families

import (
	"encoding/json"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

func hunyuanTestConfig(modelType string, headDim int) *Config {
	cfg := &Config{
		ModelType: modelType, VocabSize: 128, HiddenDim: 4 * headDim, NumLayers: 2, NumHeads: 4, NumKVHeads: 2,
		HeadDim: headDim, IntermediateDim: 32, RMSNormEps: 1e-5, RoPEGlobalBase: 10000, HiddenAct: "silu",
	}
	if modelType == "hunyuan_v1_moe" {
		cfg.NumExperts, cfg.NumExpertsPerTok, cfg.NSharedExperts = 4, 2, 1
	}
	return cfg
}

// The released Hunyuan-V1 configs set a "dynamic" rope object with alpha, which rescales the RoPE base to
// theta·alpha^(head_dim/(head_dim-2)) for both model types, in the legacy rope_scaling spelling they ship and in the
// rope_parameters spelling transformers 5 writes. The tables the forward pass rotates with follow the rescaled base.
func TestHunyuanV1_ropeAlphaRescalesBase(t *testing.T) {
	const released = `{"alpha":1000.0,"beta_fast":32,"beta_slow":1,"factor":1.0,"mscale":1.0,"mscale_all_dim":1.0,"type":"dynamic"}`
	cases := []struct {
		name, modelType     string
		headDim             int
		scaling, parameters string
		want                float64
	}{
		{"dense, released rope_scaling", "hunyuan_v1_dense", 128, released, "", 1e4 * math.Pow(1000, 128.0/126.0)},
		{"dense, Hunyuan-MT alpha", "hunyuan_v1_dense", 128, `{"alpha":100000.0,"factor":1.0,"type":"dynamic"}`, "", 1e4 * math.Pow(100000, 128.0/126.0)},
		{"dense, small head", "hunyuan_v1_dense", 16, released, "", 1e4 * math.Pow(1000, 16.0/14.0)},
		{"dense, rope_parameters", "hunyuan_v1_dense", 16, "",
			`{"alpha":1000.0,"factor":1.0,"type":"dynamic","rope_type":"dynamic","rope_theta":5000.0}`, 5e3 * math.Pow(1000, 16.0/14.0)},
		{"moe, released rope_scaling", "hunyuan_v1_moe", 128, released, "", 1e4 * math.Pow(1000, 128.0/126.0)},
		{"moe, rope_parameters", "hunyuan_v1_moe", 16, "",
			`{"alpha":1000.0,"factor":1.0,"rope_type":"dynamic","rope_theta":10000.0}`, 1e4 * math.Pow(1000, 16.0/14.0)},
		{"dynamic without alpha", "hunyuan_v1_dense", 16, `{"factor":1.0,"type":"dynamic"}`, "", 1e4},
		{"alpha zero", "hunyuan_v1_dense", 16, `{"alpha":0,"factor":1.0,"type":"dynamic"}`, "", 1e4},
		{"alpha on a default rope object", "hunyuan_v1_dense", 16, "", `{"alpha":1000.0,"rope_type":"default","rope_theta":10000.0}`, 1e4},
		{"no rope object", "hunyuan_v1_moe", 16, "", "", 1e4},
	}
	for _, tc := range cases {
		cfg := hunyuanTestConfig(tc.modelType, tc.headDim)
		if tc.scaling != "" {
			cfg.RopeScaling = json.RawMessage(tc.scaling)
		}
		if tc.parameters != "" {
			cfg.RopeParameters = json.RawMessage(tc.parameters)
		}
		a, _, err := Resolve(cfg)
		if err != nil {
			t.Errorf("%s: Resolve: %v", tc.name, err)
			continue
		}
		if a.RoPEGlobalBase != tc.want || a.RoPELocalBase != tc.want {
			t.Errorf("%s: RoPE base global %v local %v, want %v", tc.name, a.RoPEGlobalBase, a.RoPELocalBase, tc.want)
		}
		if a.RoPEScaling != nil {
			t.Errorf("%s: RoPEScaling = %+v, want none (alpha lives in the base)", tc.name, a.RoPEScaling)
		}
		if want := rope.ComputeInvFreq(tc.want, tc.headDim, nil); !slices.Equal(a.RoPEInvFreqGlobal, want) {
			t.Errorf("%s: the global inv_freq table is not the table of base %v", tc.name, tc.want)
		}
	}
}

// A config that resolves twice gives the same base: the rescale reads the config and writes only the architecture.
func TestHunyuanV1_ropeAlphaLeavesConfigAlone(t *testing.T) {
	cfg := hunyuanTestConfig("hunyuan_v1_dense", 16)
	cfg.RopeScaling = json.RawMessage(`{"alpha":1000.0,"factor":1.0,"type":"dynamic"}`)
	first, _, err := Resolve(cfg)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	second, _, err := Resolve(cfg)
	if err != nil {
		t.Fatalf("second Resolve: %v", err)
	}
	if cfg.RoPEGlobalBase != 10000 || first.RoPEGlobalBase != second.RoPEGlobalBase {
		t.Errorf("config base %v, architecture base %v then %v: want 10000 and two equal bases", cfg.RoPEGlobalBase, first.RoPEGlobalBase, second.RoPEGlobalBase)
	}
}

func TestHunyuanV1_ropeAlphaRefusals(t *testing.T) {
	for _, tc := range []struct {
		name    string
		headDim int
		scaling string
		want    string
	}{
		{"negative alpha", 16, `{"alpha":-2.0,"factor":1.0,"type":"dynamic"}`, "alpha must be finite and positive"},
		{"head_dim 2", 2, `{"alpha":1000.0,"factor":1.0,"type":"dynamic"}`, "head_dim over 2"},
		{"alpha of the wrong type", 16, `{"alpha":"big","type":"dynamic"}`, "rope_parameters"},
	} {
		cfg := hunyuanTestConfig("hunyuan_v1_dense", tc.headDim)
		cfg.RopeScaling = json.RawMessage(tc.scaling)
		if _, _, err := Resolve(cfg); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: Resolve error = %v, want it to contain %q", tc.name, err, tc.want)
		}
	}
}
