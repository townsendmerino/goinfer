package families

import (
	"encoding/json"
	"math"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/decoder/config"
)

func TestGlmOcr_realConfig(t *testing.T) {
	// testdata/glm_ocr_real_config.json is zai-org/GLM-OCR's config.json byte for byte, revision
	// 2e85a62840ccac27daa451df36c736c4636b8628.
	cfg, err := config.Load(os.DirFS("../../../testdata"), "glm_ocr_real_config.json")
	if err != nil {
		t.Fatalf("config.Load: %v", err)
	}
	if cfg.ModelType != "glm_ocr" {
		t.Fatalf("ModelType = %q, want the wrapper's top-level \"glm_ocr\" (text_config says glm_ocr_text; top-level must win)", cfg.ModelType)
	}
	arch, schema, err := Resolve(cfg)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if schema != &GlmOcrTensorSchema {
		t.Fatalf("schema = %p, want GlmOcrTensorSchema", schema)
	}
	checks := []struct {
		name      string
		got, want any
	}{
		{"Name", arch.Name, "glm_ocr"},
		{"HiddenDim", arch.HiddenDim, 1536},
		{"NumLayers (MTP layer excluded)", arch.NumLayers, 16},
		{"NumHeads", arch.NumHeads, 16},
		{"NumKVHeads", arch.NumKVHeads, 8},
		{"HeadDim (explicit, hidden/heads would be 96)", arch.HeadDim, 128},
		{"IntermediateDim", arch.IntermediateDim, 4608},
		{"VocabSize", arch.VocabSize, 59392},
		{"Norm", arch.Norm, darch.NormRMS},
		{"RMSAddOne", arch.RMSAddOne, false},
		{"NormEps", arch.NormEps, 1e-5},
		{"NormPlacement", arch.NormPlacement, darch.NormSandwich4},
		{"Act", arch.Act, darch.ActSiLU},
		{"NonGatedMLP", arch.NonGatedMLP, false},
		{"MoE", arch.MoE == nil, true},
		{"QKVBias", arch.QKVBias, false},
		{"OutBias", arch.OutBias, false},
		{"QKNorm", arch.QKNorm, false},
		{"AttnScale (128^-0.5)", arch.AttnScale, math.Pow(128, -0.5)},
		{"SlidingWindow", arch.SlidingWindow, 0},
		{"RoPEGlobalBase", arch.RoPEGlobalBase, 10000.0},
		{"RoPELocalBase", arch.RoPELocalBase, 10000.0},
		{"RotaryDim (partial_rotary_factor 1.0)", arch.RotaryDim, 128},
		{"MRopeSection", arch.MRopeSection, []int{16, 24, 24}},
		{"MRopeInterleaved (contiguous layout)", arch.MRopeInterleaved, false},
		{"ropeInterleave (pairwise)", arch.RoPEInterleave, true},
		{"EmbedScale", arch.EmbedScale, 0.0},
		{"len(inv-freq table) = head_dim/2", len(arch.RoPEInvFreq(0)), 64},
		{"EOSIDs", cfg.EOSIDs(), []int{59246, 59253}},
	}
	for _, c := range checks {
		if !reflect.DeepEqual(c.got, c.want) {
			t.Errorf("%s = %v, want %v", c.name, c.got, c.want)
		}
	}
	// Same config under the text decoder's own model_type resolves identically.
	cfg2, _ := config.Load(os.DirFS("../../../testdata"), "glm_ocr_real_config.json")
	cfg2.ModelType = "glm_ocr_text"
	arch2, _, err := Resolve(cfg2)
	if err != nil || arch2.HeadDim != 128 || !reflect.DeepEqual(arch2.MRopeSection, []int{16, 24, 24}) {
		t.Errorf("model_type glm_ocr_text: arch=%+v err=%v", arch2, err)
	}
	if got, want := arch.ResidentFeatures(), []darch.ResidentFeature{darch.FeatPairwiseMRoPE, darch.FeatPairwiseRoPE, darch.FeatSandwichNorm}; !slices.Equal(got, want) {
		t.Errorf("residentFeatures = %v, want %v", got, want)
	}
}

// TestGlmOcr_configRejects: the adapter refuses configs it does not implement rather than computing
// something else with them.
func TestGlmOcr_configRejects(t *testing.T) {
	base := func() *Config {
		cfg, err := config.Load(os.DirFS("../../../testdata"), "glm_ocr_real_config.json")
		if err != nil {
			t.Fatal(err)
		}
		return cfg
	}
	for _, tc := range []struct {
		name string
		mut  func(c *Config)
		want string
	}{
		{"bias", func(c *Config) { c.AttentionBias = true }, "attention_bias"},
		{"act", func(c *Config) { c.HiddenAct = "gelu" }, "hidden_act"},
		{"section sum", func(c *Config) {
			c.RopeParameters = json.RawMessage(`{"rope_type":"default","rope_theta":10000,"mrope_section":[8,12,12]}`)
		}, "sums to 32, want head_dim/2 = 64"},
		{"no section", func(c *Config) {
			c.RopeParameters = json.RawMessage(`{"rope_type":"default","rope_theta":10000}`)
		}, "mrope_section"},
		{"partial rotary", func(c *Config) {
			c.RopeParameters = json.RawMessage(`{"rope_type":"default","rope_theta":10000,"partial_rotary_factor":0.5,"mrope_section":[16,24,24]}`)
		}, "partial_rotary_factor"},
		{"interleaved layout", func(c *Config) {
			c.RopeParameters = json.RawMessage(`{"rope_type":"default","rope_theta":10000,"mrope_interleaved":true,"mrope_section":[16,24,24]}`)
		}, "mrope_interleaved"},
		{"no rope", func(c *Config) { c.RopeParameters = nil }, "rope_parameters"},
		{"scaled rope", func(c *Config) {
			c.RopeParameters = json.RawMessage(`{"rope_type":"linear","factor":2.0,"rope_theta":10000,"mrope_section":[16,24,24]}`)
		}, "scaling"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := base()
			tc.mut(c)
			_, _, err := Resolve(c)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want one containing %q", err, tc.want)
			}
		})
	}
}
