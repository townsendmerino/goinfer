package families

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder/config"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// A negative dimension means nothing, and validateResolved does not check every width, so ValidateConfigBounds refuses
// it: a qwen3moe GGUF whose feed_forward_length wraps negative otherwise resolves with IntermediateDim < 0 and the decode
// scratch makes a negative-length slice at the first token.
func TestValidateConfigBounds_negativeDimensionsAreRefused(t *testing.T) {
	for name, tc := range map[string]struct {
		mutate func(*Config)
		names  string
	}{
		"intermediate_size":     {func(c *Config) { c.IntermediateDim = -1 }, "intermediate_size"},
		"moe_intermediate_size": {func(c *Config) { c.MoeIntermediateSize = -16 }, "moe_intermediate_size"},
		"num_hidden_layers":     {func(c *Config) { c.NumLayers = -2 }, "num_hidden_layers"},
		"vocab_size":            {func(c *Config) { c.VocabSize = -1 }, "vocab_size"},
		"per-layer ffn":         {func(c *Config) { c.FFNPerLayer = []int{8, -8} }, "feed_forward_length[1]"},
	} {
		t.Run(name, func(t *testing.T) {
			cfg := validLlamaConfig()
			tc.mutate(cfg)
			err := ValidateConfigBounds(cfg)
			if err == nil {
				t.Fatal("a negative dimension passed ValidateConfigBounds")
			}
			if !strings.Contains(err.Error(), tc.names) {
				t.Errorf("error %q does not name %q", err, tc.names)
			}
		})
	}
	if err := ValidateConfigBounds(validLlamaConfig()); err != nil {
		t.Fatalf("a valid config is refused: %v", err)
	}
}

// ministral3Config loads testdata/ministral3-tiny's config.json with its rope_parameters replaced.
func ministral3Config(t *testing.T, ropeParams map[string]any) *Config {
	t.Helper()
	raw, err := os.ReadFile("../../../testdata/ministral3-tiny/config.json")
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatal(err)
	}
	m["rope_parameters"] = ropeParams
	b, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := config.Load(os.DirFS(dir), "config.json")
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

// Ministral 3's query scale is 1 + beta·ln(1 + floor(pos/original_max_position_embeddings)): a beta with no positive
// divisor is NaN at position 0 and +Inf after it, so every logit would be NaN. Such a config is refused at Resolve; a
// beta with its divisor still resolves.
func TestMinistral3_attnTempBetaNeedsOrigMaxPos(t *testing.T) {
	_, _, err := Resolve(ministral3Config(t, map[string]any{"rope_theta": 1e6, "rope_type": "default", "llama_4_scaling_beta": 0.1}))
	if err == nil || !strings.Contains(err.Error(), "original_max_position_embeddings") {
		t.Fatalf("llama_4_scaling_beta without original_max_position_embeddings: got %v, want a refusal naming it", err)
	}
	a, _, err := Resolve(ministral3Config(t, map[string]any{"rope_theta": 1e6, "rope_type": "default",
		"llama_4_scaling_beta": 0.1, "original_max_position_embeddings": 8}))
	if err != nil {
		t.Fatalf("a beta with its divisor is refused: %v", err)
	}
	if a.AttnTempBeta != 0.1 || a.AttnTempOrigMaxPos != 8 {
		t.Errorf("resolved beta %v over %v, want 0.1 over 8", a.AttnTempBeta, a.AttnTempOrigMaxPos)
	}
}

// Mistral Small 4 ships under outer model_type "mistral3" with text_config.model_type "mistral4" (MLA + routed MoE).
// Resolve declines it by name rather than misrouting it to dense Ministral 3, while wrapped "ministral3" still resolves.
func TestMistral3_declinesWrappedMistral4(t *testing.T) {
	loadWrapped := func(innerType string) *Config {
		t.Helper()
		raw, err := os.ReadFile("../../../testdata/ministral3-tiny/config.json")
		if err != nil {
			t.Fatal(err)
		}
		var inner map[string]any
		if err := json.Unmarshal(raw, &inner); err != nil {
			t.Fatal(err)
		}
		inner["model_type"] = innerType
		b, err := json.Marshal(map[string]any{
			"model_type":  "mistral3",
			"text_config": inner,
		})
		if err != nil {
			t.Fatal(err)
		}
		dir := t.TempDir()
		if err := os.WriteFile(filepath.Join(dir, "config.json"), b, 0o644); err != nil {
			t.Fatal(err)
		}
		cfg, err := config.Load(os.DirFS(dir), "config.json")
		if err != nil {
			t.Fatal(err)
		}
		return cfg
	}
	_, _, err := Resolve(loadWrapped("mistral4"))
	if err == nil || !errors.Is(err, ErrUnsupportedModel) || !strings.Contains(err.Error(), "mistral4") {
		t.Fatalf("mistral3 wrapping mistral4: got %v, want ErrUnsupportedModel naming mistral4", err)
	}
	if _, _, err := Resolve(loadWrapped("ministral3")); err != nil {
		t.Fatalf("mistral3 wrapping ministral3: got %v, want nil", err)
	}
}

// Llama 4's NoPE layers scale the query by log1p(floor((pos+1)/floor_scale)): a negative floor_scale makes it NaN, so it
// is refused when attention-temperature tuning is on and ignored when it is off.
func TestLlama4_negativeFloorScaleRefusedWithAttnTemp(t *testing.T) {
	for _, tuning := range []bool{true, false} {
		cfg := llama4TestConfig()
		cfg.FloorScale, cfg.AttnTemperatureTuning = -8192, tuning
		_, _, err := Resolve(cfg)
		if tuning && (err == nil || !strings.Contains(err.Error(), "floor_scale")) {
			t.Errorf("attn_temperature_tuning with floor_scale -8192: got %v, want a refusal naming floor_scale", err)
		}
		if !tuning && err != nil {
			t.Errorf("floor_scale is unused without attn_temperature_tuning, yet the config is refused: %v", err)
		}
	}
}

// Gemma 4's global layers attend with group = heads / num_global_key_value_heads over that many KV heads, so a count that
// does not divide the query heads leaves query heads with no attention (8/3) or every head (8/16). validateGemma4 refuses
// it; 0 means "the local count" and stays valid.
func TestGemma4_globalKVHeadsMustDivideHeads(t *testing.T) {
	mk := func(gkv int) *Config {
		return &Config{
			ModelType: "gemma4", HiddenDim: 64, NumLayers: 2, NumHeads: 8, NumKVHeads: 2, HeadDim: 8,
			GlobalHeadDim: 16, NumGlobalKVHeads: gkv, IntermediateDim: 128, VocabSize: 256, RMSNormEps: 1e-6,
			RoPELocalBase: 10000, RoPEGlobalBase: 1000000, SlidingWindow: 8,
			LayerTypes: []string{"sliding_attention", "full_attention"},
		}
	}
	for _, gkv := range []int{3, 16} {
		if _, _, err := Resolve(mk(gkv)); err == nil || !strings.Contains(err.Error(), "num_global_key_value_heads") {
			t.Errorf("8 heads over %d global KV heads: got %v, want a refusal naming num_global_key_value_heads", gkv, err)
		}
	}
	for _, gkv := range []int{0, 1, 2, 4, 8} {
		if _, _, err := Resolve(mk(gkv)); err != nil {
			t.Errorf("8 heads over %d global KV heads is refused: %v", gkv, err)
		}
	}
	// The guard is the decoder/arch chokepoint, not the adapter: a descriptor built any other way is refused too.
	a, _, err := Resolve(mk(2))
	if err != nil {
		t.Fatal(err)
	}
	a.Gemma4.NumGlobalKVHeads = 3
	if err := a.ValidateResolved(); err == nil {
		t.Error("ValidateResolved accepted 8 heads over 3 global KV heads")
	}
}

// inkling2LoopConfig is an inkling2_loop geometry of 8 physical layers with the core [4, 8) visited passes times.
func inkling2LoopConfig(passes int) *Config {
	return &Config{
		ModelType: "inkling2_loop", HiddenDim: 16, NumLayers: 8, NumHeads: 2, NumKVHeads: 1, HeadDim: 8,
		NumExperts: 4, NumExpertsPerTok: 2, MoeIntermediateSize: 16, SlidingWindow: 8, RMSNormEps: 1e-6, VocabSize: 32,
		Inkling2: &config.Inkling2Config{
			SWA: make([]bool, 8), DRel: 4, RelExtent: 4, ConvK: 2, BlockSize: 4, LogFloor: 1,
			QKClip: 1, RelClip: 1, SituBeta: 1, SituLinearBeta: 1, PaddedVocab: 32,
			LoopStart: 4, LoopEnd: 8, LoopPasses: passes, GateRank: 2,
		},
	}
}

// inkling2_loop's NumLayers counts layer visits, the core once per pass, so loop_passes sizes the visit list: it is
// bounded by the layer ceiling before Visits allocates, where ValidateConfigBounds saw only the physical layers.
func TestInkling2_loopPassesBoundedByLayerCeiling(t *testing.T) {
	a, _, err := Resolve(inkling2LoopConfig(3))
	if err != nil {
		t.Fatalf("a 3-pass loop is refused: %v", err)
	}
	if a.NumLayers != 4+3*4 {
		t.Errorf("NumLayers = %d, want 16 visits", a.NumLayers)
	}
	// 4 prelude layers + passes*4 core visits: the largest pass count that fits the ceiling, and one more.
	fit := (maxGGUFLayers - 4) / 4
	if _, _, err := Resolve(inkling2LoopConfig(fit)); err != nil {
		t.Errorf("%d passes (%d visits) is refused: %v", fit, 4+4*fit, err)
	}
	for _, passes := range []int{fit + 1, 1 << 40, math.MaxInt} {
		if _, _, err := Resolve(inkling2LoopConfig(passes)); err == nil || !strings.Contains(err.Error(), "loop_passes") {
			t.Errorf("loop_passes %d: got %v, want a refusal naming loop_passes", passes, err)
		}
	}
}

// llama4TestConfig is TestLlama4_descriptor's four-layer llama4_text config.
func llama4TestConfig() *Config {
	return &Config{
		ModelType: "llama4_text", HiddenDim: 64, NumLayers: 4, NumHeads: 8, NumKVHeads: 4, HeadDim: 8,
		VocabSize: 128, IntermediateDim: 128, IntermediateSizeMLP: 192, RMSNormEps: 1e-5,
		NumLocalExperts: 4, NumExpertsPerTok: 1, MoeLayers: []int{1, 3}, NoRopeLayers: []int{1, 1, 0, 1},
		UseQKNorm: true, AttnTemperatureTuning: true, FloorScale: 4, AttnScaleL4: 0.1,
		RopeParameters: json.RawMessage(`{"rope_theta":10000.0,"rope_type":"default"}`),
	}
}

// qwen3 dense honours rope_scaling as qwen3_moe does: a YaRN block reaches the descriptor, and an unknown type is refused
// rather than run as plain RoPE.
func TestQwen3_ropeScalingIsHonoured(t *testing.T) {
	cfg := validLlamaConfig()
	cfg.ModelType, cfg.HeadDim = "qwen3", 4
	cfg.RopeScaling = json.RawMessage(`{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768}`)
	a, _, err := Resolve(cfg)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if a.RoPEScaling == nil || a.RoPEScaling.Factor != 4 {
		t.Errorf("RoPEScaling = %+v, want YaRN factor 4", a.RoPEScaling)
	}
	cfg = validLlamaConfig()
	cfg.ModelType, cfg.HeadDim = "qwen3", 4
	cfg.RopeScaling = json.RawMessage(`{"rope_type":"no-such-type","factor":4.0}`)
	if _, _, err := Resolve(cfg); err == nil {
		t.Error("an unknown rope_scaling type resolved without error")
	}
}

// A qwen3 config without rope_scaling, as Qwen3's released configs ship, resolves to plain RoPE exactly as before. No
// dense qwen3 config is committed, so this resolves the committed Qwen3-ASR fixture's text_config, a model_type "qwen3"
// config with no rope_scaling, as qwen3.
func TestQwen3_noRopeScalingIsPlainRoPE(t *testing.T) {
	raw, err := os.ReadFile("../../../testdata/qwen3asr-tiny/config.json")
	if err != nil {
		t.Fatal(err)
	}
	var outer struct {
		Thinker struct {
			Text json.RawMessage `json:"text_config"`
		} `json:"thinker_config"`
	}
	if err := json.Unmarshal(raw, &outer); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), outer.Thinker.Text, 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := config.Load(os.DirFS(dir), "config.json")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ModelType != "qwen3" || len(cfg.RopeScaling) != 0 {
		t.Fatalf("fixture text_config: model_type %q, rope_scaling %s; want qwen3 with none", cfg.ModelType, cfg.RopeScaling)
	}
	a, _, err := Resolve(cfg)
	if err != nil {
		t.Fatalf("Resolve: %v", err)
	}
	if a.RoPEScaling != nil || a.RoPEScalingLocal != nil {
		t.Errorf("no rope_scaling resolved to scaling %+v / %+v", a.RoPEScaling, a.RoPEScalingLocal)
	}
	plain := rope.ComputeInvFreq(a.RoPEGlobalBase, a.HeadDim, nil)
	if !slices.Equal(a.RoPEInvFreq(0), plain) {
		t.Error("the inverse frequencies differ from plain RoPE at the config's base")
	}
}

// Resolve's FinalizeRoPE allocates an inverse-frequency table from the head dimension before validateResolved runs, so
// every per-head width a config states is bounded first: head_dim 2^40 would otherwise be a fatal 4 TiB allocation.
func TestValidateConfigBounds_headDimsAreBounded(t *testing.T) {
	for name, mutate := range map[string]func(*Config){
		"head_dim":              func(c *Config) { c.HeadDim = 1 << 40 },
		"global_head_dim":       func(c *Config) { c.GlobalHeadDim = maxHeadDim + 1 },
		"qk_rope_head_dim":      func(c *Config) { c.QKRopeHeadDim = 1 << 40 },
		"qk_nope_head_dim":      func(c *Config) { c.QKNopeHeadDim = 1 << 20 },
		"v_head_dim":            func(c *Config) { c.VHeadDim = 1 << 20 },
		"attention_head_dim":    func(c *Config) { c.AttentionHeadDim = 1 << 20 },
		"mamba_head_dim":        func(c *Config) { c.MambaHeadDim = 1 << 20 },
		"linear_key_head_dim":   func(c *Config) { c.LinearKeyHeadDim = 1 << 20 },
		"linear_value_head_dim": func(c *Config) { c.LinearValueHeadDim = 1 << 20 },
	} {
		cfg := validLlamaConfig()
		mutate(cfg)
		if err := ValidateConfigBounds(cfg); err == nil || !strings.Contains(err.Error(), name) {
			t.Errorf("%s: got %v, want a refusal naming it", name, err)
		}
	}
	// The ceiling itself, and the largest real value (Gemma 4's global head_dim), pass.
	cfg := validLlamaConfig()
	cfg.HeadDim, cfg.GlobalHeadDim = maxHeadDim, 512
	if err := ValidateConfigBounds(cfg); err != nil {
		t.Errorf("head_dim %d and global_head_dim 512 are refused: %v", maxHeadDim, err)
	}
}

// A Gemma 4 per_layer_config head_dim override with no global_head_dim beside it resolves after ValidateConfigBounds, so
// the adapter bounds it too.
func TestGemma4_perLayerGlobalHeadDimIsBounded(t *testing.T) {
	cfg := &Config{
		ModelType: "gemma4", HiddenDim: 64, NumLayers: 2, NumHeads: 8, NumKVHeads: 2, HeadDim: 8,
		NumGlobalKVHeads: 2, IntermediateDim: 128, VocabSize: 256, RMSNormEps: 1e-6,
		RoPELocalBase: 10000, RoPEGlobalBase: 1000000, SlidingWindow: 8,
		LayerTypes:     []string{"sliding_attention", "full_attention"},
		PerLayerConfig: json.RawMessage(`{"1":{"head_dim":1099511627776}}`),
	}
	if _, _, err := Resolve(cfg); err == nil || !strings.Contains(err.Error(), "ceiling") {
		t.Errorf("per_layer_config head_dim 2^40: got %v, want a refusal at the ceiling", err)
	}
}
