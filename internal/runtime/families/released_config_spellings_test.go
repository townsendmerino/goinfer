package families

import (
	"strings"
	"testing"
	"testing/fstest"

	"github.com/townsendmerino/goinfer/decoder/config"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// loadReleasedSpelling runs a config.json through config.Load and Resolve, the path a released checkpoint takes.
func loadReleasedSpelling(t *testing.T, js string) (*Config, error) {
	t.Helper()
	cfg, err := config.Load(fstest.MapFS{"config.json": {Data: []byte(js)}}, "config.json")
	if err != nil {
		return nil, err
	}
	if _, _, err := Resolve(cfg); err != nil {
		return cfg, err
	}
	return cfg, nil
}

// hunyuanA13BSpelling is Hunyuan-A13B-Instruct's config.json shape at tiny sizes: moe_intermediate_size, moe_topk and
// num_shared_expert are per-layer lists, one entry per num_hidden_layers.
func hunyuanA13BSpelling(moeInter, topk, shared string) string {
	return `{"model_type":"hunyuan_v1_moe","architectures":["HunYuanMoEV1ForCausalLM"],
		"vocab_size":128,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,
		"head_dim":16,"attention_head_dim":16,"intermediate_size":32,"rms_norm_eps":1e-5,"rope_theta":10000.0,
		"hidden_act":"silu","num_experts":4,"use_mixed_mlp_moe":true,"use_qk_norm":true,"tie_word_embeddings":true,
		"rope_scaling":{"alpha":1000.0,"beta_fast":32,"beta_slow":1,"factor":1.0,"mscale":1.0,"mscale_all_dim":1.0,"type":"dynamic"},
		"moe_intermediate_size":` + moeInter + `,"moe_topk":` + topk + `,"num_shared_expert":` + shared + `}`
}

// Hunyuan-A13B gives moe_intermediate_size, moe_topk and num_shared_expert per layer. HF's HunYuanMoEV1Gate reads
// moe_topk[layer_idx], and sizes the routed experts and the one shared_mlp by intermediate_size, so a uniform list
// resolves to that value on every layer. goinfer's MoE takes one width and one top-k, so a list whose entries differ,
// or whose length is not num_hidden_layers, is refused, never read as its first entry.
func TestReleasedSpelling_hunyuanA13BPerLayerLists(t *testing.T) {
	cfg, err := loadReleasedSpelling(t, hunyuanA13BSpelling(`[24,24]`, `[3,3]`, `[1,1]`))
	if err != nil {
		t.Fatalf("the released per-layer spelling is refused: %v", err)
	}
	a, _, err := Resolve(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if a.MoE == nil {
		t.Fatal("hunyuan_v1_moe resolved without MoE")
	}
	if a.MoE.TopK != 3 {
		t.Errorf("MoE.TopK = %d, want 3 (moe_topk on every layer)", a.MoE.TopK)
	}
	if a.MoE.IntermediateDim != 32 || a.MoE.SharedIntermediateDim != 32 {
		t.Errorf("MoE widths routed %d shared %d, want 32 and 32 (intermediate_size, as HF sizes them)",
			a.MoE.IntermediateDim, a.MoE.SharedIntermediateDim)
	}
	if cfg.MoeIntermediateSize != 24 {
		t.Errorf("MoeIntermediateSize = %d, want 24 (the list's one value)", cfg.MoeIntermediateSize)
	}

	for name, tc := range map[string]struct{ moeInter, topk, shared, names string }{
		"moe_intermediate_size differs by layer": {`[24,48]`, `[3,3]`, `[1,1]`, "moe_intermediate_size"},
		"moe_topk differs by layer":              {`[24,24]`, `[3,2]`, `[1,1]`, "moe_topk"},
		"num_shared_expert differs by layer":     {`[24,24]`, `[3,3]`, `[1,0]`, "num_shared_expert"},
		"moe_topk list too short":                {`[24,24]`, `[3]`, `[1,1]`, "moe_topk"},
		"moe_intermediate_size list too long":    {`[24,24,24]`, `[3,3]`, `[1,1]`, "moe_intermediate_size"},
		"empty moe_topk list":                    {`[24,24]`, `[]`, `[1,1]`, "moe_topk"},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := loadReleasedSpelling(t, hunyuanA13BSpelling(tc.moeInter, tc.topk, tc.shared))
			if err == nil {
				t.Fatal("loaded; want a refusal")
			}
			if !strings.Contains(err.Error(), tc.names) {
				t.Errorf("error %q does not name %q", err, tc.names)
			}
		})
	}

	// The scalar spelling the tiny fixture uses still loads.
	if _, err := loadReleasedSpelling(t, hunyuanA13BSpelling(`24`, `3`, `1`)); err != nil {
		t.Errorf("the scalar spelling is refused: %v", err)
	}
}

// glm4moeReleasedSpelling is GLM-4.5/4.6/4.7's config.json shape at tiny sizes: rope_theta and partial_rotary_factor at the
// top level, rope_scaling null, no rope_parameters. extra is spliced in as more top-level keys.
func glm4moeReleasedSpelling(extra string) string {
	return `{"model_type":"glm4_moe","architectures":["Glm4MoeForCausalLM"],
		"vocab_size":128,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,
		"head_dim":16,"intermediate_size":32,"moe_intermediate_size":8,"rms_norm_eps":1e-5,"hidden_act":"silu",
		"n_routed_experts":4,"num_experts_per_tok":2,"n_shared_experts":1,"first_k_dense_replace":1,
		"routed_scaling_factor":2.5,"n_group":1,"topk_group":1,"norm_topk_prob":true,"attention_bias":true,
		"use_qk_norm":true,"tie_word_embeddings":false` + extra + `}`
}

// GLM-4.5 to 4.7 ship rope_theta and partial_rotary_factor at the top level with rope_scaling null. HF's
// Glm4MoeConfig moves both into rope_parameters (convert_rope_params_to_dict), a key already inside rope_parameters winning,
// with rope_theta defaulting to 1e4 and partial_rotary_factor to 0.5 when absent; rope_scaling, when set, replaces
// rope_parameters. The rotary width is int(head_dim * partial_rotary_factor).
func TestReleasedSpelling_glm4moeTopLevelRoPE(t *testing.T) {
	for name, tc := range map[string]struct {
		extra     string
		base      float64
		rotaryDim int
		scaled    bool
	}{
		"released: top-level theta and partial": {`,"rope_theta":1000000,"partial_rotary_factor":0.5,"rope_scaling":null`, 1e6, 8, false},
		"top-level theta, partial absent":       {`,"rope_theta":1000000`, 1e6, 8, false},
		"nothing set":                           {``, 1e4, 8, false},
		"top-level partial 0.25":                {`,"rope_theta":500000,"partial_rotary_factor":0.25`, 5e5, 4, false},
		"nested wins over top level": {`,"rope_theta":1000000,"partial_rotary_factor":0.25,` +
			`"rope_parameters":{"rope_type":"default","rope_theta":20000,"partial_rotary_factor":0.5}`, 2e4, 8, false},
		"nested without partial": {`,"rope_parameters":{"rope_type":"default","rope_theta":20000}`, 2e4, 8, false},
		"rope_scaling replaces rope_parameters": {`,"rope_theta":1000000,"partial_rotary_factor":0.5,` +
			`"rope_scaling":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":4096}`, 1e6, 8, true},
	} {
		t.Run(name, func(t *testing.T) {
			cfg, err := loadReleasedSpelling(t, glm4moeReleasedSpelling(tc.extra))
			if err != nil {
				t.Fatalf("refused: %v", err)
			}
			a, _, err := Resolve(cfg)
			if err != nil {
				t.Fatal(err)
			}
			if a.RoPEGlobalBase != tc.base || a.RoPELocalBase != tc.base {
				t.Errorf("RoPE base global %v local %v, want %v", a.RoPEGlobalBase, a.RoPELocalBase, tc.base)
			}
			if a.RotaryDim != tc.rotaryDim {
				t.Errorf("RotaryDim = %d, want %d", a.RotaryDim, tc.rotaryDim)
			}
			if (a.RoPEScaling != nil) != tc.scaled {
				t.Errorf("RoPEScaling = %+v, want scaled=%v", a.RoPEScaling, tc.scaled)
			}
		})
	}
}

// Seed-OSS-36B ships rope_scaling {"rope_type":"default"} beside rope_theta 1e7. HF's SeedOssRotaryEmbedding computes
// plain RoPE for rope_type "default", so it resolves with no scaling and the top-level base.
func TestReleasedSpelling_seedOSSDefaultRopeType(t *testing.T) {
	cfg, err := loadReleasedSpelling(t, `{"model_type":"seed_oss","architectures":["SeedOssForCausalLM"],
		"vocab_size":128,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,
		"head_dim":16,"intermediate_size":32,"rms_norm_eps":1e-6,"hidden_act":"silu","attention_bias":true,
		"attention_out_bias":false,"mlp_bias":false,"tie_word_embeddings":false,
		"rope_scaling":{"rope_type":"default"},"rope_theta":10000000.0}`)
	if err != nil {
		t.Fatalf("the released spelling is refused: %v", err)
	}
	a, _, err := Resolve(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if a.RoPEScaling != nil {
		t.Errorf("RoPEScaling = %+v, want nil (plain RoPE)", a.RoPEScaling)
	}
	if a.RoPEGlobalBase != 1e7 || a.RoPELocalBase != 1e7 {
		t.Errorf("RoPE base global %v local %v, want 1e7", a.RoPEGlobalBase, a.RoPELocalBase)
	}
}

// Llama 4 Scout's text config sets llama3 rope scaling with low_freq_factor == high_freq_factor (1.0), which HF's
// _compute_llama3_parameters reads as two bands with no smooth band between them (rope.applyLlama3Scaling).
func TestReleasedSpelling_llama4ScoutEqualFreqFactors(t *testing.T) {
	cfg, err := loadReleasedSpelling(t, `{"model_type":"llama4_text",
		"vocab_size":128,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,
		"head_dim":16,"intermediate_size":32,"intermediate_size_mlp":64,"rms_norm_eps":1e-5,"hidden_act":"silu",
		"num_local_experts":4,"num_experts_per_tok":1,"interleave_moe_layer_step":1,"moe_layers":[0,1],
		"no_rope_layers":[1,0],"use_qk_norm":true,"attn_temperature_tuning":true,"floor_scale":8192,"attn_scale":0.1,
		"attention_chunk_size":8192,"rope_theta":500000.0,
		"rope_scaling":{"factor":16.0,"high_freq_factor":1.0,"low_freq_factor":1.0,"original_max_position_embeddings":8192,"rope_type":"llama3"}}`)
	if err != nil {
		t.Fatalf("the released spelling is refused: %v", err)
	}
	a, _, err := Resolve(cfg)
	if err != nil {
		t.Fatal(err)
	}
	sc := a.RoPEScaling
	if sc == nil || sc.Kind != rope.ScaleLlama3 || sc.Factor != 16 || sc.LowFreqFactor != 1 || sc.HighFreqFactor != 1 || sc.OrigMaxPosition != 8192 {
		t.Fatalf("RoPEScaling = %+v, want llama3 factor 16, low and high 1, original 8192", sc)
	}
	if a.RoPEGlobalBase != 5e5 {
		t.Errorf("RoPE base %v, want 5e5", a.RoPEGlobalBase)
	}
}
