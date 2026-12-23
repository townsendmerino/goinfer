package config

import (
	"slices"
	"strings"
	"testing"
	"testing/fstest"
)

func TestLoadInkling2Config_multimodalAndText(t *testing.T) {
	// Outer multimodal wrapper matching thinkingmachines/Inkling-2-Mini/config.json:
	// text_config with local_layer_ids, loop_config, sconv_kernel_size, intermediate_size, model_max_length.
	multimodal := `{
		"model_type": "inkling2_loop",
		"eos_token_id": 200006,
		"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
		"text_config": {
			"model_type": "inkling2_loop_text",
			"model_max_length": 1048576,
			"hidden_size": 2304,
			"num_hidden_layers": 24,
			"vocab_size": 201024,
			"unpadded_vocab_size": 200058,
			"num_attention_heads": 24,
			"num_key_value_heads": 8,
			"head_dim": 128,
			"swa_num_attention_heads": 24,
			"swa_num_key_value_heads": 8,
			"swa_head_dim": 128,
			"sliding_window_size": 1024,
			"d_rel": 16,
			"rel_extent": 1024,
			"log_scaling_n_floor": 8192,
			"log_scaling_alpha": 0.1,
			"rms_norm_eps": 1e-6,
			"qk_l2_clip_threshold": 22.627416997969522,
			"rel_l2_clip_threshold": 8.0,
			"local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
			"sconv_kernel_size": 4,
			"final_logit_softcapping": 30.0,
			"n_layers_per_attn_res_block": 6,
			"n_routed_experts": 128,
			"num_experts_per_tok": 8,
			"n_shared_experts": 0,
			"intermediate_size": 1152,
			"mlp_gate_softcap": 4.0,
			"mlp_up_softcap": 25.0,
			"route_scale": 8.0,
			"loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": false}
		}
	}`
	cfg, err := Load(fstest.MapFS{"config.json": {Data: []byte(multimodal)}}, "config.json")
	if err != nil {
		t.Fatalf("Load(multimodal): %v", err)
	}
	if err := cfg.ValidateInkling2(); err != nil {
		t.Fatalf("ValidateInkling2: %v", err)
	}
	if cfg.ModelType != "inkling2_loop" || cfg.VocabSize != 200058 || cfg.Inkling2.PaddedVocab != 201024 {
		t.Fatalf("vocab/type = (%q, %d, padded=%d), want (inkling2_loop, 200058, 201024)", cfg.ModelType, cfg.VocabSize, cfg.Inkling2.PaddedVocab)
	}
	if cfg.MoeIntermediateSize != 1152 || cfg.NumExperts != 128 || cfg.NumExpertsPerTok != 8 || cfg.MaxPositions != 1048576 {
		t.Fatalf("MoE/pos mismatch: inter=%d exp=%d topk=%d maxPos=%d", cfg.MoeIntermediateSize, cfg.NumExperts, cfg.NumExpertsPerTok, cfg.MaxPositions)
	}
	if cfg.Inkling2.LoopStart != 6 || cfg.Inkling2.LoopEnd != 18 || cfg.Inkling2.LoopPasses != 3 || cfg.Inkling2.GateRank != 64 {
		t.Fatalf("loop mismatch: %+v", cfg.Inkling2)
	}
	for i := range 24 {
		wantSWA := (i+1)%6 != 0
		if cfg.Inkling2.SWA[i] != wantSWA {
			t.Fatalf("SWA[%d] = %v, want %v", i, cfg.Inkling2.SWA[i], wantSWA)
		}
	}
	if !slices.Equal(cfg.EOSIDs(), []int{200006}) {
		t.Fatalf("EOSIDs = %v, want [200006]", cfg.EOSIDs())
	}

	// Minimal config with omitted fields takes Inkling2LoopTextConfig defaults.
	minimal := `{"model_type": "inkling2_loop_text"}`
	defCfg, err := Load(fstest.MapFS{"config.json": {Data: []byte(minimal)}}, "config.json")
	if err != nil {
		t.Fatalf("Load(minimal): %v", err)
	}
	if err := defCfg.ValidateInkling2(); err != nil {
		t.Fatalf("ValidateInkling2(minimal): %v", err)
	}
	if defCfg.HiddenDim != 2304 || defCfg.NumLayers != 24 || defCfg.VocabSize != 200058 || defCfg.Inkling2.PaddedVocab != 201024 {
		t.Fatalf("defaults mismatch: hidden=%d layers=%d vocab=%d padded=%d", defCfg.HiddenDim, defCfg.NumLayers, defCfg.VocabSize, defCfg.Inkling2.PaddedVocab)
	}
}

func TestLoadInkling2Config_refusals(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
		want string
	}{
		{"tied", `{"model_type":"inkling2_loop_text","tie_word_embeddings":true}`, "tie_word_embeddings"},
		{"shared_experts", `{"model_type":"inkling2_loop_text","n_shared_experts":1}`, "n_shared_experts"},
		{"varloop", `{"model_type":"inkling2_loop_text","loop_config":{"is_varloop":true}}`, "is_varloop"},
		{"swa_mismatch", `{"model_type":"inkling2_loop_text","head_dim":128,"swa_head_dim":64}`, "sliding head geometry"},
		{"bad_layer_type", `{"model_type":"inkling2_loop_text","num_hidden_layers":2,"layer_types":["hybrid","bogus"]}`, "layer_type"},
		{"bad_local_id", `{"model_type":"inkling2_loop_text","num_hidden_layers":2,"local_layer_ids":[2]}`, "local_layer_ids"},
		{"bad_scoring", `{"model_type":"inkling2_loop_text","scoring_func":"softmax"}`, "scoring_func"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Load(fstest.MapFS{"config.json": {Data: []byte(tc.body)}}, "config.json")
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("Load(%s) err = %v, want substring %q", tc.name, err, tc.want)
			}
		})
	}
}
