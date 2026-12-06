package ggufconfig

import (
	"encoding/json"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/embed"
)

func kvI32(k string, v int32) ggufKV { return ggufKV{k, 5, gU32(uint32(v))} } // 5 = int32

// qwen3moeGGUF is a minimal qwen3moe GGUF with ffn as its feed_forward_length entry. Every qwen3moe layer is MoE, so
// nothing but the metadata reader sees the dense width.
func qwen3moeGGUF(ffn ggufKV) []byte {
	return buildGGUF([]ggufKV{
		kvStr("general.architecture", "qwen3moe"),
		kvU32("qwen3moe.context_length", 4096),
		kvU32("qwen3moe.embedding_length", 8),
		kvU32("qwen3moe.block_count", 2),
		kvU32("qwen3moe.attention.head_count", 4),
		kvU32("qwen3moe.attention.head_count_kv", 2),
		kvU32("qwen3moe.attention.key_length", 2),
		ffn,
		kvU32("qwen3moe.expert_count", 4),
		kvU32("qwen3moe.expert_used_count", 2),
		kvU32("qwen3moe.expert_feed_forward_length", 16),
		kvF32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6),
		kvF32("qwen3moe.rope.freq_base", 10000),
	}, []ggufTensorDecl{embedTensor(8, 32)})
}

// TestGGUFConfig_refusesIntegersPastMaxInt: a metadata width of 2^63 or more, or a negative signed one, is refused at
// read. int(v) used to wrap it negative, past every upper-bound check, and the first decode's scratch panicked in
// makeslice.
func TestGGUFConfig_refusesIntegersPastMaxInt(t *testing.T) {
	for name, kv := range map[string]ggufKV{
		"uint64 max":   kvU64("qwen3moe.feed_forward_length", math.MaxUint64),
		"2^63":         kvU64("qwen3moe.feed_forward_length", 1<<63),
		"negative i32": kvI32("qwen3moe.feed_forward_length", -1),
	} {
		g, err := embed.OpenGGUFBytes(qwen3moeGGUF(kv))
		if err != nil {
			t.Fatal(err)
		}
		cfg, err := ggufConfig(g)
		g.Close()
		if err == nil {
			t.Errorf("%s: feed_forward_length read as IntermediateDim %d, want an error", name, cfg.IntermediateDim)
		} else if !strings.Contains(err.Error(), "feed_forward_length") {
			t.Errorf("%s: error %q does not name the key", name, err)
		}
	}
	g, err := embed.OpenGGUFBytes(qwen3moeGGUF(kvU64("qwen3moe.feed_forward_length", 16)))
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if cfg, err := ggufConfig(g); err != nil || cfg.IntermediateDim != 16 {
		t.Fatalf("a uint64 width that fits: (%v, %v), want IntermediateDim 16", cfg, err)
	}
}

// TestGGUFConfig_inkling2LoopVisitsBounded: an inkling2_loop's layer visits, block_count + (loop.count-1)·core, are
// bounded by MaxLayers as block_count is; an unbounded loop.count drove a per-visit allocation of that size.
func TestGGUFConfig_inkling2LoopVisitsBounded(t *testing.T) {
	const arch = "inkling2_loop"
	build := func(passes uint64) []byte {
		return buildGGUF([]ggufKV{
			kvStr("general.architecture", arch),
			kvU32(arch+".context_length", 4096),
			kvU32(arch+".embedding_length", 8),
			kvU32(arch+".block_count", 4),
			kvI32Arr(arch+".attention.head_count", []int32{4, 4, 4, 4}),
			kvI32Arr(arch+".attention.head_count_kv", []int32{2, 2, 2, 2}),
			kvU32(arch+".attention.key_length", 2),
			kvU32(arch+".attention.key_length_swa", 2),
			kvBoolArr(arch+".attention.sliding_window_pattern", []bool{true, false, true, false}),
			kvU32(arch+".attention.sliding_window", 4),
			kvF32(arch+".attention.layer_norm_rms_epsilon", 1e-6),
			kvU32(arch+".attn_res.block_size", 1),
			kvU32(arch+".loop.start", 1),
			kvU32(arch+".loop.end", 3),
			kvU64(arch+".loop.count", passes),
			kvU32(arch+".loop.gate_rank", 2),
		}, []ggufTensorDecl{embedTensor(8, 32)})
	}
	for _, tc := range []struct {
		passes uint64
		ok     bool
	}{{2, true}, {(MaxLayers - 4) / 2, true}, {(MaxLayers-4)/2 + 2, false}, {1 << 40, false}} {
		g, err := embed.OpenGGUFBytes(build(tc.passes))
		if err != nil {
			t.Fatal(err)
		}
		cfg, err := ggufConfig(g)
		g.Close()
		if tc.ok && (err != nil || cfg.Inkling2.LoopPasses != int(tc.passes)) {
			t.Errorf("loop.count %d over a 2-layer core of 4 layers: (%v), want accepted", tc.passes, err)
		}
		if !tc.ok && err == nil {
			t.Errorf("loop.count %d over a 2-layer core of 4 layers was accepted: more than %d layer visits", tc.passes, MaxLayers)
		}
	}
}

// TestGGUFConfig_llama4ChunksAttention: a Llama 4 GGUF resolves with the 8192-token attention chunk its RoPE layers use
// (llama.cpp's n_swa for the architecture; the GGUF has no key for it), as its config.json load does. Without it those
// layers attended full-causal past position 8192.
func TestGGUFConfig_llama4ChunksAttention(t *testing.T) {
	g, err := embed.OpenGGUFBytes(buildGGUF([]ggufKV{
		kvStr("general.architecture", "llama4"),
		kvU32("llama4.context_length", 32768),
		kvU32("llama4.embedding_length", 8),
		kvU32("llama4.block_count", 4),
		kvU32("llama4.attention.head_count", 4),
		kvU32("llama4.attention.head_count_kv", 2),
		kvU32("llama4.attention.key_length", 2),
		kvU32("llama4.feed_forward_length", 16),
		kvU32("llama4.expert_count", 4),
		kvU32("llama4.expert_used_count", 1),
		kvU32("llama4.expert_feed_forward_length", 16),
		kvU32("llama4.interleave_moe_layer_step", 1),
		kvF32("llama4.attention.layer_norm_rms_epsilon", 1e-6),
		kvF32("llama4.rope.freq_base", 500000),
	}, []ggufTensorDecl{embedTensor(8, 32)}))
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	cfg, err := ggufConfig(g)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.AttentionChunkSize != 8192 {
		t.Errorf("AttentionChunkSize = %d, want 8192", cfg.AttentionChunkSize)
	}
}

// TestGGUFConfig_inkling2ReadsEOS: an Inkling 2 GGUF's tokenizer.ggml.eos_token_id becomes its EOS id, as every other
// family's does, so a bare .gguf (no generation_config.json beside it) stops at EOS.
func TestGGUFConfig_inkling2ReadsEOS(t *testing.T) {
	const arch = "inkling2_loop"
	g, err := embed.OpenGGUFBytes(buildGGUF([]ggufKV{
		kvStr("general.architecture", arch),
		kvU32(arch+".context_length", 4096),
		kvU32(arch+".embedding_length", 8),
		kvU32(arch+".block_count", 2),
		kvI32Arr(arch+".attention.head_count", []int32{4, 4}),
		kvI32Arr(arch+".attention.head_count_kv", []int32{2, 2}),
		kvU32(arch+".attention.key_length", 2),
		kvU32(arch+".attention.key_length_swa", 2),
		kvBoolArr(arch+".attention.sliding_window_pattern", []bool{true, false}),
		kvU32(arch+".attention.sliding_window", 4),
		kvF32(arch+".attention.layer_norm_rms_epsilon", 1e-6),
		kvU32("tokenizer.ggml.eos_token_id", 7),
	}, []ggufTensorDecl{embedTensor(8, 32)}))
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	cfg, err := ggufConfig(g)
	if err != nil {
		t.Fatal(err)
	}
	if ids := cfg.EOSIDs(); !slices.Equal(ids, []int{7}) {
		t.Errorf("EOS ids %v (EOSTokenID %q), want [7]", ids, cfg.EOSTokenID)
	}
}

// A Gemma 3 4B/12B/27B GGUF carries gemma3.rope.scaling.{type,factor}; without reading them its global layers ran plain
// RoPE while the same model's safetensors load scaled them.
func TestGGUFConfig_gemma3ReadsLinearRopeScaling(t *testing.T) {
	const arch = "gemma3"
	for _, tc := range []struct {
		name   string
		kvs    []ggufKV
		factor float64 // 0: no rope_scaling
	}{
		{"linear 8", []ggufKV{kvStr(arch+".rope.scaling.type", "linear"), kvF32(arch+".rope.scaling.factor", 8)}, 8},
		{"absent", nil, 0},
		{"none", []ggufKV{kvStr(arch+".rope.scaling.type", "none"), kvF32(arch+".rope.scaling.factor", 8)}, 0},
		{"yarn", []ggufKV{kvStr(arch+".rope.scaling.type", "yarn"), kvF32(arch+".rope.scaling.factor", 8)}, 0},
		{"zero factor", []ggufKV{kvStr(arch+".rope.scaling.type", "linear"), kvF32(arch+".rope.scaling.factor", 0)}, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g, err := embed.OpenGGUFBytes(buildGGUF(append([]ggufKV{
				kvStr("general.architecture", arch),
				kvU32(arch+".context_length", 4096),
				kvU32(arch+".embedding_length", 8),
				kvU32(arch+".block_count", 6),
				kvU32(arch+".attention.head_count", 4),
				kvU32(arch+".attention.head_count_kv", 2),
				kvU32(arch+".attention.key_length", 2),
				kvU32(arch+".feed_forward_length", 16),
				kvU32(arch+".attention.sliding_window", 4),
			}, tc.kvs...), []ggufTensorDecl{embedTensor(8, 32)}))
			if err != nil {
				t.Fatal(err)
			}
			defer g.Close()
			cfg, err := ggufConfig(g)
			if err != nil {
				t.Fatal(err)
			}
			if tc.factor == 0 {
				if cfg.RopeScaling != nil {
					t.Fatalf("rope_scaling %s, want none", cfg.RopeScaling)
				}
				return
			}
			var rs struct {
				RopeType string  `json:"rope_type"`
				Factor   float64 `json:"factor"`
			}
			if err := json.Unmarshal(cfg.RopeScaling, &rs); err != nil {
				t.Fatalf("rope_scaling %q: %v", cfg.RopeScaling, err)
			}
			if rs.RopeType != "linear" || rs.Factor != tc.factor {
				t.Errorf("rope_scaling %s, want linear factor %g", cfg.RopeScaling, tc.factor)
			}
		})
	}
}
