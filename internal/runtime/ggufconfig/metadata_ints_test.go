package ggufconfig

import (
	"math"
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
