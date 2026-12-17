package ggufconfig

import (
	"testing"

	"github.com/townsendmerino/aikit/v2/gguf"
)

// R13 (docs/measurements/cold-user-2026-09-07-macbook-arm64.md): every GGUF architecture config builder must read
// "context_length" into Config.MaxPositions, or the request-time memory guard (AdmitPrefillMemory, prefill_budget.go) and the
// contextLengthError/clampMaxTokens checks (C-18/C-20) are silently disabled for that family. This is the regression gate for
// every builder, driven through the real dispatch table (ggufConfig) rather than the individual functions, so a future
// architecture that forgets the field fails here too.
//
// Mutation: comment out any one architecture's `MaxPositions: u("context_length"),` line and that architecture's subtest goes
// red with MaxPositions=0 (want 4096); every other subtest stays green, isolating which family broke.
func TestGGUFConfig_everyArchitectureReadsMaxPositions(t *testing.T) {
	const wantCtx = 4096
	emb := []ggufTensorDecl{embedTensor(8, 32)}

	// dense mirrors ggufSeeds' own minimal-valid-GGUF shape (gguf_dims_test.go) plus a
	// context_length key — every field a dense or MoE family builder needs to reach its
	// MaxPositions assignment without erroring or panicking.
	dense := func(arch string) []byte {
		return buildGGUF([]ggufKV{
			kvStr("general.architecture", arch),
			kvU32(arch+".context_length", wantCtx),
			kvU32(arch+".embedding_length", 8),
			kvU32(arch+".block_count", 2),
			kvU32(arch+".attention.head_count", 4),
			kvU32(arch+".attention.head_count_kv", 2),
			kvU32(arch+".attention.key_length", 2),
			kvU32(arch+".feed_forward_length", 16),
			kvU32(arch+".attention.sliding_window", 4),
			kvF32(arch+".attention.layer_norm_rms_epsilon", 1e-6),
			kvF32(arch+".rope.freq_base", 10000),
			// granitehybrid/nemotron_h's Mamba head-dim math divides by ssm.time_step_rank;
			// every other architecture ignores these two keys, so setting them unconditionally
			// is harmless.
			kvU32(arch+".ssm.time_step_rank", 1),
			kvU32(arch+".ssm.inner_size", 2),
			kvU32("tokenizer.ggml.eos_token_id", 1),
		}, emb)
	}
	gemma4 := buildGGUF([]ggufKV{
		kvStr("general.architecture", "gemma4"),
		kvU32("gemma4.context_length", wantCtx),
		kvU32("gemma4.embedding_length", 8),
		kvU32("gemma4.block_count", 2),
		kvU32("gemma4.attention.head_count", 4),
		kvU32("gemma4.attention.head_count_kv", 2),
		kvU32("gemma4.attention.key_length", 4),
		kvU32("gemma4.attention.key_length_swa", 2),
		kvU32("gemma4.feed_forward_length", 16),
		kvU32("gemma4.attention.sliding_window", 4),
		kvU32("gemma4.attention.shared_kv_layers", 1),
		kvU32("gemma4.embedding_length_per_layer_input", 4),
		kvBoolArr("gemma4.attention.sliding_window_pattern", []bool{true, false}),
		kvF32("gemma4.attention.layer_norm_rms_epsilon", 1e-6),
	}, emb)
	mellum := buildGGUF([]ggufKV{
		kvStr("general.architecture", "mellum"),
		kvU32("mellum.context_length", wantCtx),
		kvU32("mellum.embedding_length", 8),
		kvU32("mellum.block_count", 2),
		kvU32("mellum.attention.head_count", 4),
		kvU32("mellum.attention.head_count_kv", 2),
		kvU32("mellum.attention.key_length", 2),
		kvU32("mellum.feed_forward_length", 16),
		kvU32("mellum.expert_feed_forward_length", 8),
		kvU32("mellum.expert_count", 4),
		kvU32("mellum.expert_used_count", 2),
		kvU32("mellum.attention.sliding_window", 4),
		kvF32("mellum.attention.layer_norm_rms_epsilon", 1e-6),
		kvF32("mellum.rope.freq_base", 10000),
		kvBoolArr("mellum.attention.sliding_window_pattern", []bool{true, false}),
	}, emb)

	museGlimmerKVs := museGlimmerReleasedKVs()
	for i, kv := range museGlimmerKVs {
		if kv.key == "muse-glimmer.context_length" {
			museGlimmerKVs[i] = kvU32(kv.key, wantCtx)
		}
	}
	museGlimmer := buildGGUF(museGlimmerKVs, emb)

	inkling := func(arch string) []byte {
		return buildGGUF([]ggufKV{
			kvStr("general.architecture", arch),
			kvU32(arch+".context_length", wantCtx),
			kvU32(arch+".embedding_length", 8),
			kvU32(arch+".block_count", 2),
			kvI32Arr(arch+".attention.head_count", []int32{4, 4}),
			kvI32Arr(arch+".attention.head_count_kv", []int32{2, 2}),
			kvU32(arch+".attention.key_length", 2),
			kvU32(arch+".attention.key_length_swa", 2),
			kvBoolArr(arch+".attention.sliding_window_pattern", []bool{true, false}),
			kvU32(arch+".attention.sliding_window", 4),
			kvF32(arch+".attention.layer_norm_rms_epsilon", 1e-6),
		}, emb)
	}
	cases := []struct {
		name string
		raw  []byte
	}{
		{"inkling2_loop", inkling("inkling2_loop")},
		{"llama", dense("llama")},
		{"qwen2", dense("qwen2")},
		{"qwen3", dense("qwen3")},
		{"gemma", dense("gemma")},
		{"gemma2", dense("gemma2")},
		{"gemma3", dense("gemma3")},
		{"gemma4", gemma4},
		{"mellum", mellum},
		{"qwen35moe", dense("qwen35moe")},
		{"qwen35", dense("qwen35")},
		{"qwen4exp", dense("qwen4exp")},
		{"muse-glimmer", museGlimmer},
		{"nanbeige", dense("nanbeige")},
		{"qwen3moe", dense("qwen3moe")},
		{"laguna", dense("laguna")},
		{"glm4moe", dense("glm4moe")},
		{"minicpm5_moe", dense("minicpm5_moe")},
		{"granitehybrid", dense("granitehybrid")},
		{"granite", dense("granite")},
		{"nemotron_h", dense("nemotron_h")},
		{"deepseek2", dense("deepseek2")},
		{"phi3", dense("phi3")},
		{"llama4", dense("llama4")},
		{"gpt-oss", dense("gpt-oss")},
		{"flint", dense("flint")},
		{"glm4", dense("glm4")},
		{"olmo2", dense("olmo2")},
		{"exaone4", dense("exaone4")},
		{"starcoder2", dense("starcoder2")},
		{"granitemoe", dense("granitemoe")},
		{"arcee", dense("arcee")},
		{"seed_oss", dense("seed_oss")},
		{"ernie4_5", dense("ernie4_5")},
		{"stablelm", dense("stablelm")},
		{"olmo", dense("olmo")},
		{"hunyuan-dense", dense("hunyuan-dense")},
	}
	// The architecture list comes from ggufRegistry (knownGGUFArchitectures), not a hand count (audit-2026-09-10
	// G-13(c)). A hard-coded "18" let a 20th case with no MaxPositions pass untouched.
	covered := map[string]bool{}
	for _, tc := range cases {
		covered[tc.name] = true
	}
	for _, label := range ggufConfigCaseLabels(t) {
		if !covered[label] && !covered[ggufConfigAliases[label]] {
			t.Errorf("ggufConfig dispatches %q, which this test does not cover — add a case for it, so "+
				"that a family which forgets MaxPositions fails here", label)
		}
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			g, err := gguf.OpenGGUFBytes(tc.raw)
			if err != nil {
				t.Fatalf("parse: %v", err)
			}
			defer g.Close()
			cfg, err := ggufConfig(g)
			if err != nil {
				t.Fatalf("ggufConfig(%s): %v", tc.name, err)
			}
			if cfg.MaxPositions != wantCtx {
				t.Errorf("%s: MaxPositions = %d, want %d (context_length silently dropped)", tc.name, cfg.MaxPositions, wantCtx)
			}
		})
	}
}

// ggufConfigAliases maps a ggufConfig case label that shares another label's builder to the label
// this test covers it under.
var ggufConfigAliases = map[string]string{"gemma3_text": "gemma3", "nemotron_h_moe": "nemotron_h"}

// ggufConfigCaseLabels reads ggufRegistry's keys directly, so the covered set is derived
// from the dispatch table itself rather than kept in step with it by hand.
func ggufConfigCaseLabels(t *testing.T) []string {
	t.Helper()
	labels := make([]string, 0, len(ggufRegistry))
	for k := range ggufRegistry {
		labels = append(labels, k)
	}
	if len(labels) < 15 {
		t.Fatalf("found only %d case labels in ggufRegistry — the registry is incomplete", len(labels))
	}
	return labels
}
