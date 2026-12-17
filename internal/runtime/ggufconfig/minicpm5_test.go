package ggufconfig

import (
	"testing"

	"github.com/townsendmerino/aikit/v2/gguf"
)

// TestGGUFMiniCPM5_expertGroupKeys: minicpm5_moe.expert_group_count and expert_group_used_count become n_group and topk_group;
// a file without them (the released MiniCPM5-15B-A2.5B GGUFs carry neither, matching the config's default n_group of 1)
// reads 0, no group limiting.
func TestGGUFMiniCPM5_expertGroupKeys(t *testing.T) {
	const a = "minicpm5_moe"
	file := func(extra ...ggufKV) *gguf.GGUFFile {
		kvs := append([]ggufKV{
			kvStr("general.architecture", a),
			kvU32(a+".embedding_length", 8),
			kvU32(a+".block_count", 2),
			kvU32(a+".attention.head_count", 4),
			kvU32(a+".attention.head_count_kv", 2),
			kvU32(a+".attention.key_length", 2),
			kvU32(a+".feed_forward_length", 16),
			kvU32(a+".expert_count", 8),
			kvU32(a+".expert_used_count", 2),
			kvU32(a+".expert_shared_count", 1),
			kvU32(a+".expert_feed_forward_length", 4),
			kvU32(a+".leading_dense_block_count", 1),
			kvF32(a+".attention.layer_norm_rms_epsilon", 1e-6),
		}, extra...)
		g, err := gguf.OpenGGUFBytes(buildGGUF(kvs, []ggufTensorDecl{embedTensor(8, 32)}))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { g.Close() })
		return g
	}
	cfg, err := ggufConfig(file(kvU32(a+".expert_group_count", 4), kvU32(a+".expert_group_used_count", 2)))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.NGroup != 4 || cfg.TopkGroup != 2 {
		t.Errorf("with the keys: NGroup %d TopkGroup %d, want 4, 2", cfg.NGroup, cfg.TopkGroup)
	}
	cfg, err = ggufConfig(file())
	if err != nil {
		t.Fatal(err)
	}
	if cfg.NGroup != 0 || cfg.TopkGroup != 0 {
		t.Errorf("without the keys: NGroup %d TopkGroup %d, want 0, 0", cfg.NGroup, cfg.TopkGroup)
	}
}
