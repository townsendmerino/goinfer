package families

import (
	"fmt"
	"slices"

	"github.com/townsendmerino/goinfer/internal/runtime/rope"
)

// ropeTypesReadBy lists, per model_type, the rope types its adapter reads beyond those package rope resolves (rope.Resolves).
// Resolve refuses any other type, so a family brought up on a config whose rotary embedding is not plain, linear, llama3 or yarn
// fails at load until its adapter reads that type and is listed here.
var ropeTypesReadBy = map[string][]string{
	// dynamic NTK is identity inside max_position_embeddings, so rope.ParseScaling's no-scaling is exact there.
	"internlm2": {"dynamic"},
	"internlm3": {"dynamic"},
	"nanbeige":  {"dynamic"},
	// applyHunyuanRoPEAlpha rescales the base by the object's alpha.
	"hunyuan_v1_dense": {"dynamic"},
	"hunyuan_v1_moe":   {"dynamic"},
	// Gemma4Architecture rotates the full-attention layers' partial_rotary_factor of the head.
	"gemma4":              {"proportional"},
	"gemma4_text":         {"proportional"},
	"gemma4_unified_text": {"proportional"},
	// The Qwen-VL adapters take the m-RoPE section and clear rope_scaling.
	"qwen2_5_vl":   {"mrope"},
	"qwen3_vl":     {"mrope"},
	"qwen3_vl_moe": {"mrope"},
}

// checkRopeTypes refuses a config carrying a rope object whose type neither package rope nor cfg's family reads.
func checkRopeTypes(cfg *Config) error {
	types, err := rope.Types(cfg.RopeScaling, cfg.RopeParameters)
	if err != nil {
		return fmt.Errorf("decoder(%s): %w", cfg.ModelType, err)
	}
	for _, t := range types {
		if !rope.Resolves(t) && !slices.Contains(ropeTypesReadBy[cfg.ModelType], t) {
			return fmt.Errorf("decoder(%s): rope type %q is not read by this family (goinfer reads default, linear, llama3 and yarn, and a type a family's adapter lists in ropeTypesReadBy)", cfg.ModelType, t)
		}
	}
	return nil
}
