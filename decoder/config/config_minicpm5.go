package config

import "fmt"

// ValidateMiniCPM5 checks MiniCPM5-MoE's (model_type minicpm5_moe) core, gated-attention, and
// DeepSeek-style MoE dimensions.
func (c *Config) ValidateMiniCPM5() error {
	if c.UseGatedAttention != nil && !*c.UseGatedAttention {
		return fmt.Errorf("decoder(minicpm5_moe): use_gated_attention=false is not supported")
	}
	switch {
	case c.HiddenDim <= 0 || c.NumLayers <= 0 || c.NumHeads <= 0 || c.VocabSize <= 0:
		return fmt.Errorf("decoder(minicpm5_moe): missing core dims (hidden=%d layers=%d heads=%d vocab=%d)",
			c.HiddenDim, c.NumLayers, c.NumHeads, c.VocabSize)
	case c.NumKVHeads <= 0 || c.NumHeads%c.NumKVHeads != 0:
		return fmt.Errorf("decoder(minicpm5_moe): num_heads %d not a multiple of num_kv_heads %d", c.NumHeads, c.NumKVHeads)
	case c.RMSNormEps <= 0:
		return fmt.Errorf("decoder(minicpm5_moe): rms_norm_eps must be >0")
	case c.NRoutedExperts <= 0:
		return fmt.Errorf("decoder(minicpm5_moe): n_routed_experts must be >0, got %d", c.NRoutedExperts)
	case c.NumExpertsPerTok <= 0 || c.NumExpertsPerTok > c.NRoutedExperts:
		return fmt.Errorf("decoder(minicpm5_moe): num_experts_per_tok %d out of range (1..%d)", c.NumExpertsPerTok, c.NRoutedExperts)
	case c.MoeIntermediateSize <= 0:
		return fmt.Errorf("decoder(minicpm5_moe): moe_intermediate_size must be >0, got %d", c.MoeIntermediateSize)
	case c.NSharedExperts <= 0:
		return fmt.Errorf("decoder(minicpm5_moe): n_shared_experts must be >0, got %d", c.NSharedExperts)
	case c.FirstKDenseReplace < 0 || c.FirstKDenseReplace >= c.NumLayers:
		return fmt.Errorf("decoder(minicpm5_moe): first_k_dense_replace %d out of range (0..%d)", c.FirstKDenseReplace, c.NumLayers-1)
	case c.FirstKDenseReplace > 0 && c.IntermediateDim <= 0:
		return fmt.Errorf("decoder(minicpm5_moe): intermediate_size must be >0 when first_k_dense_replace=%d", c.FirstKDenseReplace)
	}
	return nil
}
