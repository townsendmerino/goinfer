package config

import "fmt"

// MiniCPM5FirstKDense is MiniCPM5-MoE's count of leading dense layers. transformers 5 saves mlp_layer_types in place of
// first_k_dense_replace, so mlp_layer_types wins when present (mlpLayerTypesDensePrefix).
func (c *Config) MiniCPM5FirstKDense() (int, error) {
	if len(c.MlpLayerTypes) > 0 {
		return c.mlpLayerTypesDensePrefix("minicpm5_moe")
	}
	return c.FirstKDenseReplace, nil
}

// ValidateMiniCPM5 checks MiniCPM5-MoE's (model_type minicpm5_moe) core, gated-attention, and
// DeepSeek-style MoE dimensions, its dense prefix, and its group-limited routing (n_group, topk_group).
func (c *Config) ValidateMiniCPM5() error {
	firstK, err := c.MiniCPM5FirstKDense()
	if err != nil {
		return err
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
	case firstK < 0 || firstK >= c.NumLayers:
		return fmt.Errorf("decoder(minicpm5_moe): first_k_dense_replace %d out of range (0..%d)", firstK, c.NumLayers-1)
	case firstK > 0 && c.IntermediateDim <= 0:
		return fmt.Errorf("decoder(minicpm5_moe): intermediate_size must be >0 when first_k_dense_replace=%d", firstK)
	case c.NGroup > 1 && (c.TopkGroup <= 0 || c.TopkGroup > c.NGroup):
		return fmt.Errorf("decoder(minicpm5_moe): topk_group %d out of range (1..%d)", c.TopkGroup, c.NGroup)
	case c.NGroup > 1 && c.NRoutedExperts%c.NGroup != 0:
		return fmt.Errorf("decoder(minicpm5_moe): n_routed_experts %d not divisible by n_group %d", c.NRoutedExperts, c.NGroup)
	case c.NGroup > 1 && c.TopkGroup*(c.NRoutedExperts/c.NGroup) < c.NumExpertsPerTok:
		return fmt.Errorf("decoder(minicpm5_moe): topk_group %d of %d experts each leaves %d eligible, fewer than num_experts_per_tok %d",
			c.TopkGroup, c.NRoutedExperts/c.NGroup, c.TopkGroup*(c.NRoutedExperts/c.NGroup), c.NumExpertsPerTok)
	}
	return nil
}
