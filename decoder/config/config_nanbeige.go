package config

import "fmt"

// ValidateNanbeige checks Nanbeige (Nanbeige4.3-3B, model_type nanbeige) core and loop parameters.
func (c *Config) ValidateNanbeige() error {
	loops := c.FullAttentionInterval
	if loops < 0 {
		loops = -loops
	}
	if loops == 0 {
		loops = 1
	}
	switch {
	case c.HiddenDim <= 0 || c.NumLayers <= 0 || c.NumHeads <= 0 || c.IntermediateDim <= 0 || c.VocabSize <= 0:
		return fmt.Errorf("decoder(nanbeige): missing core dims (hidden=%d layers=%d heads=%d inter=%d vocab=%d)",
			c.HiddenDim, c.NumLayers, c.NumHeads, c.IntermediateDim, c.VocabSize)
	case c.NumKVHeads <= 0 || c.NumHeads%c.NumKVHeads != 0:
		return fmt.Errorf("decoder(nanbeige): num_heads %d not a multiple of num_kv_heads %d", c.NumHeads, c.NumKVHeads)
	case c.RMSNormEps <= 0:
		return fmt.Errorf("decoder(nanbeige): rms_norm_eps must be >0, got %v", c.RMSNormEps)
	case loops < 1 || loops > 16:
		return fmt.Errorf("decoder(nanbeige): num_loops=%d out of range [1,16]", loops)
	}
	return nil
}
