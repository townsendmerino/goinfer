package config

import "fmt"

// ValidateMuseGlimmer checks Meta Muse-Glimmer-30B (model_type muse_glimmer / muse_glimmer_text)
// text-decoder dimensions and hyperparameters.
func (c *Config) ValidateMuseGlimmer() error {
	switch {
	case c.HiddenDim <= 0 || c.NumLayers <= 0 || c.NumHeads <= 0 || c.IntermediateDim <= 0 || c.VocabSize <= 0:
		return fmt.Errorf("decoder(muse_glimmer): missing core dims (hidden=%d layers=%d heads=%d inter=%d vocab=%d)",
			c.HiddenDim, c.NumLayers, c.NumHeads, c.IntermediateDim, c.VocabSize)
	case c.NumKVHeads <= 0 || c.NumHeads%c.NumKVHeads != 0:
		return fmt.Errorf("decoder(muse_glimmer): num_heads %d not a multiple of num_kv_heads %d", c.NumHeads, c.NumKVHeads)
	case c.RMSNormEps <= 0:
		return fmt.Errorf("decoder(muse_glimmer): rms_norm_eps must be >0, got %v", c.RMSNormEps)
	case c.RoPEGlobalBase <= 0:
		return fmt.Errorf("decoder(muse_glimmer): rope theta must be >0, got %v", c.RoPEGlobalBase)
	case c.FinalLogitSoftcap < 0:
		return fmt.Errorf("decoder(muse_glimmer): final_logit_softcapping must be >=0, got %v", c.FinalLogitSoftcap)
	case c.HiddenActivation != "" && c.HiddenActivation != "silu":
		return fmt.Errorf("decoder(muse_glimmer): hidden_activation=%q unsupported (silu only)", c.HiddenActivation)
	}
	if len(c.LayerTypes) > 0 && len(c.LayerTypes) != c.NumLayers {
		return fmt.Errorf("decoder(muse_glimmer): layer_types has %d entries, want %d", len(c.LayerTypes), c.NumLayers)
	}
	for i, lt := range c.LayerTypes {
		if lt != "sliding_attention" && lt != "full_attention" {
			return fmt.Errorf("decoder(muse_glimmer): layer_types[%d]=%q unsupported", i, lt)
		}
	}
	return nil
}
