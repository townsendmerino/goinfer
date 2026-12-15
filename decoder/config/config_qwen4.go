package config

import "fmt"

// Qwen4Config holds Qwen4-MoE (model_type qwen4_moe / qwen4_moe_text) geometry that has no flat Config field:
// 4-stream gated residual hyper-connections, Qwen Sparse Attention (QSA) indexer, Per-Layer Embedding (PLE)
// hashed n-gram table + dilated depthwise conv, and linear-attention output gate activation.
type Qwen4Config struct {
	HCCount                       int    `json:"hc_count,omitempty"`
	HCLowrank                     int    `json:"hc_lowrank,omitempty"`
	PLELayerIDs                   []int  `json:"ple_layer_ids,omitempty"`
	PLEEmbedDim                   int    `json:"ple_embed_dim,omitempty"`
	PLEConvKernelSize             int    `json:"ple_conv_kernel_size,omitempty"`
	PLEEOSTokenID                 int    `json:"ple_eos_token_id,omitempty"`
	NgramSize                     int    `json:"ngram_size,omitempty"`
	HeadsPerNgram                 int    `json:"heads_per_ngram,omitempty"`
	NgramVocabSizeBase            int    `json:"ngram_vocab_size_base,omitempty"`
	MakeNgramVocabSizeDivisibleBy int    `json:"make_ngram_vocab_size_divisible_by,omitempty"`
	Seed                          int    `json:"seed,omitempty"`
	SplitNgramParts               int    `json:"split_ngram_parts,omitempty"`
	IndexerNHeads                 int    `json:"indexer_n_heads,omitempty"`
	IndexerKVHeads                int    `json:"indexer_kv_heads,omitempty"`
	IndexerHeadDim                int    `json:"indexer_head_dim,omitempty"`
	IndexerBudget                 int    `json:"indexer_budget,omitempty"`
	IndexerCompressRatio          int    `json:"indexer_compress_ratio,omitempty"`
	OutputGateType                string `json:"output_gate_type,omitempty"`
}

func (q *Qwen4Config) applyDefaults(hiddenDim int) {
	if q.HCCount == 0 {
		q.HCCount = 4
	}
	if q.HCLowrank == 0 {
		q.HCLowrank = 320
	}
	if q.PLEEmbedDim == 0 {
		q.PLEEmbedDim = hiddenDim
	}
	if q.PLEConvKernelSize == 0 {
		q.PLEConvKernelSize = 4
	}
	if q.NgramSize == 0 {
		q.NgramSize = 3
	}
	if q.HeadsPerNgram == 0 {
		q.HeadsPerNgram = 8
	}
	if q.NgramVocabSizeBase == 0 {
		q.NgramVocabSizeBase = 20_000_000
	}
	if q.MakeNgramVocabSizeDivisibleBy == 0 {
		q.MakeNgramVocabSizeDivisibleBy = 128
	}
	if q.Seed == 0 {
		q.Seed = 1234
	}
	if q.IndexerNHeads == 0 {
		q.IndexerNHeads = 4
	}
	if q.IndexerKVHeads == 0 {
		q.IndexerKVHeads = 1
	}
	if q.IndexerHeadDim == 0 {
		q.IndexerHeadDim = 128
	}
	if q.IndexerBudget == 0 {
		q.IndexerBudget = 2048
	}
	if q.IndexerCompressRatio == 0 {
		q.IndexerCompressRatio = 4
	}
	if q.OutputGateType == "" {
		q.OutputGateType = "silu"
	}
}

// ValidateQwen4 checks Qwen4-MoE's core, GDN, MoE, hyper-connection, QSA indexer, and PLE dimensions.
func (c *Config) ValidateQwen4() error {
	q := c.Qwen4
	if q == nil {
		return fmt.Errorf("decoder(qwen4_moe): missing Qwen4 config parameters")
	}
	switch {
	case c.HiddenDim <= 0 || c.NumLayers <= 0 || c.NumHeads <= 0 || c.VocabSize <= 0:
		return fmt.Errorf("decoder(qwen4_moe): missing core dims (hidden=%d layers=%d heads=%d vocab=%d)",
			c.HiddenDim, c.NumLayers, c.NumHeads, c.VocabSize)
	case c.NumKVHeads <= 0 || c.NumHeads%c.NumKVHeads != 0:
		return fmt.Errorf("decoder(qwen4_moe): num_heads %d not a multiple of num_kv_heads %d", c.NumHeads, c.NumKVHeads)
	case c.RMSNormEps <= 0:
		return fmt.Errorf("decoder(qwen4_moe): rms_norm_eps must be >0")
	case len(c.LayerTypes) != c.NumLayers:
		return fmt.Errorf("decoder(qwen4_moe): layer_types has %d entries, want %d", len(c.LayerTypes), c.NumLayers)
	case c.LinearConvKernelDim <= 0 || c.LinearKeyHeadDim <= 0 || c.LinearValueHeadDim <= 0:
		return fmt.Errorf("decoder(qwen4_moe): missing linear dims (conv=%d kHead=%d vHead=%d)",
			c.LinearConvKernelDim, c.LinearKeyHeadDim, c.LinearValueHeadDim)
	case c.LinearNumKeyHeads <= 0 || c.LinearNumValueHeads <= 0 || c.LinearNumValueHeads%c.LinearNumKeyHeads != 0:
		return fmt.Errorf("decoder(qwen4_moe): linear_num_value_heads %d not a multiple of linear_num_key_heads %d",
			c.LinearNumValueHeads, c.LinearNumKeyHeads)
	case c.NumExperts <= 0 || c.NumExpertsPerTok <= 0 || c.MoeIntermediateSize <= 0:
		return fmt.Errorf("decoder(qwen4_moe): invalid MoE dims (experts=%d topk=%d moeInter=%d)",
			c.NumExperts, c.NumExpertsPerTok, c.MoeIntermediateSize)
	case q.HCCount <= 0 || q.HCLowrank <= 0:
		return fmt.Errorf("decoder(qwen4_moe): invalid hyper-connection dims (hc_count=%d hc_lowrank=%d)", q.HCCount, q.HCLowrank)
	case q.IndexerNHeads <= 0 || q.IndexerKVHeads != 1 || q.IndexerHeadDim <= 0 || q.IndexerCompressRatio <= 0 || q.IndexerBudget <= 0:
		return fmt.Errorf("decoder(qwen4_moe): invalid QSA indexer dims (nHeads=%d kvHeads=%d headDim=%d compress=%d budget=%d)",
			q.IndexerNHeads, q.IndexerKVHeads, q.IndexerHeadDim, q.IndexerCompressRatio, q.IndexerBudget)
	case q.OutputGateType != "sigmoid" && q.OutputGateType != "silu":
		return fmt.Errorf("decoder(qwen4_moe): unsupported output_gate_type %q", q.OutputGateType)
	}
	for i, lt := range c.LayerTypes {
		if lt != "linear_attention" && lt != "full_attention" && lt != "indexed_attention" {
			return fmt.Errorf("decoder(qwen4_moe): layer_types[%d]=%q unsupported", i, lt)
		}
	}
	if len(q.PLELayerIDs) > 0 {
		ngramHeads := (q.NgramSize - 1) * q.HeadsPerNgram
		if q.NgramSize < 2 || q.HeadsPerNgram <= 0 || q.PLEEmbedDim <= 0 || q.PLEEmbedDim%ngramHeads != 0 {
			return fmt.Errorf("decoder(qwen4_moe): invalid PLE n-gram dims (ngram=%d headsPer=%d embedDim=%d)",
				q.NgramSize, q.HeadsPerNgram, q.PLEEmbedDim)
		}
		if q.PLEConvKernelSize <= 0 {
			return fmt.Errorf("decoder(qwen4_moe): ple_conv_kernel_size must be >0")
		}
	}
	return nil
}
