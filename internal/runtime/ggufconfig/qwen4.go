package ggufconfig

import (
	"encoding/json"
	"fmt"

	"github.com/townsendmerino/aikit/v2/gguf"
	"github.com/townsendmerino/goinfer/decoder/config"
)

// ggufQwen4Config synthesizes a qwen4_moe Config from qwen4exp.* GGUF metadata so resolveArchitecture
// reuses the safetensors qwen4_moe adapter and forward pass. NumLayers excludes trailing NextN/MTP
// blocks (block_count - nextn_predict_layers), and qwen4exp.ple.layers (0-indexed in GGUF) is shifted
// to 1-indexed Qwen4Config.PLELayerIDs.
func ggufQwen4Config(g *gguf.GGUFFile) (*Config, error) {
	u := ggufUintReader(g, "qwen4exp.")
	blocks := u("block_count")
	numLayers := blocks - u("nextn_predict_layers")
	if numLayers <= 0 || numLayers > MaxLayers {
		return nil, fmt.Errorf("decoder(gguf-qwen4): bad block_count=%d (nextn=%d)", blocks, u("nextn_predict_layers"))
	}
	headDim := u("attention.key_length")
	numV := u("ssm.time_step_rank")
	valueHeadDim := 0
	if numV > 0 {
		valueHeadDim = u("ssm.inner_size") / numV
	}

	cfg := &Config{
		ModelType:                    "qwen4_moe",
		MaxPositions:                 u("context_length"),
		HiddenDim:                    u("embedding_length"),
		NumLayers:                    numLayers,
		NumHeads:                     u("attention.head_count"),
		NumKVHeads:                   u("attention.head_count_kv"),
		HeadDim:                      headDim,
		MoeIntermediateSize:          u("expert_feed_forward_length"),
		SharedExpertIntermediateSize: u("expert_shared_feed_forward_length"),
		NumExperts:                   u("expert_count"),
		NumExpertsPerTok:             u("expert_used_count"),
		LinearConvKernelDim:          u("ssm.conv_kernel"),
		LinearKeyHeadDim:             u("ssm.state_size"),
		LinearValueHeadDim:           valueHeadDim,
		LinearNumKeyHeads:            u("ssm.group_count"),
		LinearNumValueHeads:          numV,
		HiddenAct:                    "silu",
		VocabSize:                    ggufVocabSize(g),
	}
	if eps, ok := g.Float("qwen4exp.attention.layer_norm_rms_epsilon"); ok {
		cfg.RMSNormEps = eps
	}

	// Layer pattern: prefer the explicit recurrent_layers bool array when present, else full_attention_interval.
	recr := ggufBoolArray(g.Metadata["qwen4exp.attention.recurrent_layers"])
	if len(recr) >= numLayers {
		cfg.LayerTypes = make([]string, numLayers)
		for i := range numLayers {
			if recr[i] {
				cfg.LayerTypes[i] = "linear_attention"
			} else {
				cfg.LayerTypes[i] = "full_attention"
			}
		}
	} else {
		interval := u("full_attention_interval")
		if interval <= 0 {
			interval = 4
		}
		cfg.LayerTypes = make([]string, numLayers)
		for i := range numLayers {
			if (i+1)%interval == 0 {
				cfg.LayerTypes[i] = "full_attention"
			} else {
				cfg.LayerTypes[i] = "linear_attention"
			}
		}
	}

	base := 1e7
	if b, ok := g.Float("qwen4exp.rope.freq_base"); ok {
		base = b
	}
	partial := 0.25
	if dc := u("rope.dimension_count"); dc > 0 && headDim > 0 {
		partial = float64(dc) / float64(headDim)
	}
	cfg.RopeParameters = json.RawMessage(fmt.Sprintf(
		`{"rope_type":"default","rope_theta":%g,"partial_rotary_factor":%g%s}`, base, partial, ggufMRopeJSON(g, "qwen4exp")))

	compressRatio := 0
	for _, r := range ggufIntArray(g.Metadata["qwen4exp.attention.compress_ratios"]) {
		if r > 0 {
			compressRatio = r
			break
		}
	}
	if compressRatio == 0 {
		compressRatio = 4
	}

	q4 := &config.Qwen4Config{
		HCCount:              u("hyper_connection.count"),
		HCLowrank:            u("hyper_connection.low_rank"),
		IndexerNHeads:        u("attention.indexer.head_count"),
		IndexerKVHeads:       1,
		IndexerHeadDim:       u("attention.indexer.key_length"),
		IndexerBudget:        u("attention.indexer.top_k"),
		IndexerCompressRatio: compressRatio,
		OutputGateType:       "sigmoid",
	}

	if pleLayers := ggufIntArray(g.Metadata["qwen4exp.ple.layers"]); len(pleLayers) > 0 {
		q4.PLELayerIDs = make([]int, len(pleLayers))
		for i, l := range pleLayers {
			q4.PLELayerIDs[i] = l + 1 // GGUF is 0-indexed; Qwen4Config.PLELayerIDs is 1-indexed
		}
		q4.NgramSize = u("ple.ngram_size")
		q4.HeadsPerNgram = u("ple.heads_per_ngram")
		q4.PLEConvKernelSize = u("ple.conv_kernel")
		q4.PLEEOSTokenID = u("ple.eos_token_id")
		ngramHeads := (q4.NgramSize - 1) * q4.HeadsPerNgram
		pleHeadDim := u("embedding_length_per_layer_input")
		if pleHeadDim > 0 && ngramHeads > 0 {
			q4.PLEEmbedDim = pleHeadDim * ngramHeads
		}
	}

	cfg.Qwen4 = q4
	ggufEOS(g, cfg)
	return cfg, nil
}
