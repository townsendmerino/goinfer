package archparts

import (
	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/safetensors"
)

// Qwen4Params carries Qwen4-MoE's (model_type qwen4_moe / qwen4_moe_text) architecture parameters:
// 4-stream gated residual hyper-connections, QSA block-sparse attention indexer, PLE n-gram embedding,
// and GDN output-gate activation.
type Qwen4Params struct {
	HCCount              int
	HCLowrank            int
	PLELayerIDs          []int // 1-indexed layer ids with PLE (e.g. [2] -> layer index 1)
	PLEEmbedDim          int
	PLEConvKernelSize    int
	NgramSize            int
	HeadsPerNgram        int
	NgramVocabSizeBase   int
	NgramVocabDivisor    int
	Seed                 int
	IndexerNHeads        int
	IndexerKVHeads       int
	IndexerHeadDim       int
	IndexerBudget        int
	IndexerCompressRatio int
	OutputGateSigmoid    bool // true when output_gate_type == "sigmoid", false for "silu"
	EOSTokenID           int
}

// PLEIndexOf returns the 0-based PLE layer index for 0-based decoder layer l, or -1 if layer l has no PLE.
func (p *Qwen4Params) PLEIndexOf(l int) int {
	for idx, id := range p.PLELayerIDs {
		if id == l+1 {
			return idx
		}
	}
	return -1
}

// Qwen4GatedResidualWeights holds one Qwen4MoeTextGatedResidual module's weights.
// BlockInject is empty on the final model.hyper_connection_mixer (use_combine=false).
type Qwen4GatedResidualWeights struct {
	HCNorm       []float32        // [hc_count * hidden]
	InputMixDown linalg.WeightMat // [hc_lowrank, hc_count * hidden]
	InputMixUp   linalg.WeightMat // [hc_count * hidden, hc_lowrank]
	BlockInject  linalg.WeightMat // [hc_count, hc_count * hidden] (empty for final mixer)
}

// Qwen4QSAIndexerWeights holds a full/indexed attention layer's QSA indexer weights.
type Qwen4QSAIndexerWeights struct {
	IndexQKProj linalg.WeightMat // [(indexer_n_heads + indexer_kv_heads) * indexer_head_dim, hidden]
	QLayerNorm  []float32        // [indexer_head_dim]
	KLayerNorm  []float32        // [indexer_head_dim]
}

// Qwen4NgramShard describes one contiguous row range of a disk-paged PLE n-gram embedding table
// backed either by a memory-mapped safetensors tensor (Tensor.SubF32) or by a memory-mapped GGUF
// RowDequantizer closure (RowInto, with optional Scale for FP8 tables) so multi-GB n-gram tables
// are demand-paged without loading the table into RAM.
type Qwen4NgramShard struct {
	Tensor   safetensors.Tensor
	RowInto  func(start int, dst []float32) error
	Scale    float32
	RowStart int64
	Rows     int64
	Cols     int
}

// Qwen4PLEWeights holds one Qwen4MoeTextPLELayer's weights and n-gram lookup state.
type Qwen4PLEWeights struct {
	KeyProj          linalg.WeightMat // [hc_count * hidden, ple_embed_dim]
	ValueProj        linalg.WeightMat // [hidden, ple_embed_dim]
	NormKey          []float32        // [hc_count * hidden]
	NormQuery        []float32        // [hc_count * hidden]
	NormConv         []float32        // [hc_count * hidden]
	Conv1D           []float32        // [hc_count * hidden * ple_conv_kernel_size]
	LayerMultipliers []int64          // [ngram_size]
	HeadVocabSizes   []int64          // [ngram_heads]
	HeadOffsets      []int64          // [ngram_heads]
	HeadDim          int              // ple_embed_dim / ngram_heads
	NgramRows        int              // total rows in NgramTable (when in-memory)
	NgramTable       []float32        // [NgramRows * HeadDim] when small/in-memory; nil when disk-paged
	DiskShards       []Qwen4NgramShard
}

// Qwen4LayerWeights holds the Qwen4-specific weights for one decoder layer (hyper-connections,
// optional QSA indexer on full-attention layers, optional PLE layer).
type Qwen4LayerWeights struct {
	AttnHC  Qwen4GatedResidualWeights
	MLPHC   Qwen4GatedResidualWeights
	Indexer *Qwen4QSAIndexerWeights
	PLE     *Qwen4PLEWeights
}

// Qwen4HeadWeights holds the model-level final hyper-connection mixer and per-layer Qwen4 weights
// (kept behind Architecture.Qwen4Head so Weights and LayerWeights stay at zero added bytes).
type Qwen4HeadWeights struct {
	FinalMixer Qwen4GatedResidualWeights
	Layers     []*Qwen4LayerWeights
}

// Qwen4MTPWeights holds Qwen4-MoE's optional Multi-Token Prediction (MTP) speculative drafting block:
// pre-FC zero-centered RMSNorms over the token embedding and 4-stream trunk residual, linear fusion
// (fc_embedding + fc_hidden per stream), one full-attention QSA + MoE layer with 4-stream
// hyper-connections, and its own final hyper-connection mixer before the shared LM head.
type Qwen4MTPWeights struct {
	PreFCNormEmbed  []float32 // [hidden] (zero-centered: 1+w)
	PreFCNormHidden []float32 // [hc_count * hidden] (zero-centered: 1+w)
	FCEmbed         linalg.WeightMat
	FCHidden        linalg.WeightMat
	AttnHC          Qwen4GatedResidualWeights
	MLPHC           Qwen4GatedResidualWeights
	QAttn           *QwenAttnWeights
	Indexer         *Qwen4QSAIndexerWeights
	Router          linalg.WeightMat
	Experts         []ExpertWeights
	SharedExpert    ExpertWeights
	SharedGate      linalg.WeightMat
	FinalMixer      Qwen4GatedResidualWeights
}
