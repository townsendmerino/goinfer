package fit

import (
	"slices"
	"strings"
)

// Rates are the per-element prices a checkpoint estimate is made at. The caller (package decoder) measures them through the loader's own
// quantizer, so this package carries no quant mode: it prices tensors, and the loader says what a tensor costs.
type Rates struct {
	// Matrix is the resident bytes of one element of an ordinary 2-D or larger matrix under the load's quant.
	Matrix float64
	// Layer (GGUF only, nil for none) is Matrix by tensor name, for a quant that does not hold every layer matrix at one precision.
	Layer func(name string) float64
	// Embedding is the rate of a token-embedding table or LM head, which the loaders hold at their own precision.
	Embedding float64
	// Head (GGUF only, 0 for Embedding) is the rate of the table the logits are computed from, output.weight or the token embedding of
	// a file without one, where a backend holds a copy of it beside the loader's.
	Head float64
	// Int8 is the W8A8 rate, used for the projections a quantized load holds at int8. It is read only when MambaProjInt8 or MLAProjInt8 is set.
	Int8 float64
	// MambaProjInt8: a quantized Nemotron-H holds its two Mamba projections at int8 rather than f32.
	MambaProjInt8 bool
	// MLAProjInt8: a quantized load holds the q-LoRA pair at int8 rather than f32.
	MLAProjInt8 bool
	// Kept (nil for none) prices a tensor the load keeps in its stored encoding, or leaves on the mapping at 0, and reports false
	// for any other.
	Kept func(name string, dims []int) (bytes float64, ok bool)
	// MLXBits (safetensors only, 0 or 4 for 4-bit, 8 for 8-bit) gives the bit-width of MLX U32-packed weights when
	// sibling .scales tensors are present. 0 defaults to 4-bit (8 elements per uint32 word).
	MLXBits int
}

// elems is the element count of a tensor of the given shape: 1 for an empty shape (a 0-D scalar holds one element, priced as f32 by the
// callers), 0 when any dimension is not positive.
func elems(dims []int) int {
	n := 1
	for _, d := range dims {
		if d <= 0 {
			return 0
		}
		n *= d
	}
	return n
}

// GGUFWeightBytes sums the resident weight bytes of a GGUF's tensors from their names and shapes alone, and returns the share that is
// routed-expert weight (names carry "_exps"). arch is general.architecture. 1-D tensors stay f32 whatever the quant. A tensor dims
// does not know (ok false) is skipped, as an unreadable shape is unknown, not zero.
func GGUFWeightBytes(names []string, dims func(name string) ([]int, bool), arch string, r Rates) (total, experts int64) {
	head := "token_embd.weight"
	if slices.Contains(names, "output.weight") {
		head = "output.weight"
	}
	nemoInt8 := (arch == "nemotron_h" || arch == "nemotron_h_moe") && r.MambaProjInt8
	var sum, exp float64
	for _, name := range names {
		d, ok := dims(name)
		if !ok {
			continue
		}
		n := elems(d)
		if n == 0 {
			continue
		}
		if len(d) < 2 {
			sum += 4 * float64(n)
			continue
		}
		if Qwen4GGUFNgramPaged(arch, name, d) {
			continue // demand-paged from the .gguf mapping, 0 resident bytes
		}
		if nemoInt8 && (strings.HasSuffix(name, ".ssm_in.weight") || strings.HasSuffix(name, ".ssm_out.weight")) {
			sum += r.Int8 * float64(n)
			continue
		}
		if r.MLAProjInt8 && mlaInt8TensorName(name) {
			sum += r.Int8 * float64(n)
			continue
		}
		// Mamba-2 and MLA tensors stay f32 whatever the requested quant, as do Inkling 2's 2-D small tensors: price them at
		// what they cost.
		if F32PinnedTensorName(name) || arch == "inkling2_loop" && inkling2F32Tensor(name) {
			sum += 4 * float64(n)
			continue
		}
		b := r.Matrix * float64(n)
		if r.Layer != nil {
			b = r.Layer(name) * float64(n)
		}
		if name == "token_embd.weight" || name == "output.weight" {
			b = r.Embedding * float64(n)
			if name == head && r.Head > 0 {
				b = r.Head * float64(n)
			}
		}
		if r.Kept != nil {
			if kept, ok := r.Kept(name, d); ok {
				b = kept
			}
		}
		sum += b
		if strings.Contains(name, "_exps") {
			exp += b
		}
	}
	return int64(sum), int64(exp)
}

// SafetensorsWeightBytes is GGUFWeightBytes' safetensors twin: shape-only, 2-D+ tensors at r.Matrix, 1-D norms and biases at f32.
// It prices the requested quant, never the on-disk bytes: a checkpoint is usually f32 or bf16 on disk and shrinks several-fold when
// quantized on load, and an estimate wrong in the refusing direction is worse than none. shape reports ok false for a tensor it cannot read.
func SafetensorsWeightBytes(names []string, shape func(name string) ([]int, bool), r Rates) int64 {
	have := make(map[string]bool, len(names))
	for _, name := range names {
		have[name] = true
	}
	mlxPack := mlxDefaultPackFactor
	if r.MLXBits == 8 {
		mlxPack = 4
	}
	var total float64
	for _, name := range names {
		s, ok := shape(name)
		if !ok {
			continue
		}
		n := elems(s)
		if n == 0 {
			continue
		}
		// A GPTQ/AWQ/NVFP4/MLX auxiliary tensor is consumed during reconstruction and never kept resident.
		if gptqAWQAuxSuffix(name) {
			continue
		}
		// A bundled vision tower or projector loads at its own precision, independent of the text quant; f32 is the default.
		if visionTowerTensorName(name) {
			total += 4 * float64(n)
			continue
		}
		if len(s) < 2 {
			total += 4 * float64(n)
			continue
		}
		if r.MambaProjInt8 && (strings.HasSuffix(name, "mixer.in_proj.weight") || strings.HasSuffix(name, "mixer.out_proj.weight")) {
			total += r.Int8 * float64(n)
			continue
		}
		if r.MLAProjInt8 && mlaInt8TensorName(name) {
			total += r.Int8 * float64(n)
			continue
		}
		if F32PinnedTensorName(name) || inkling2SafetensorsF32Tensor(name) {
			total += 4 * float64(n)
			continue
		}
		if r.Kept != nil {
			if kept, ok := r.Kept(name, s); ok {
				total += kept
				continue
			}
		}
		// A GPTQ/AWQ qweight's on-disk shape is the packed [in/8, out] layout; the load unpacks it to the logical [in, out].
		if strings.HasSuffix(name, ".qweight") {
			n *= gptqAWQPackFactor
		} else if strings.HasSuffix(name, "_blocks") {
			// MXFP4 safetensors (*_blocks U8 [..., nBlocks, 16]): 2 elements per packed byte.
			n *= nvfp4PackFactor
		} else if strings.HasSuffix(name, ".weight_packed") {
			// Fractional-offset 4-bit safetensors (.weight_packed U8 [out, in/2]): 2 elements per packed byte.
			n *= nvfp4PackFactor
		} else if prefix, ok := strings.CutSuffix(name, ".weight"); ok {
			if have[prefix+".weight_scale"] {
				// NVIDIA ModelOpt NVFP4 (.weight U8 [out, in/2]): 2 elements per packed byte.
				n *= nvfp4PackFactor
			} else if have[prefix+".scales"] {
				// MLX quantized (.weight U32 [..., out, in*bits/32]): 8 elements per U32 word at 4-bit, 4 at 8-bit.
				n *= mlxPack
			}
		} else if (strings.HasSuffix(name, ".w13_weight") || strings.HasSuffix(name, ".w2_weight")) && have[name+"_amax"] {
			// Inkling 2 native stacked NVFP4 (w13_weight / w2_weight U8 [E, out, in/2] paired with *_amax): 2 elements per packed byte.
			// MXFP8 layers carry *_scale without *_amax and store 1 FP8 byte per element.
			n *= nvfp4PackFactor
		} else if (strings.HasSuffix(name, ".gate_up_proj") || strings.HasSuffix(name, ".down_proj")) && have[name+"_scale"] {
			// Stacked NVFP4 experts (gate_up_proj / down_proj U8 [E, out, in/2] paired with *_scale): 2 elements per packed byte.
			n *= nvfp4PackFactor
		}
		if embeddingTensorName(name) {
			total += r.Embedding * float64(n)
			continue
		}
		total += r.Matrix * float64(n)
	}
	return int64(total)
}

// KVBytesPerPosition is the flat KV cost of one position: K and V for every layer at kvHeads*headDim, f32 by default, f16 or int8
// (1.125 bytes per element including the per-row scale) when asked. It is 0 when the geometry is unknown. A model whose layers differ
// (hybrid, sliding-window, MLA) is priced per layer by the caller instead; this is the fallback for a geometry with no architecture.
func KVBytesPerPosition(layers, kvHeads, headDim int, kvF16, kvI8 bool) int64 {
	if layers <= 0 || kvHeads <= 0 || headDim <= 0 {
		return 0
	}
	perElem := 4.0
	switch {
	case kvI8:
		perElem = 1.125
	case kvF16:
		perElem = 2
	}
	return int64(2 * perElem * float64(kvHeads*headDim) * float64(layers))
}

// F32PinnedTensorName reports whether a checkpoint tensor name is one the loaders ALWAYS keep resident at f32 regardless of the requested
// quant: a Mamba-2 mixer (Granite-4.0-H's "mamba.*" prefix, GGUF "ssm_*") or an MLA attention projection (GGUF
// "attn_q_a"/"attn_q_b"/"attn_kv_a_mqa"/"attn_kv_b", safetensors "q_a_proj"/"q_b_proj"/"kv_a_proj"/"kv_b_proj").
//
// DELIBERATELY NOT a bare "mixer."/"in_proj"/"out_proj" match: Nemotron-H shares the "mixer." prefix across its Mamba-2 (f32), attention,
// MLP and MoE layer types, and bare "in_proj"/"out_proj" collide with LFM2's conv mixer and qwen3.5/qwen3_next's DeltaNet hybrid, where
// SOME "linear_attn.in_proj_*" sub-tensors are f32 and OTHERS are genuinely quantized, so a name-only classifier cannot tell them apart.
// Nemotron-H's Mamba-2 in_proj/out_proj/conv1d ARE matched, via the full "mixer.in_proj"/"mixer.out_proj"/"mixer.conv1d" compound
// (never bare "mixer." or bare "in_proj"), which no other Nemotron block kind contains.
//
// A quantized load holds MLA's q-LoRA pair at int8 instead (mlaInt8TensorName, checked first).
//
// KNOWN RESIDUAL GAP, left unfixed rather than over-matched: MLA's output projection (self_attn.o_proj.weight / Bailing's dense.weight)
// and a LoRA-less q_proj are held int8 on a quantized load and f32 otherwise, but "o_proj"/"q_proj"/"dense.weight" are ordinary quantizable tensor names in every non-MLA
// family, so they are priced at the load's rate: a small, honest under-estimate at int4
// (TestFitEstimate_f32PinnedMixersAgreeWithResident).
func F32PinnedTensorName(name string) bool {
	for _, s := range []string{
		"ssm_", "mamba.",
		"mixer.in_proj", "mixer.out_proj", "mixer.conv1d", // Nemotron-H Mamba-2 only (see doc comment)
		"attn_q_a", "attn_q_b", "attn_kv_a", "attn_kv_b",
		"q_a_proj", "q_b_proj", "kv_a_proj", "kv_b_proj",
		"_exps.bias", // gpt-oss's expert biases: stacked 2-D in the file, f32 per expert after the load
	} {
		if strings.Contains(name, s) {
			return true
		}
	}
	return false
}

// mlaInt8TensorName reports whether name is an MLA q-LoRA projection, which a quantized load holds as per-row int8. kv_a
// and kv_b are not: they stay f32.
func mlaInt8TensorName(name string) bool {
	for _, s := range []string{"attn_q_a.", "attn_q_b.", "q_a_proj.", "q_b_proj."} {
		if strings.Contains(name, s) {
			return true
		}
	}
	return false
}

// visionTowerTensorName reports whether name belongs to a bundled multimodal vision tower or projector rather than the text decoder.
// The text loader never requests these names, but an estimate walks EVERY tensor in the checkpoint, so it must exclude them or they
// are swept into the text model's per-element quant price.
func visionTowerTensorName(name string) bool {
	return strings.Contains(name, "vision_tower.") || strings.Contains(name, "multi_modal_projector.")
}

// gptqAWQAuxSuffix reports whether name is a GPTQ/AWQ/NVFP4/FP8/MXFP4/MLX auxiliary tensor that is consumed during the one-time
// reconstruct-then-requantize step and never kept resident: pricing it as a weight matrix would double-count storage the load discards.
func gptqAWQAuxSuffix(name string) bool {
	for _, s := range []string{
		".qzeros", ".g_idx", ".scales", ".biases",
		".weight_scale", ".weight_scale_2", ".weight_offset", ".input_scale", ".weight_scale_inv",
		"_scales", "_weight_scale", "_weight_amax", "_weight_outer_scale_denominator",
		"_proj_scale", "_proj_scale_2",
	} {
		if strings.HasSuffix(name, s) {
			return true
		}
	}
	return false
}

// gptqAWQPackFactor is how many 4-bit codes GPTQ/AWQ pack into each int32 along qweight's packed dimension, so qweight's on-disk shape
// under-counts the logical [in, out] matrix by exactly this factor; the load unpacks it and requantizes.
const (
	gptqAWQPackFactor    = 8
	mlxDefaultPackFactor = 8
	nvfp4PackFactor      = 2
)

// embeddingTensorName reports a checkpoint tensor the loaders keep at the embedding precision: a token-embedding table or an untied
// LM head, under the names the supported safetensors families use.
func embeddingTensorName(name string) bool {
	if p, ok := strings.CutSuffix(name, ".weight_packed"); ok {
		name = p + ".weight"
	}
	if name == "output.weight" { // InternLM2's LM head
		return true
	}
	for _, s := range []string{"embed_tokens.weight", "lm_head.weight", "tok_embeddings.weight", "wte.weight", "word_embeddings.weight", "embed_in.weight", "embed_out.weight", "embed.weight", "unembed.weight"} {
		if name == s || strings.HasSuffix(name, "."+s) {
			return true
		}
	}
	return false
}

// Qwen4GGUFNgramPaged reports whether a qwen4exp GGUF tensor is the large PLE n-gram table
// that the loader leaves demand-paged on the .gguf mapping (0 resident bytes, not bulk-read).
func Qwen4GGUFNgramPaged(arch, name string, dims []int) bool {
	return arch == "qwen4exp" && name == "per_layer_token_embd.weight" && elems(dims) > 4*1024*1024
}

// GGUFInFlightSourceBytes is what a direct build of a GGUF holds of its source at once: at most
// workers of the largest bulk-read tensor (excluding demand-paged tensors like Qwen4's PLE table).
// A tensor whose stored size is unknown makes it unbounded (math.MaxInt64).
func GGUFInFlightSourceBytes(names []string, dims func(string) ([]int, bool), tensorBytes func(string) (int, bool), arch string, workers int) int64 {
	var largest int64
	for _, name := range names {
		if d, ok := dims(name); ok && Qwen4GGUFNgramPaged(arch, name, d) {
			continue
		}
		n, ok := tensorBytes(name)
		if !ok {
			return 1<<63 - 1
		}
		largest = max(largest, int64(n))
	}
	return int64(max(workers, 1)) * largest
}

// inkling2F32Tensor reports whether an Inkling 2 GGUF tensor of two or more dimensions loads as f32 (the conv taps, the clip
// scales, the relative-bias profiles, the attention-residual and message queries, the loop controllers). The router's own
// f32 load is priced as every family's router is.
func inkling2F32Tensor(name string) bool {
	for _, s := range []string{"_conv.weight", "_clip.weight", "attn_rel_bias.weight", "_res_query.weight", "loop_msg_query.weight",
		"_ctrl_down.weight", "_ctrl_gain.weight", "_ctrl_forget.weight"} {
		if strings.HasSuffix(name, s) {
			return true
		}
	}
	return false
}

// inkling2SafetensorsF32Tensor reports whether an Inkling 2 safetensors tensor of two or more dimensions stays f32 on load
// (short-conv taps, L2 clip scales, relative-bias profiles, attention-residual and message queries, and loop controllers),
// covering both the HF transformers layout and Thinking Machines' model.llm.* layout.
func inkling2SafetensorsF32Tensor(name string) bool {
	for _, s := range []string{
		"sconv.conv1d.weight", "sconv.static_weight", "sconv.static_w",
		"k_sconv.weight", "v_sconv.weight", "attn_sconv.weight", "mlp_sconv.weight",
		"post_attention_convolution.conv1d.weight", "post_mlp_convolution.conv1d.weight",
		"q_proj.norm.scale", "relative_position_bias.norm.scale", "relative_position_bias.proj",
		"q_l2_clip.scale", "rel_l2_clip.scale", "rel_logits_proj.proj",
		"attention_input.query", "message_input.query",
		"attn_res.attn_queries.", "middle_cycle_cross_pass_",
		"_message_gate.", ".controllers.",
	} {
		if strings.Contains(name, s) {
			return true
		}
	}
	return false
}
