package wbuild

import (
	"fmt"
	"slices"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/safetensors"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/decoder/config"
)

// buildOllamaSweepWeights dispatches the dedicated safetensors loaders for gpt2, starcoder2,
// gpt_bigcode, and qwen so BuildWeightsFromSafetensorsTo stays within its length ceiling.
func buildOllamaSweepWeights(cfg *config.Config, arch *darch.Architecture, st *safetensors.SafetensorsFile, quant QuantMode, embedInt4, needCanonical, skipRow4 bool, lora LoRAMerger, sink *StreamWriter, id string, abort <-chan struct{}, h *Hooks) (*darch.Weights, bool, error) {
	switch arch.Name {
	case "gpt2", "gpt_bigcode", "starcoder2", "qwen":
		if lora != nil {
			return nil, true, fmt.Errorf("decoder: LoRA merge unsupported for the %s layout", arch.Name)
		}
	default:
		return nil, false, nil
	}
	var (
		w   *darch.Weights
		err error
	)
	switch arch.Name {
	case "gpt2":
		w, err = buildGPT2Weights(cfg, arch, st, quant, embedInt4, needCanonical, skipRow4, h)
	case "gpt_bigcode":
		w, err = buildGPTBigCodeWeights(cfg, arch, st, quant, embedInt4, needCanonical, skipRow4, sink, id, abort, h)
	case "starcoder2":
		w, err = buildStarcoder2Weights(cfg, arch, st, quant, embedInt4, needCanonical, skipRow4, sink, id, abort, h)
	case "qwen":
		w, err = buildQwen1Weights(cfg, arch, st, quant, embedInt4, needCanonical, skipRow4, sink, id, abort, h)
	}
	return w, true, err
}

// buildStarcoder2Weights loads StarCoder2 (model_type "starcoder2"): LayerNorm with biases,
// GQA attention with optional QKV/O biases, and non-gated GELU-tanh MLP (c_fc -> c_proj) with
// optional biases. Streams one layer at a time when sink != nil.
func buildStarcoder2Weights(cfg *config.Config, arch *darch.Architecture, st *safetensors.SafetensorsFile, quant QuantMode, embedInt4, needCanonical, skipRow4 bool, sink *StreamWriter, id string, abort <-chan struct{}, h *Hooks) (*darch.Weights, error) {
	hidden, inter, vocab := arch.HiddenDim, arch.IntermediateDim, arch.VocabSize
	qDim, kvDim := arch.NumHeads*arch.HeadDim, arch.NumKVHeads*arch.HeadDim
	w := &darch.Weights{Cfg: *cfg, Arch: arch, ST: st, Layers: make([]darch.LayerWeights, arch.NumLayers)}
	var err error
	q := func(m linalg.WeightMat) linalg.WeightMat {
		return h.QuantizeLayerWM(m, quant, needCanonical, skipRow4)
	}
	if w.Embed, err = loadEmbedTable(st, "model.embed_tokens.weight", vocab, hidden, quant.EmbeddingWith(embedInt4), needCanonical, sink, h); err != nil {
		return nil, err
	}
	if w.FinalNorm, err = st.TensorF32("model.norm.weight", hidden); err != nil {
		return nil, err
	}
	if w.FinalNormBias, err = st.TensorF32("model.norm.bias", hidden); err != nil {
		return nil, err
	}
	if err := loadLMHead(st, "lm_head.weight", w, arch, func(n string) (linalg.WeightMat, error) {
		return loadEmbedTable(st, n, vocab, hidden, quant.EmbeddingWith(embedInt4), needCanonical, sink, h)
	}); err != nil {
		return nil, err
	}
	loadLayer := func(l int) error {
		lw := &w.Layers[l]
		tn := func(suf string) string { return fmt.Sprintf("model.layers.%d.%s", l, suf) }
		var e error
		if lw.PreAttnNorm, e = st.TensorF32(tn("input_layernorm.weight"), hidden); e != nil {
			return e
		}
		if lw.PreAttnNormBias, e = st.TensorF32(tn("input_layernorm.bias"), hidden); e != nil {
			return e
		}
		if lw.PreMLPNorm, e = st.TensorF32(tn("post_attention_layernorm.weight"), hidden); e != nil {
			return e
		}
		if lw.PreMLPNormBias, e = st.TensorF32(tn("post_attention_layernorm.bias"), hidden); e != nil {
			return e
		}
		if lw.QProj, e = LoadMat(st, tn("self_attn.q_proj.weight"), qDim, hidden); e != nil {
			return e
		}
		if lw.KProj, e = LoadMat(st, tn("self_attn.k_proj.weight"), kvDim, hidden); e != nil {
			return e
		}
		if lw.VProj, e = LoadMat(st, tn("self_attn.v_proj.weight"), kvDim, hidden); e != nil {
			return e
		}
		if lw.OProj, e = LoadMat(st, tn("self_attn.o_proj.weight"), hidden, qDim); e != nil {
			return e
		}
		lw.QProj, lw.KProj = q(lw.QProj), q(lw.KProj)
		lw.VProj, lw.OProj = q(lw.VProj), q(lw.OProj)
		if arch.QKVBias {
			if lw.QBias, e = st.TensorF32(tn("self_attn.q_proj.bias"), qDim); e != nil {
				return e
			}
			if lw.KBias, e = st.TensorF32(tn("self_attn.k_proj.bias"), kvDim); e != nil {
				return e
			}
			if lw.VBias, e = st.TensorF32(tn("self_attn.v_proj.bias"), kvDim); e != nil {
				return e
			}
		}
		if arch.OutBias {
			if lw.OBias, e = st.TensorF32(tn("self_attn.o_proj.bias"), hidden); e != nil {
				return e
			}
		}
		if lw.UpProj, e = LoadMat(st, tn("mlp.c_fc.weight"), inter, hidden); e != nil {
			return e
		}
		if lw.DownProj, e = LoadMat(st, tn("mlp.c_proj.weight"), hidden, inter); e != nil {
			return e
		}
		lw.UpProj, lw.DownProj = q(lw.UpProj), q(lw.DownProj)
		if arch.OutBias {
			if lw.UpBias, e = st.TensorF32(tn("mlp.c_fc.bias"), inter); e != nil {
				return e
			}
			if lw.DownBias, e = st.TensorF32(tn("mlp.c_proj.bias"), hidden); e != nil {
				return e
			}
		}
		return nil
	}
	return finishLayers(w, arch, loadLayer, sink, id, abort)
}

// buildGPTBigCodeWeights loads StarCoder 1 / SantaCoder / SQLCoder (model_type "gpt_bigcode"):
// GPT-2-style LayerNorm + learned position table + non-gated GELU-tanh MLP + fused c_attn
// in standard nn.Linear [out, in] layout (not Conv1D), with MQA (kvDim = head_dim) or MHA.
func buildGPTBigCodeWeights(cfg *config.Config, arch *darch.Architecture, st *safetensors.SafetensorsFile, quant QuantMode, embedInt4, needCanonical, skipRow4 bool, sink *StreamWriter, id string, abort <-chan struct{}, h *Hooks) (*darch.Weights, error) {
	hidden, inter, vocab := arch.HiddenDim, arch.IntermediateDim, arch.VocabSize
	kvDim := arch.NumKVHeads * arch.HeadDim
	qkvRows := hidden + 2*kvDim
	w := &darch.Weights{Cfg: *cfg, Arch: arch, ST: st, Layers: make([]darch.LayerWeights, arch.NumLayers)}
	var err error
	pfx := ""
	if _, te := st.Tensor("transformer.wte.weight"); te == nil {
		pfx = "transformer."
	}
	q := func(m linalg.WeightMat) linalg.WeightMat {
		return h.QuantizeLayerWM(m, quant, needCanonical, skipRow4)
	}
	if w.Embed, err = loadEmbedTable(st, pfx+"wte.weight", vocab, hidden, quant.EmbeddingWith(embedInt4), needCanonical, sink, h); err != nil {
		return nil, err
	}
	if w.PosEmbed, err = LoadMat(st, pfx+"wpe.weight", arch.MaxPositions, hidden); err != nil {
		return nil, err
	}
	if w.FinalNorm, err = st.TensorF32(pfx+"ln_f.weight", hidden); err != nil {
		return nil, err
	}
	if w.FinalNormBias, err = st.TensorF32(pfx+"ln_f.bias", hidden); err != nil {
		return nil, err
	}
	if err := loadLMHead(st, "lm_head.weight", w, arch, func(n string) (linalg.WeightMat, error) {
		return loadEmbedTable(st, n, vocab, hidden, quant.EmbeddingWith(embedInt4), needCanonical, sink, h)
	}); err != nil {
		return nil, err
	}
	loadLayer := func(l int) error {
		lw := &w.Layers[l]
		p := fmt.Sprintf("%sh.%d.", pfx, l)
		var e error
		if lw.PreAttnNorm, e = st.TensorF32(p+"ln_1.weight", hidden); e != nil {
			return e
		}
		if lw.PreAttnNormBias, e = st.TensorF32(p+"ln_1.bias", hidden); e != nil {
			return e
		}
		qkv, e := st.TensorF32(p+"attn.c_attn.weight", qkvRows, hidden)
		if e != nil {
			return e
		}
		qEnd := hidden * hidden
		kEnd := qEnd + kvDim*hidden
		lw.QProj = q(linalg.WrapF32(slices.Clone(qkv[:qEnd]), hidden, hidden))
		lw.KProj = q(linalg.WrapF32(slices.Clone(qkv[qEnd:kEnd]), kvDim, hidden))
		lw.VProj = q(linalg.WrapF32(slices.Clone(qkv[kEnd:]), kvDim, hidden))
		qkvB, e := st.TensorF32(p+"attn.c_attn.bias", qkvRows)
		if e != nil {
			return e
		}
		lw.QBias = slices.Clone(qkvB[:hidden])
		lw.KBias = slices.Clone(qkvB[hidden : hidden+kvDim])
		lw.VBias = slices.Clone(qkvB[hidden+kvDim:])
		if lw.OProj, e = LoadMat(st, p+"attn.c_proj.weight", hidden, hidden); e != nil {
			return e
		}
		lw.OProj = q(lw.OProj)
		if lw.OBias, e = st.TensorF32(p+"attn.c_proj.bias", hidden); e != nil {
			return e
		}
		if lw.PreMLPNorm, e = st.TensorF32(p+"ln_2.weight", hidden); e != nil {
			return e
		}
		if lw.PreMLPNormBias, e = st.TensorF32(p+"ln_2.bias", hidden); e != nil {
			return e
		}
		if lw.UpProj, e = LoadMat(st, p+"mlp.c_fc.weight", inter, hidden); e != nil {
			return e
		}
		if lw.DownProj, e = LoadMat(st, p+"mlp.c_proj.weight", hidden, inter); e != nil {
			return e
		}
		lw.UpProj, lw.DownProj = q(lw.UpProj), q(lw.DownProj)
		if lw.UpBias, e = st.TensorF32(p+"mlp.c_fc.bias", inter); e != nil {
			return e
		}
		if lw.DownBias, e = st.TensorF32(p+"mlp.c_proj.bias", hidden); e != nil {
			return e
		}
		return nil
	}
	return finishLayers(w, arch, loadLayer, sink, id, abort)
}

// buildQwen1Weights loads Qwen 1 (model_type "qwen"): RMSNorm, MHA fused c_attn with bias,
// bias-free attn.c_proj, and SwiGLU MLP where mlp.w2 is gate, mlp.w1 is up, and mlp.c_proj is down.
func buildQwen1Weights(cfg *config.Config, arch *darch.Architecture, st *safetensors.SafetensorsFile, quant QuantMode, embedInt4, needCanonical, skipRow4 bool, sink *StreamWriter, id string, abort <-chan struct{}, h *Hooks) (*darch.Weights, error) {
	hidden, inter, vocab := arch.HiddenDim, arch.IntermediateDim, arch.VocabSize
	w := &darch.Weights{Cfg: *cfg, Arch: arch, ST: st, Layers: make([]darch.LayerWeights, arch.NumLayers)}
	var err error
	q := func(m linalg.WeightMat) linalg.WeightMat {
		return h.QuantizeLayerWM(m, quant, needCanonical, skipRow4)
	}
	if w.Embed, err = loadEmbedTable(st, "transformer.wte.weight", vocab, hidden, quant.EmbeddingWith(embedInt4), needCanonical, sink, h); err != nil {
		return nil, err
	}
	if w.FinalNorm, err = st.TensorF32("transformer.ln_f.weight", hidden); err != nil {
		return nil, err
	}
	if err := loadLMHead(st, "lm_head.weight", w, arch, func(n string) (linalg.WeightMat, error) {
		return loadEmbedTable(st, n, vocab, hidden, quant.EmbeddingWith(embedInt4), needCanonical, sink, h)
	}); err != nil {
		return nil, err
	}
	loadLayer := func(l int) error {
		lw := &w.Layers[l]
		p := fmt.Sprintf("transformer.h.%d.", l)
		var e error
		if lw.PreAttnNorm, e = st.TensorF32(p+"ln_1.weight", hidden); e != nil {
			return e
		}
		if lw.PreMLPNorm, e = st.TensorF32(p+"ln_2.weight", hidden); e != nil {
			return e
		}
		qkv, e := st.TensorF32(p+"attn.c_attn.weight", 3*hidden, hidden)
		if e != nil {
			return e
		}
		hh := hidden * hidden
		lw.QProj = q(linalg.WrapF32(slices.Clone(qkv[:hh]), hidden, hidden))
		lw.KProj = q(linalg.WrapF32(slices.Clone(qkv[hh:2*hh]), hidden, hidden))
		lw.VProj = q(linalg.WrapF32(slices.Clone(qkv[2*hh:]), hidden, hidden))
		qkvB, e := st.TensorF32(p+"attn.c_attn.bias", 3*hidden)
		if e != nil {
			return e
		}
		lw.QBias = slices.Clone(qkvB[:hidden])
		lw.KBias = slices.Clone(qkvB[hidden : 2*hidden])
		lw.VBias = slices.Clone(qkvB[2*hidden:])
		if lw.OProj, e = LoadMat(st, p+"attn.c_proj.weight", hidden, hidden); e != nil {
			return e
		}
		lw.OProj = q(lw.OProj)
		if lw.GateProj, e = LoadMat(st, p+"mlp.w2.weight", inter, hidden); e != nil {
			return e
		}
		if lw.UpProj, e = LoadMat(st, p+"mlp.w1.weight", inter, hidden); e != nil {
			return e
		}
		if lw.DownProj, e = LoadMat(st, p+"mlp.c_proj.weight", hidden, inter); e != nil {
			return e
		}
		lw.GateProj, lw.UpProj, lw.DownProj = q(lw.GateProj), q(lw.UpProj), q(lw.DownProj)
		return nil
	}
	return finishLayers(w, arch, loadLayer, sink, id, abort)
}
