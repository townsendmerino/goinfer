package wbuild

import (
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/safetensors"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/decoder/config"
	"github.com/townsendmerino/goinfer/decoder/quant"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// inkling2STBuild holds one Inkling 2 safetensors build's shared state across globals and physical layers.
// Both Hugging Face transformers checkpoints (model.* / model.language_model.*) and Thinking Machines' native
// checkpoint layout (model.llm.*) are supported, including ModelOpt NVFP4 linear projections, stacked NVFP4
// (amax/outer_scale_denominator) and MXFP8 experts, and padded vocabulary tables.
type inkling2STBuild struct {
	cfg           *config.Config
	arch          *darch.Architecture
	p             *archparts.Inkling2Params
	st            *safetensors.SafetensorsFile
	qc            *quant.Config
	have          map[string]bool
	nativeLLM     bool   // true for Thinking Machines model.llm.* layout, false for HF transformers layout
	basePfx       string // "model.", "model.language_model.", "", or "model.llm."
	quant         QuantMode
	embedInt4     bool
	needCanonical bool
	skipRow4      bool
	sink          *StreamWriter
	id            string
	abort         <-chan struct{}
	h             *Hooks
	msgQueries    [][]float32 // [coreLen][4*hidden], non-nil when LoopPasses > 1
}

// buildInkling2Weights loads an Inkling 2 (inkling2 / inkling2_loop) safetensors checkpoint, either resident (sink == nil,
// expanding physical layers across loop visits so passes share weights) or streamed one physical layer at a time to sink.
func buildInkling2Weights(cfg *config.Config, arch *darch.Architecture, st *safetensors.SafetensorsFile,
	mode QuantMode, embedInt4, needCanonical, skipRow4 bool, sink *StreamWriter, id string, abort <-chan struct{}, h *Hooks) (*darch.Weights, error) {
	qc, err := ParseCheckpointQuantConfig(cfg)
	if err != nil {
		return nil, err
	}
	have := make(map[string]bool, len(st.Names()))
	for _, name := range st.Names() {
		have[name] = true
	}
	b := &inkling2STBuild{
		cfg: cfg, arch: arch, p: arch.Inkling2, st: st, qc: qc, have: have,
		quant: mode, embedInt4: embedInt4, needCanonical: needCanonical, skipRow4: skipRow4,
		sink: sink, id: id, abort: abort, h: h,
	}
	b.detectLayout()

	w := &darch.Weights{Cfg: *cfg, Arch: arch, ST: st, Layers: make([]darch.LayerWeights, arch.NumLayers)}
	if err := b.loadGlobals(w); err != nil {
		return nil, err
	}
	if sink != nil {
		sink.Arch = arch
		if err := sink.WriteHeadGlobals(w, id); err != nil {
			return nil, err
		}
		w.Embed, w.LMHead = linalg.WeightMat{}, linalg.WeightMat{}
		w.Layers = w.Layers[:b.p.PhysLayers]
		if err := StreamLayers(w, arch, sink, func(i int) error { return b.loadLayer(&w.Layers[i], i) }); err != nil {
			return nil, err
		}
		return w, nil
	}
	phys := make([]darch.LayerWeights, b.p.PhysLayers)
	if err := ParallelLayers(b.p.PhysLayers, abort, func(i int) error { return b.loadLayer(&phys[i], i) }); err != nil {
		return nil, err
	}
	for v, vis := range b.p.Visits() {
		w.Layers[v] = phys[vis.Phys]
	}
	return w, nil
}

func (b *inkling2STBuild) detectLayout() {
	if b.have["model.llm.embed.weight"] || b.have["model.llm.embed.weight_packed"] {
		b.nativeLLM = true
		b.basePfx = "model.llm."
		return
	}
	hasEmbed := func(pfx string) bool {
		return b.have[pfx+"embed_tokens.weight"] || b.have[pfx+"embed_tokens.weight_packed"]
	}
	switch {
	case hasEmbed("model.language_model."):
		b.basePfx = "model.language_model."
	case hasEmbed("model."):
		b.basePfx = "model."
	case hasEmbed(""):
		b.basePfx = ""
	default:
		b.basePfx = "model."
	}
}

func (b *inkling2STBuild) lmHeadName() string {
	if b.nativeLLM {
		return b.basePfx + "unembed.weight"
	}
	for _, cand := range []string{"lm_head.weight", b.basePfx + "lm_head.weight", "language_model.lm_head.weight"} {
		pfx := strings.TrimSuffix(cand, ".weight")
		if b.have[cand] || b.have[pfx+".weight_packed"] {
			return cand
		}
	}
	return "lm_head.weight"
}

func (b *inkling2STBuild) loadGlobals(w *darch.Weights) error {
	hidden, vocab, padded := b.arch.HiddenDim, b.arch.VocabSize, b.p.PaddedVocab
	embedMode := b.quant.EmbeddingWith(b.embedInt4)

	embedName := b.basePfx + "embed_tokens.weight"
	embedNormName := b.basePfx + "embed_tokens.embed_norm.weight"
	finalQueryName := b.basePfx + "final_input.query"
	if b.nativeLLM {
		embedName = b.basePfx + "embed.weight"
		embedNormName = b.basePfx + "embed_norm.weight"
		finalQueryName = b.basePfx + "attn_res.output_query"
	}

	var err error
	if w.Embed, err = loadInkling2VocabTable(b.st, b.qc, embedName, vocab, padded, hidden, embedMode, b.needCanonical, b.sink, b.h); err != nil {
		return err
	}
	if w.FinalNorm, err = b.st.TensorF32(b.basePfx+"norm.weight", hidden); err != nil {
		return err
	}
	if w.LMHead, err = loadInkling2VocabTable(b.st, b.qc, b.lmHeadName(), vocab, padded, hidden, embedMode, b.needCanonical, b.sink, b.h); err != nil {
		return err
	}
	b.arch.TiedLMHead = false

	head := &archparts.Inkling2HeadWeights{}
	if head.EmbedNorm, err = b.st.TensorF32(embedNormName, hidden); err != nil {
		return err
	}
	if head.OutputResQuery, err = b.st.TensorF32(finalQueryName, hidden); err != nil {
		return err
	}
	b.arch.Inkling2Head = head

	if b.p.LoopPasses > 1 {
		if b.msgQueries, err = b.loadMessageQueries(); err != nil {
			return err
		}
	}
	return nil
}

// loadMessageQueries reads the cross-pass message queries for every core layer in [LoopStart, LoopEnd), ordered [q, k, v, mlp].
func (b *inkling2STBuild) loadMessageQueries() ([][]float32, error) {
	coreLen, hidden := b.p.LoopEnd-b.p.LoopStart, b.arch.HiddenDim
	if !b.nativeLLM && b.have[b.basePfx+"message_input.query"] {
		flat, err := b.st.TensorF32(b.basePfx+"message_input.query", coreLen, 4, hidden)
		if err != nil {
			return nil, err
		}
		out := make([][]float32, coreLen)
		for j := range coreLen {
			out[j] = slices.Clone(flat[j*4*hidden : (j+1)*4*hidden])
		}
		return out, nil
	}
	qName := b.basePfx + "cross_pass_messages.queries"
	kvName := b.basePfx + "cross_pass_messages.kv_queries"
	if b.nativeLLM {
		qName = b.basePfx + "middle_cycle_cross_pass_queries"
		kvName = b.basePfx + "middle_cycle_cross_pass_kv_queries"
	}
	qFlat, err := b.st.TensorF32(qName, 2*coreLen, hidden)
	if err != nil {
		return nil, err
	}
	kvFlat, err := b.st.TensorF32(kvName, 2*coreLen, hidden)
	if err != nil {
		return nil, err
	}
	out := make([][]float32, coreLen)
	for j := range coreLen {
		row := make([]float32, 4*hidden)
		copy(row[0*hidden:1*hidden], qFlat[2*j*hidden:(2*j+1)*hidden])
		copy(row[1*hidden:2*hidden], kvFlat[2*j*hidden:(2*j+1)*hidden])
		copy(row[2*hidden:3*hidden], kvFlat[(2*j+1)*hidden:(2*j+2)*hidden])
		copy(row[3*hidden:4*hidden], qFlat[(2*j+1)*hidden:(2*j+2)*hidden])
		out[j] = row
	}
	return out, nil
}

// loadInkling2VocabTable loads an Inkling 2 embedding or LM head table whose stored row count is either vocab or
// paddedVocab, exposing only the first vocab rows. Supports unquantized floats and pre-quantized (e.g. NVFP4) tables,
// streaming row-by-row when sink != nil.
func loadInkling2VocabTable(st *safetensors.SafetensorsFile, qc *quant.Config, name string, vocab, paddedVocab, hidden int,
	mode QuantMode, needCanonical bool, sink *StreamWriter, h *Hooks) (linalg.WeightMat, error) {
	storedRows, err := inkling2VocabStoredRows(st, name, vocab, paddedVocab)
	if err != nil {
		return linalg.WeightMat{}, err
	}
	if r := quant.ForTensor(st, qc, name); r != nil {
		return loadQuantizedVocabTable(st, r, name, storedRows, vocab, hidden, mode, needCanonical, sink, h)
	}
	t, err := st.Tensor(name)
	if err != nil {
		return linalg.WeightMat{}, err
	}
	if len(t.Shape) != 2 || t.Shape[0] != storedRows || t.Shape[1] != hidden {
		return linalg.WeightMat{}, fmt.Errorf("decoder(inkling2): %q shape %v, want [%d %d] or [%d %d]",
			name, t.Shape, vocab, hidden, paddedVocab, hidden)
	}
	if sink == nil {
		data, err := t.SubF32(0, vocab*hidden)
		if err != nil {
			return linalg.WeightMat{}, err
		}
		return h.QuantizeEmbedWM(linalg.WrapF32(data, vocab, hidden), mode, needCanonical), nil
	}
	const block = 1024
	return h.StreamQuantizedEmbed(vocab, hidden, mode, needCanonical, !RepackForDecode(sink), block, StreamEmbedWorkers(sink), func() RowReader {
		var buf []float32
		base := -1
		return func(row int, dst []float32) error {
			if base < 0 || row < base || row >= base+block {
				base = row - row%block
				var rerr error
				if buf, rerr = t.SubF32(base*hidden, min(block, vocab-base)*hidden); rerr != nil {
					return rerr
				}
			}
			copy(dst, buf[(row-base)*hidden:(row-base+1)*hidden])
			return nil
		}
	})
}

func inkling2VocabStoredRows(st *safetensors.SafetensorsFile, name string, vocab, paddedVocab int) (int, error) {
	t, err := st.Tensor(name)
	if err != nil {
		pfx := strings.TrimSuffix(name, ".weight")
		if pt, perr := st.Tensor(pfx + ".weight_packed"); perr == nil {
			t, err = pt, nil
		}
	}
	if err != nil {
		return 0, err
	}
	if len(t.Shape) != 2 {
		return 0, fmt.Errorf("decoder(inkling2): %q rank %d, want 2", name, len(t.Shape))
	}
	rows := t.Shape[0]
	if rows != vocab && (paddedVocab <= vocab || rows != paddedVocab) {
		return 0, fmt.Errorf("decoder(inkling2): %q has %d rows, want %d or padded %d", name, rows, vocab, paddedVocab)
	}
	return rows, nil
}

func loadQuantizedVocabTable(st *safetensors.SafetensorsFile, r quant.Reconstructor, name string, storedRows, vocab, hidden int,
	mode QuantMode, needCanonical bool, sink *StreamWriter, h *Hooks) (linalg.WeightMat, error) {
	if t, err := st.Tensor(name); err == nil && (t.DType == "F32" || t.DType == "BF16" || t.DType == "F16") {
		return loadInkling2VocabTable(st, nil, name, vocab, storedRows, hidden, mode, needCanonical, sink, h)
	}
	if rs, ok := r.(quant.RowStreamReconstructor); ok {
		rowInto, err := rs.RowReader2D(st, name, storedRows, hidden)
		if err != nil {
			return linalg.WeightMat{}, err
		}
		if sink != nil {
			return h.StreamQuantizedEmbed(vocab, hidden, mode, needCanonical, !RepackForDecode(sink), 1, StreamEmbedWorkers(sink), func() RowReader { return rowInto })
		}
		data := make([]float32, vocab*hidden)
		for row := range vocab {
			if err := rowInto(row, data[row*hidden:(row+1)*hidden]); err != nil {
				return linalg.WeightMat{}, err
			}
		}
		return h.QuantizeEmbedWM(linalg.WrapF32(data, vocab, hidden), mode, needCanonical), nil
	}
	data, err := r.ReconstructMat2D(st, name, storedRows, hidden)
	if err != nil {
		return linalg.WeightMat{}, err
	}
	data = data[:vocab*hidden]
	if sink == nil {
		return h.QuantizeEmbedWM(linalg.WrapF32(data, vocab, hidden), mode, needCanonical), nil
	}
	readRow := func(row int, dst []float32) error {
		copy(dst, data[row*hidden:(row+1)*hidden])
		return nil
	}
	return h.StreamQuantizedEmbed(vocab, hidden, mode, needCanonical, !RepackForDecode(sink), 1, StreamEmbedWorkers(sink), func() RowReader { return readRow })
}

func (b *inkling2STBuild) loadMatQ(name string, out, in int) (linalg.WeightMat, error) {
	data, _, err := reconstructSafetensorsMat2D(b.st, b.qc, name, out, in)
	if err != nil {
		return linalg.WeightMat{}, err
	}
	return b.h.QuantizeLayerWM(linalg.WrapF32(data, out, in), b.quant, b.needCanonical, b.skipRow4), nil
}

func (b *inkling2STBuild) loadMatF32(name string, out, in int) (linalg.WeightMat, error) {
	data, _, err := reconstructSafetensorsMat2D(b.st, b.qc, name, out, in)
	if err != nil {
		return linalg.WeightMat{}, err
	}
	return linalg.WrapF32(data, out, in), nil
}

func (b *inkling2STBuild) firstPresent(names ...string) string {
	for _, n := range names {
		pfx := strings.TrimSuffix(n, ".weight")
		if b.have[n] || b.have[pfx+".weight_packed"] {
			return n
		}
	}
	return names[0]
}

// loadLayer loads physical Inkling 2 layer i into lw.
func (b *inkling2STBuild) loadLayer(lw *darch.LayerWeights, i int) error {
	a, p := b.arch, b.p
	hidden, nH, nKV, hd, K := a.HiddenDim, a.NumHeads, a.NumKVHeads, a.HeadDim, p.ConvK
	qDim, kvDim := nH*hd, nKV*hd
	swa := p.SWA[i]
	extent := p.RelExtent
	if swa {
		extent = a.SlidingWindow
	}
	lp := fmt.Sprintf("%slayers.%d.", b.basePfx, i)
	x := &archparts.Inkling2LayerWeights{}
	lw.Inkling = x

	if err := b.loadLayerAttn(lw, x, lp, i, swa, hidden, nH, nKV, hd, qDim, kvDim, K, extent); err != nil {
		return err
	}
	if err := b.loadLayerResidualAndLoop(lw, x, lp, i, swa, hidden, K); err != nil {
		return err
	}
	return b.loadLayerMoE(lw, lp, hidden)
}

func (b *inkling2STBuild) loadLayerAttn(lw *darch.LayerWeights, x *archparts.Inkling2LayerWeights, lp string,
	i int, swa bool, hidden, nH, nKV, hd, qDim, kvDim, K, extent int) error {
	var (
		qName, kName, vName, oName, gName, sinkName, relName string
		qClipName, relClipName, relBiasName                  string
		kConvName, vConvName, kProjName, vProjName           string
		qNormName, kNormName, vNormName                      string
	)
	if b.nativeLLM {
		ap := lp + "attn."
		qName, kName, vName, oName = ap+"wq_du.weight", ap+"wk_dv.weight", ap+"wv_dv.weight", ap+"wo_ud.weight"
		gName, sinkName, relName = ap+"gate_attn.weight", ap+"attn_sink_proj.weight", ap+"wr_du.weight"
		qClipName, relClipName, relBiasName = ap+"q_l2_clip.scale", ap+"rel_l2_clip.scale", ap+"rel_logits_proj.proj"
		if swa {
			qNormName = lp + "attn_norm.weight"
			kConvName, vConvName = ap+"k_sconv.weight", ap+"v_sconv.weight"
		} else {
			qNormName, kNormName, vNormName = lp+"q_input_norm.weight", lp+"k_input_norm.weight", lp+"v_input_norm.weight"
			kConvName, vConvName = ap+"k_sconv.static_w", ap+"v_sconv.static_w"
			kProjName, vProjName = ap+"k_sconv.weight_proj", ap+"v_sconv.weight_proj"
		}
	} else {
		ap := lp + "self_attn."
		qName = b.firstPresent(ap+"q_proj.linear.weight", ap+"q_proj.weight")
		kName = b.firstPresent(ap+"k_proj.linear.weight", ap+"k_proj.weight")
		vName = b.firstPresent(ap+"v_proj.linear.weight", ap+"v_proj.weight")
		oName = b.firstPresent(ap+"o_proj.linear.weight", ap+"o_proj.weight")
		gName, sinkName = ap+"o_proj.gate_proj.weight", ap+"sink_proj.weight"
		relName = b.firstPresent(ap+"relative_position_bias.linear.weight", ap+"relative_position_bias.weight")
		qClipName, relClipName, relBiasName = ap+"q_proj.norm.scale", ap+"relative_position_bias.norm.scale", ap+"relative_position_bias.proj"
		if swa {
			qNormName = lp + "input_layernorm.weight"
			kConvName, vConvName = ap+"k_proj.sconv.conv1d.weight", ap+"v_proj.sconv.conv1d.weight"
		} else {
			qNormName, kNormName, vNormName = lp+"q_input_layernorm.weight", lp+"k_input_layernorm.weight", lp+"v_input_layernorm.weight"
			kConvName, vConvName = ap+"k_proj.sconv.static_weight", ap+"v_proj.sconv.static_weight"
			kProjName, vProjName = ap+"k_proj.sconv.weight_proj.weight", ap+"v_proj.sconv.weight_proj.weight"
		}
	}

	var err error
	for _, m := range []struct {
		dst     *linalg.WeightMat
		name    string
		out, in int
	}{
		{&lw.QProj, qName, qDim, hidden},
		{&lw.KProj, kName, kvDim, hidden},
		{&lw.VProj, vName, kvDim, hidden},
		{&lw.OProj, oName, hidden, qDim},
		{&lw.GProj, gName, qDim, hidden},
		{&x.SinkProj, sinkName, nH, hidden},
		{&x.Rel, relName, nH * b.p.DRel, hidden},
	} {
		if *m.dst, err = b.loadMatQ(m.name, m.out, m.in); err != nil {
			return fmt.Errorf("layer %d: %w", i, err)
		}
	}
	if x.QClip, err = b.st.TensorF32(qClipName, nH, hd); err != nil {
		return err
	}
	if x.RelClip, err = b.st.TensorF32(relClipName, nH, b.p.DRel); err != nil {
		return err
	}
	relRaw, err := b.st.TensorF32(relBiasName, b.p.DRel, extent)
	if err != nil {
		return err
	}
	x.RelBias = transposeF32(relRaw, b.p.DRel, extent)

	if lw.PreAttnNorm, err = b.st.TensorF32(qNormName, hidden); err != nil {
		return err
	}
	if swa {
		if x.KConv, err = loadConv1DF32(b.st, kConvName, kvDim, K); err != nil {
			return err
		}
		if x.VConv, err = loadConv1DF32(b.st, vConvName, kvDim, K); err != nil {
			return err
		}
		return nil
	}
	if x.KInpNorm, err = b.st.TensorF32(kNormName, hidden); err != nil {
		return err
	}
	if x.VInpNorm, err = b.st.TensorF32(vNormName, hidden); err != nil {
		return err
	}
	kStatic, err := b.st.TensorF32(kConvName, K, kvDim)
	if err != nil {
		return err
	}
	vStatic, err := b.st.TensorF32(vConvName, K, kvDim)
	if err != nil {
		return err
	}
	x.KConv = flipTransposeStaticConv(kStatic, K, kvDim)
	x.VConv = flipTransposeStaticConv(vStatic, K, kvDim)
	if x.KConvProj, err = b.loadMatQ(kProjName, nKV*K, hidden); err != nil {
		return err
	}
	if x.VConvProj, err = b.loadMatQ(vProjName, nKV*K, hidden); err != nil {
		return err
	}
	return nil
}

func (b *inkling2STBuild) loadLayerResidualAndLoop(lw *darch.LayerWeights, x *archparts.Inkling2LayerWeights,
	lp string, i int, swa bool, hidden, K int) error {
	var attnConvName, ffConvName, mlpNormName, attnResName, mlpResName string
	if b.nativeLLM {
		attnConvName, ffConvName, mlpNormName = lp+"attn_sconv.weight", lp+"mlp_sconv.weight", lp+"mlp_norm.weight"
		attnResName = fmt.Sprintf("%sattn_res.attn_queries.%d", b.basePfx, i-1)
		mlpResName = fmt.Sprintf("%sattn_res.mlp_queries.%d", b.basePfx, i)
	} else {
		attnConvName = lp + "post_attention_convolution.conv1d.weight"
		ffConvName = lp + "post_mlp_convolution.conv1d.weight"
		mlpNormName = lp + "post_attention_layernorm.weight"
		attnResName = lp + "attention_input.query"
		mlpResName = lp + "mlp_input.query"
	}

	var err error
	if x.AttnConv, err = loadConv1DF32(b.st, attnConvName, hidden, K); err != nil {
		return err
	}
	if x.FFConv, err = loadConv1DF32(b.st, ffConvName, hidden, K); err != nil {
		return err
	}
	if lw.PreMLPNorm, err = b.st.TensorF32(mlpNormName, hidden); err != nil {
		return err
	}
	if i > 0 {
		if swa {
			if x.AttnResQuery, err = b.st.TensorF32(attnResName, hidden); err != nil {
				return err
			}
		} else {
			if x.AttnResQuery, err = b.st.TensorF32(attnResName, 3, hidden); err != nil {
				return err
			}
		}
	}
	if x.FFNResQuery, err = b.st.TensorF32(mlpResName, hidden); err != nil {
		return err
	}

	if b.p.LoopPasses > 1 && i >= b.p.LoopStart && i < b.p.LoopEnd {
		x.MsgQuery = b.msgQueries[i-b.p.LoopStart]
		rank := b.p.GateRank
		for c := range 4 {
			var downName, gainName, forgetName string
			if b.nativeLLM {
				kind := [4]string{"attn", "k", "v", "mlp"}[c]
				cp := lp + "controllers." + kind + "."
				downName, gainName, forgetName = cp+"down_weight", cp+"gain_weight", cp+"forget_weight"
			} else {
				kind := [4]string{"q", "k", "v", "mlp"}[c]
				cp := lp + kind + "_message_gate."
				downName, gainName, forgetName = cp+"down_proj.weight", cp+"message_gate_proj.weight", cp+"forget_gate_proj.weight"
			}
			ct := &x.Ctrl[c]
			if ct.Down, _, err = reconstructSafetensorsMat2D(b.st, b.qc, downName, rank, 2*hidden); err != nil {
				return err
			}
			if ct.Gain, _, err = reconstructSafetensorsMat2D(b.st, b.qc, gainName, hidden, rank); err != nil {
				return err
			}
			if ct.Forget, _, err = reconstructSafetensorsMat2D(b.st, b.qc, forgetName, hidden, rank); err != nil {
				return err
			}
		}
	}
	return nil
}

func (b *inkling2STBuild) loadLayerMoE(lw *darch.LayerWeights, lp string, hidden int) error {
	moe := b.arch.MoE
	nExp, inter := moe.NumExperts, moe.IntermediateDim
	mp := lp + "mlp."
	var err error
	// Router stays f32: top-k selection is discrete.
	if lw.Router, err = b.loadMatF32(mp+"gate.weight", nExp, hidden); err != nil {
		return err
	}
	biasName := mp + "gate.e_score_correction_bias"
	if b.nativeLLM || !b.have[biasName] {
		biasName = mp + "gate.bias"
	}
	if lw.RouterBias, err = b.st.TensorF32(biasName, nExp); err != nil {
		return err
	}

	ep := mp + "experts."
	if b.have[ep+"w13_weight"] {
		lw.Experts, err = b.loadStackedExperts(ep+"w13_weight", ep+"w2_weight", nExp, inter, hidden, true)
		return err
	}
	if b.have[ep+"gate_up_proj"] {
		guT, terr := b.st.Tensor(ep + "gate_up_proj")
		if terr != nil {
			return terr
		}
		if guT.DType == "U8" || guT.DType == "F8_E4M3" {
			lw.Experts, err = b.loadStackedExperts(ep+"gate_up_proj", ep+"down_proj", nExp, inter, hidden, false)
			return err
		}
		lw.Experts, err = LoadFusedExperts(b.st, ep+"gate_up_proj", ep+"down_proj",
			nExp, inter, hidden, b.quant, b.needCanonical, b.skipRow4, b.sink, b.h)
		return err
	}
	lw.Experts, err = b.loadPerExpert(ep, nExp, inter, hidden)
	return err
}

func (b *inkling2STBuild) loadPerExpert(ep string, nExp, inter, hidden int) ([]archparts.ExpertWeights, error) {
	experts := make([]archparts.ExpertWeights, nExp)
	err := ForExperts(nExp, b.sink, func(e int) error {
		pfx := fmt.Sprintf("%s%d.", ep, e)
		var gErr, uErr, dErr error
		experts[e].Gate, gErr = b.loadMatQ(pfx+"gate_proj.weight", inter, hidden)
		experts[e].Up, uErr = b.loadMatQ(pfx+"up_proj.weight", inter, hidden)
		experts[e].Down, dErr = b.loadMatQ(pfx+"down_proj.weight", hidden, inter)
		if gErr != nil {
			return gErr
		}
		if uErr != nil {
			return uErr
		}
		return dErr
	})
	return experts, err
}

// loadStackedExperts loads stacked 3-D MoE expert tensors (w13_weight/w2_weight or gate_up_proj/down_proj) stored as
// NVFP4 (U8 + E4M3FN scales + amax/outer_scale_denominator or scale_2), MXFP8 (F8_E4M3 + UE8M0 scales), or plain floats.
// When interleaved is true (w13_weight), even rows are gate and odd rows are up; otherwise the first inter rows are gate
// and the next inter rows are up.
func (b *inkling2STBuild) loadStackedExperts(w13Name, w2Name string, nExp, inter, hidden int, interleaved bool) ([]archparts.ExpertWeights, error) {
	w13T, err := b.st.Tensor(w13Name)
	if err != nil {
		return nil, err
	}
	w2T, err := b.st.Tensor(w2Name)
	if err != nil {
		return nil, err
	}
	switch w13T.DType {
	case "U8":
		return b.loadStackedNVFP4Experts(w13T, w2T, nExp, inter, hidden, interleaved)
	case "F8_E4M3":
		return b.loadStackedMXFP8Experts(w13T, w2T, nExp, inter, hidden, interleaved)
	default:
		return b.loadStackedFloatExperts(w13T, w2T, nExp, inter, hidden, interleaved)
	}
}

func (b *inkling2STBuild) loadStackedFloatExperts(w13T, w2T safetensors.Tensor, nExp, inter, hidden int, interleaved bool) ([]archparts.ExpertWeights, error) {
	if !slices.Equal(w13T.Shape, []int{nExp, 2 * inter, hidden}) {
		return nil, fmt.Errorf("decoder(inkling2): %q shape %v, want [%d %d %d]", w13T.Name, w13T.Shape, nExp, 2*inter, hidden)
	}
	if !slices.Equal(w2T.Shape, []int{nExp, hidden, inter}) {
		return nil, fmt.Errorf("decoder(inkling2): %q shape %v, want [%d %d %d]", w2T.Name, w2T.Shape, nExp, hidden, inter)
	}
	w13Stride, w2Stride := 2*inter*hidden, hidden*inter
	experts := make([]archparts.ExpertWeights, nExp)
	err := ForExperts(nExp, b.sink, func(e int) error {
		w13, err := w13T.SubF32(e*w13Stride, w13Stride)
		if err != nil {
			return err
		}
		w2, err := w2T.SubF32(e*w2Stride, w2Stride)
		if err != nil {
			return err
		}
		gate, up := splitW13Rows(w13, inter, hidden, interleaved)
		experts[e] = archparts.ExpertWeights{
			Gate: b.h.QuantizeLayerWM(linalg.WrapF32(gate, inter, hidden), b.quant, b.needCanonical, b.skipRow4),
			Up:   b.h.QuantizeLayerWM(linalg.WrapF32(up, inter, hidden), b.quant, b.needCanonical, b.skipRow4),
			Down: b.h.QuantizeLayerWM(linalg.WrapF32(slices.Clone(w2), hidden, inter), b.quant, b.needCanonical, b.skipRow4),
		}
		return nil
	})
	return experts, err
}

func (b *inkling2STBuild) loadStackedNVFP4Experts(w13T, w2T safetensors.Tensor, nExp, inter, hidden int, interleaved bool) ([]archparts.ExpertWeights, error) {
	if hidden%quant.NVFP4BlockElems != 0 || inter%quant.NVFP4BlockElems != 0 {
		return nil, fmt.Errorf("decoder(inkling2): NVFP4 stacked experts require hidden (%d) and inter (%d) divisible by %d",
			hidden, inter, quant.NVFP4BlockElems)
	}
	w13P, w13S, w13G, err := b.openStackedNVFP4(w13T, nExp, 2*inter, hidden)
	if err != nil {
		return nil, err
	}
	w2P, w2S, w2G, err := b.openStackedNVFP4(w2T, nExp, hidden, inter)
	if err != nil {
		return nil, err
	}
	w13PRow, w13SRow := hidden/2, hidden/quant.NVFP4BlockElems
	w2PRow, w2SRow := inter/2, inter/quant.NVFP4BlockElems
	experts := make([]archparts.ExpertWeights, nExp)
	err = ForExperts(nExp, b.sink, func(e int) error {
		gate := make([]float32, inter*hidden)
		up := make([]float32, inter*hidden)
		w13PBase := e * 2 * inter * w13PRow
		w13SBase := e * 2 * inter * w13SRow
		for r := range 2 * inter {
			pRow := w13P[w13PBase+r*w13PRow : w13PBase+(r+1)*w13PRow]
			sRow := w13S[w13SBase+r*w13SRow : w13SBase+(r+1)*w13SRow]
			var dst []float32
			if interleaved {
				if r%2 == 0 {
					dst = gate[(r/2)*hidden : (r/2+1)*hidden]
				} else {
					dst = up[(r/2)*hidden : (r/2+1)*hidden]
				}
			} else if r < inter {
				dst = gate[r*hidden : (r+1)*hidden]
			} else {
				dst = up[(r-inter)*hidden : (r-inter+1)*hidden]
			}
			if derr := quant.NVFP4DequantRow(pRow, sRow, w13G[e], hidden, dst); derr != nil {
				return fmt.Errorf("%s expert %d row %d: %w", w13T.Name, e, r, derr)
			}
		}
		down := make([]float32, hidden*inter)
		w2PBase := e * hidden * w2PRow
		w2SBase := e * hidden * w2SRow
		for r := range hidden {
			pRow := w2P[w2PBase+r*w2PRow : w2PBase+(r+1)*w2PRow]
			sRow := w2S[w2SBase+r*w2SRow : w2SBase+(r+1)*w2SRow]
			if derr := quant.NVFP4DequantRow(pRow, sRow, w2G[e], inter, down[r*inter:(r+1)*inter]); derr != nil {
				return fmt.Errorf("%s expert %d row %d: %w", w2T.Name, e, r, derr)
			}
		}
		experts[e] = archparts.ExpertWeights{
			Gate: b.h.QuantizeLayerWM(linalg.WrapF32(gate, inter, hidden), b.quant, b.needCanonical, b.skipRow4),
			Up:   b.h.QuantizeLayerWM(linalg.WrapF32(up, inter, hidden), b.quant, b.needCanonical, b.skipRow4),
			Down: b.h.QuantizeLayerWM(linalg.WrapF32(down, hidden, inter), b.quant, b.needCanonical, b.skipRow4),
		}
		return nil
	})
	return experts, err
}

func (b *inkling2STBuild) openStackedNVFP4(wT safetensors.Tensor, nExp, rows, cols int) (packed []byte, scales, globalScales []float32, err error) {
	if !slices.Equal(wT.Shape, []int{nExp, rows, cols / 2}) {
		return nil, nil, nil, fmt.Errorf("decoder(inkling2): NVFP4 %q shape %v, want [%d %d %d]", wT.Name, wT.Shape, nExp, rows, cols/2)
	}
	if packed, err = wT.Uint8s(); err != nil {
		return nil, nil, nil, err
	}
	scaleName := wT.Name + "_scale"
	scales, err = quant.NVFP4ScaleTensorF32(b.st, scaleName, nExp, rows, cols/quant.NVFP4BlockElems)
	if err != nil {
		return nil, nil, nil, err
	}
	for i, s := range scales {
		if math.IsNaN(float64(s)) || math.IsInf(float64(s), 0) {
			return nil, nil, nil, fmt.Errorf("decoder(inkling2): %q scale[%d] is non-finite", scaleName, i)
		}
	}
	globalScales, err = b.stackedNVFP4OuterScales(wT.Name, nExp)
	if err != nil {
		return nil, nil, nil, err
	}
	return packed, scales, globalScales, nil
}

func (b *inkling2STBuild) stackedNVFP4OuterScales(name string, nExp int) ([]float32, error) {
	out := make([]float32, nExp)
	if b.have[name+"_amax"] {
		amax, err := b.st.TensorF32(name+"_amax", nExp)
		if err != nil {
			return nil, err
		}
		denom, err := b.st.TensorF32(name+"_outer_scale_denominator", 1)
		if err != nil {
			return nil, err
		}
		d := denom[0]
		if math.IsNaN(float64(d)) || math.IsInf(float64(d), 0) || d <= 0 {
			return nil, fmt.Errorf("decoder(inkling2): %s_outer_scale_denominator = %v, want finite positive", name, d)
		}
		for e, a := range amax {
			if math.IsNaN(float64(a)) || math.IsInf(float64(a), 0) || a < 0 {
				return nil, fmt.Errorf("decoder(inkling2): %s_amax[%d] = %v, want finite nonnegative", name, e, a)
			}
			out[e] = a / d
		}
		return out, nil
	}
	if b.have[name+"_scale_2"] {
		vals, err := b.st.TensorF32(name + "_scale_2")
		if err != nil {
			return nil, err
		}
		switch len(vals) {
		case 1:
			for e := range out {
				out[e] = vals[0]
			}
		case nExp:
			copy(out, vals)
		default:
			return nil, fmt.Errorf("decoder(inkling2): %s_scale_2 has %d elements, want 1 or %d", name, len(vals), nExp)
		}
		return out, nil
	}
	for e := range out {
		out[e] = 1
	}
	return out, nil
}

func (b *inkling2STBuild) loadStackedMXFP8Experts(w13T, w2T safetensors.Tensor, nExp, inter, hidden int, interleaved bool) ([]archparts.ExpertWeights, error) {
	const block = 32
	if hidden%block != 0 || inter%block != 0 {
		return nil, fmt.Errorf("decoder(inkling2): MXFP8 stacked experts require hidden (%d) and inter (%d) divisible by %d",
			hidden, inter, block)
	}
	w13Raw, w13Scales, err := b.openStackedMXFP8(w13T, nExp, 2*inter, hidden, block)
	if err != nil {
		return nil, err
	}
	w2Raw, w2Scales, err := b.openStackedMXFP8(w2T, nExp, hidden, inter, block)
	if err != nil {
		return nil, err
	}
	w13SRow, w2SRow := hidden/block, inter/block
	experts := make([]archparts.ExpertWeights, nExp)
	err = ForExperts(nExp, b.sink, func(e int) error {
		gate := make([]float32, inter*hidden)
		up := make([]float32, inter*hidden)
		w13Base, w13SBase := e*2*inter*hidden, e*2*inter*w13SRow
		for r := range 2 * inter {
			var dst []float32
			if interleaved {
				if r%2 == 0 {
					dst = gate[(r/2)*hidden : (r/2+1)*hidden]
				} else {
					dst = up[(r/2)*hidden : (r/2+1)*hidden]
				}
			} else if r < inter {
				dst = gate[r*hidden : (r+1)*hidden]
			} else {
				dst = up[(r-inter)*hidden : (r-inter+1)*hidden]
			}
			if derr := dequantMXFP8Row(w13Raw[w13Base+r*hidden:w13Base+(r+1)*hidden], w13Scales[w13SBase+r*w13SRow:w13SBase+(r+1)*w13SRow], block, dst); derr != nil {
				return fmt.Errorf("%s expert %d row %d: %w", w13T.Name, e, r, derr)
			}
		}
		down := make([]float32, hidden*inter)
		w2Base, w2SBase := e*hidden*inter, e*hidden*w2SRow
		for r := range hidden {
			if derr := dequantMXFP8Row(w2Raw[w2Base+r*inter:w2Base+(r+1)*inter], w2Scales[w2SBase+r*w2SRow:w2SBase+(r+1)*w2SRow], block, down[r*inter:(r+1)*inter]); derr != nil {
				return fmt.Errorf("%s expert %d row %d: %w", w2T.Name, e, r, derr)
			}
		}
		experts[e] = archparts.ExpertWeights{
			Gate: b.h.QuantizeLayerWM(linalg.WrapF32(gate, inter, hidden), b.quant, b.needCanonical, b.skipRow4),
			Up:   b.h.QuantizeLayerWM(linalg.WrapF32(up, inter, hidden), b.quant, b.needCanonical, b.skipRow4),
			Down: b.h.QuantizeLayerWM(linalg.WrapF32(down, hidden, inter), b.quant, b.needCanonical, b.skipRow4),
		}
		return nil
	})
	return experts, err
}

func (b *inkling2STBuild) openStackedMXFP8(wT safetensors.Tensor, nExp, rows, cols, block int) (raw, scales []byte, err error) {
	if !slices.Equal(wT.Shape, []int{nExp, rows, cols}) {
		return nil, nil, fmt.Errorf("decoder(inkling2): MXFP8 %q shape %v, want [%d %d %d]", wT.Name, wT.Shape, nExp, rows, cols)
	}
	if raw, err = wT.Uint8s(); err != nil {
		return nil, nil, err
	}
	sT, err := b.st.Tensor(wT.Name + "_scale")
	if err != nil {
		return nil, nil, err
	}
	if sT.DType != "U8" || !slices.Equal(sT.Shape, []int{nExp, rows, cols / block}) {
		return nil, nil, fmt.Errorf("decoder(inkling2): MXFP8 %q scale shape %v dtype %s, want U8 [%d %d %d]",
			sT.Name, sT.Shape, sT.DType, nExp, rows, cols/block)
	}
	if scales, err = sT.Uint8s(); err != nil {
		return nil, nil, err
	}
	return raw, scales, nil
}

func dequantMXFP8Row(raw, scales []byte, block int, dst []float32) error {
	for g, sb := range scales {
		if sb == 0xFF {
			return fmt.Errorf("UE8M0 scale NaN at block %d", g)
		}
		s := quant.UE8M0Table[sb]
		base := g * block
		for j := range block {
			wb := raw[base+j]
			if wb&0x7F == 0x7F {
				return fmt.Errorf("E4M3FN weight NaN at col %d", base+j)
			}
			dst[base+j] = quant.FP8E4M3Table[wb] * s
		}
	}
	return nil
}

func splitW13Rows(w13 []float32, inter, hidden int, interleaved bool) (gate, up []float32) {
	if !interleaved {
		half := inter * hidden
		return slices.Clone(w13[:half]), slices.Clone(w13[half:])
	}
	gate = make([]float32, inter*hidden)
	up = make([]float32, inter*hidden)
	for r := range inter {
		copy(gate[r*hidden:(r+1)*hidden], w13[(2*r)*hidden:(2*r+1)*hidden])
		copy(up[r*hidden:(r+1)*hidden], w13[(2*r+1)*hidden:(2*r+2)*hidden])
	}
	return gate, up
}

func transposeF32(src []float32, rows, cols int) []float32 {
	dst := make([]float32, rows*cols)
	for r := range rows {
		for c := range cols {
			dst[c*rows+r] = src[r*cols+c]
		}
	}
	return dst
}

// flipTransposeStaticConv converts full-attention static_weight [k, channels] (row lag weights lag steps back) into the
// runtime's [channels, k] layout where tap k-1-lag weights lag steps back.
func flipTransposeStaticConv(src []float32, k, channels int) []float32 {
	dst := make([]float32, k*channels)
	for lag := range k {
		for c := range channels {
			dst[c*k+(k-1-lag)] = src[lag*channels+c]
		}
	}
	return dst
}

func loadConv1DF32(st *safetensors.SafetensorsFile, name string, channels, k int) ([]float32, error) {
	t, err := st.Tensor(name)
	if err != nil {
		return nil, err
	}
	switch {
	case slices.Equal(t.Shape, []int{channels, 1, k}):
		return st.TensorF32(name, channels, 1, k)
	case slices.Equal(t.Shape, []int{channels, k}):
		return st.TensorF32(name, channels, k)
	default:
		return nil, fmt.Errorf("decoder(inkling2): %q shape %v, want [%d 1 %d] or [%d %d]", name, t.Shape, channels, k, channels, k)
	}
}
