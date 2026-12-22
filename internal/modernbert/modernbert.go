package modernbert

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/safetensors"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// Config mirrors HuggingFace ModernBertConfig fields needed for sequence classification / reranking.
type Config struct {
	ModelType              string   `json:"model_type"`
	Architectures          []string `json:"architectures"`
	VocabSize              int      `json:"vocab_size"`
	HiddenSize             int      `json:"hidden_size"`
	IntermediateSize       int      `json:"intermediate_size"`
	NumHiddenLayers        int      `json:"num_hidden_layers"`
	NumAttentionHeads      int      `json:"num_attention_heads"`
	MaxPositionEmbeddings  int      `json:"max_position_embeddings"`
	GlobalAttnEveryNLayers int      `json:"global_attn_every_n_layers"`
	LocalAttention         int      `json:"local_attention"`
	GlobalRoPETheta        float64  `json:"global_rope_theta"`
	LocalRoPETheta         float64  `json:"local_rope_theta"`
	NormEps                float64  `json:"norm_eps"`
	LayerNormEps           float64  `json:"layer_norm_eps"`
	ClassifierPooling      string   `json:"classifier_pooling"`
	CLSTokenID             int      `json:"cls_token_id"`
	SEPTokenID             int      `json:"sep_token_id"`
	BOSTokenID             int      `json:"bos_token_id"`
	EOSTokenID             int      `json:"eos_token_id"`
	PadTokenID             int      `json:"pad_token_id"`
}

func (c *Config) normalize() error {
	if c.ModelType != "modernbert" {
		return fmt.Errorf("modernbert: unsupported model_type %q", c.ModelType)
	}
	if c.HiddenSize <= 0 || c.IntermediateSize <= 0 || c.NumHiddenLayers <= 0 || c.NumAttentionHeads <= 0 || c.VocabSize <= 0 {
		return fmt.Errorf("modernbert: invalid dims hidden=%d inter=%d layers=%d heads=%d vocab=%d",
			c.HiddenSize, c.IntermediateSize, c.NumHiddenLayers, c.NumAttentionHeads, c.VocabSize)
	}
	if c.HiddenSize%c.NumAttentionHeads != 0 {
		return fmt.Errorf("modernbert: hidden_size %d not divisible by num_attention_heads %d", c.HiddenSize, c.NumAttentionHeads)
	}
	if c.GlobalAttnEveryNLayers <= 0 {
		c.GlobalAttnEveryNLayers = 3
	}
	if c.LocalAttention <= 0 {
		c.LocalAttention = 128
	}
	if c.GlobalRoPETheta <= 0 {
		c.GlobalRoPETheta = 160000.0
	}
	if c.LocalRoPETheta <= 0 {
		c.LocalRoPETheta = 10000.0
	}
	if c.NormEps <= 0 {
		c.NormEps = c.LayerNormEps
	}
	if c.NormEps <= 0 {
		c.NormEps = 1e-5
	}
	if c.ClassifierPooling == "" {
		c.ClassifierPooling = "cls"
	}
	if c.CLSTokenID == 0 {
		c.CLSTokenID = c.BOSTokenID
	}
	if c.SEPTokenID == 0 {
		c.SEPTokenID = c.EOSTokenID
	}
	if c.MaxPositionEmbeddings <= 0 {
		c.MaxPositionEmbeddings = 8192
	}
	return nil
}

// IsModernBERT reports whether dir contains a config.json with model_type "modernbert".
func IsModernBERT(dir string) bool {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return false
	}
	var hdr struct {
		ModelType string `json:"model_type"`
	}
	return json.Unmarshal(raw, &hdr) == nil && hdr.ModelType == "modernbert"
}

type layerWeights struct {
	attnNormW []float32 // nil for layer 0 (identity)
	wqkv      linalg.WeightMat
	wo        linalg.WeightMat
	mlpNormW  []float32
	wi        linalg.WeightMat
	woMLP     linalg.WeightMat
	isGlobal  bool
}

// Model is a loaded ModernBERT sequence-classification / cross-encoder runner.
type Model struct {
	Cfg         Config
	tk          *tokenizer.Tokenizer
	st          *safetensors.SafetensorsFile
	tokEmb      []float32 // [vocab, hidden]
	embNormW    []float32 // [hidden]
	layers      []layerWeights
	finalNormW  []float32 // [hidden]
	headDenseW  linalg.WeightMat
	headDenseB  []float32 // optional
	headNormW   []float32 // [hidden]
	classifierW linalg.WeightMat
	classifierB []float32 // [numLabels]
	numLabels   int
	globalInv   []float64
	localInv    []float64
}

// Load loads a ModernBERT sequence-classification checkpoint (config.json, model.safetensors, tokenizer.json).
func Load(dir string) (*Model, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("modernbert: read config.json: %w", err)
	}
	var cfg Config
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("modernbert: parse config.json: %w", err)
	}
	if err := cfg.normalize(); err != nil {
		return nil, err
	}
	tk, err := tokenizer.Load(dir)
	if err != nil {
		return nil, fmt.Errorf("modernbert: load tokenizer: %w", err)
	}
	st, err := openSafetensors(dir)
	if err != nil {
		return nil, fmt.Errorf("modernbert: open weights: %w", err)
	}
	m, err := loadFromSafetensors(cfg, tk, st)
	if err != nil {
		_ = st.Close()
		return nil, err
	}
	m.st = st
	return m, nil
}

// Close releases the underlying mmap'd safetensors file(s).
func (m *Model) Close() error {
	if m == nil || m.st == nil {
		return nil
	}
	err := m.st.Close()
	m.st = nil
	return err
}

// Tokenizer returns the model's loaded tokenizer.
func (m *Model) Tokenizer() *tokenizer.Tokenizer { return m.tk }

func openSafetensors(dir string) (*safetensors.SafetensorsFile, error) {
	idx := filepath.Join(dir, "model.safetensors.index.json")
	if _, err := os.Stat(idx); err == nil {
		return safetensors.OpenSafetensorsShardedMmap(idx)
	}
	return safetensors.OpenSafetensorsMmap(filepath.Join(dir, "model.safetensors"))
}

func loadFromSafetensors(cfg Config, tk *tokenizer.Tokenizer, st *safetensors.SafetensorsFile) (*Model, error) {
	h, inter, v := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	pfx := "model."
	if _, err := st.Tensor("embeddings.tok_embeddings.weight"); err == nil {
		pfx = ""
	}
	m := &Model{
		Cfg:       cfg,
		tk:        tk,
		layers:    make([]layerWeights, cfg.NumHiddenLayers),
		globalInv: ropeInvFreq(h/cfg.NumAttentionHeads, cfg.GlobalRoPETheta),
		localInv:  ropeInvFreq(h/cfg.NumAttentionHeads, cfg.LocalRoPETheta),
	}
	var err error
	if m.tokEmb, err = st.TensorF32(pfx+"embeddings.tok_embeddings.weight", v, h); err != nil {
		return nil, err
	}
	if m.embNormW, err = st.TensorF32(pfx+"embeddings.norm.weight", h); err != nil {
		return nil, err
	}
	for i := range cfg.NumHiddenLayers {
		lp := fmt.Sprintf("%slayers.%d.", pfx, i)
		lw := layerWeights{isGlobal: i%cfg.GlobalAttnEveryNLayers == 0}
		if i > 0 {
			if lw.attnNormW, err = st.TensorF32(lp+"attn_norm.weight", h); err != nil {
				return nil, err
			}
		}
		wqkv, err := st.TensorF32(lp+"attn.Wqkv.weight", 3*h, h)
		if err != nil {
			return nil, err
		}
		lw.wqkv = linalg.WrapF32(wqkv, 3*h, h)
		wo, err := st.TensorF32(lp+"attn.Wo.weight", h, h)
		if err != nil {
			return nil, err
		}
		lw.wo = linalg.WrapF32(wo, h, h)
		if lw.mlpNormW, err = st.TensorF32(lp+"mlp_norm.weight", h); err != nil {
			return nil, err
		}
		wi, err := st.TensorF32(lp+"mlp.Wi.weight", 2*inter, h)
		if err != nil {
			return nil, err
		}
		lw.wi = linalg.WrapF32(wi, 2*inter, h)
		woMLP, err := st.TensorF32(lp+"mlp.Wo.weight", h, inter)
		if err != nil {
			return nil, err
		}
		lw.woMLP = linalg.WrapF32(woMLP, h, inter)
		m.layers[i] = lw
	}
	if m.finalNormW, err = st.TensorF32(pfx+"final_norm.weight", h); err != nil {
		return nil, err
	}
	hdw, err := st.TensorF32("head.dense.weight", h, h)
	if err != nil {
		return nil, err
	}
	m.headDenseW = linalg.WrapF32(hdw, h, h)
	if _, err := st.Tensor("head.dense.bias"); err == nil {
		if m.headDenseB, err = st.TensorF32("head.dense.bias", h); err != nil {
			return nil, err
		}
	}
	if m.headNormW, err = st.TensorF32("head.norm.weight", h); err != nil {
		return nil, err
	}
	ct, err := st.Tensor("classifier.weight")
	if err != nil {
		return nil, fmt.Errorf("modernbert: missing classifier.weight: %w", err)
	}
	if len(ct.Shape) != 2 || ct.Shape[1] != h {
		return nil, fmt.Errorf("modernbert: classifier.weight shape %v want [num_labels, %d]", ct.Shape, h)
	}
	m.numLabels = ct.Shape[0]
	cw, err := st.TensorF32("classifier.weight", m.numLabels, h)
	if err != nil {
		return nil, err
	}
	m.classifierW = linalg.WrapF32(cw, m.numLabels, h)
	if _, err := st.Tensor("classifier.bias"); err == nil {
		if m.classifierB, err = st.TensorF32("classifier.bias", m.numLabels); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// NumLabels returns the classifier output dimension (1 for cross-encoder rerankers, >1 for NLI/classification).
func (m *Model) NumLabels() int { return m.numLabels }

// EncodePair builds [CLS] query [SEP] doc [SEP] token IDs, truncating to MaxPositionEmbeddings.
func (m *Model) EncodePair(query, doc string) ([]int, error) {
	qIDs, err := m.tk.Encode(query, false)
	if err != nil {
		return nil, err
	}
	dIDs, err := m.tk.Encode(doc, false)
	if err != nil {
		return nil, err
	}
	maxContent := m.Cfg.MaxPositionEmbeddings - 3
	if len(qIDs)+len(dIDs) > maxContent {
		if len(qIDs) > maxContent/2 {
			qIDs = qIDs[:maxContent/2]
		}
		if rem := maxContent - len(qIDs); len(dIDs) > rem {
			dIDs = dIDs[:rem]
		}
	}
	ids := make([]int, 0, len(qIDs)+len(dIDs)+3)
	ids = append(ids, m.Cfg.CLSTokenID)
	ids = append(ids, qIDs...)
	ids = append(ids, m.Cfg.SEPTokenID)
	ids = append(ids, dIDs...)
	ids = append(ids, m.Cfg.SEPTokenID)
	return ids, nil
}

// Rerank scores each document against query, returning raw logits (log-odds for numLabels==1) and total token count.
func (m *Model) Rerank(query string, docs []string) ([]float64, int, error) {
	if m.numLabels != 1 {
		return nil, 0, fmt.Errorf("modernbert: Rerank requires num_labels=1, got %d", m.numLabels)
	}
	scores := make([]float64, len(docs))
	totalTokens := 0
	for i, doc := range docs {
		ids, err := m.EncodePair(query, doc)
		if err != nil {
			return nil, 0, fmt.Errorf("document %d: %w", i, err)
		}
		totalTokens += len(ids)
		logits, err := m.ScoreIDs(ids)
		if err != nil {
			return nil, 0, fmt.Errorf("document %d: %w", i, err)
		}
		scores[i] = float64(logits[0])
	}
	return scores, totalTokens, nil
}

// ScoreIDs runs the full ModernBERT encoder + prediction head + classifier on token IDs.
func (m *Model) ScoreIDs(ids []int) ([]float32, error) {
	seq := len(ids)
	if seq == 0 {
		return nil, fmt.Errorf("modernbert: empty input")
	}
	if seq > m.Cfg.MaxPositionEmbeddings {
		return nil, fmt.Errorf("modernbert: sequence length %d exceeds max_position_embeddings %d", seq, m.Cfg.MaxPositionEmbeddings)
	}
	h, inter, nH := m.Cfg.HiddenSize, m.Cfg.IntermediateSize, m.Cfg.NumAttentionHeads
	hd := h / nH
	eps := m.Cfg.NormEps
	halfWin := m.Cfg.LocalAttention / 2

	x := make([]float32, seq*h)
	for i, id := range ids {
		if id < 0 || id >= m.Cfg.VocabSize {
			return nil, fmt.Errorf("modernbert: token id %d out of vocab [0, %d)", id, m.Cfg.VocabSize)
		}
		copy(x[i*h:(i+1)*h], m.tokEmb[id*h:(id+1)*h])
	}
	layerNormNoBiasInPlace(x, m.embNormW, seq, h, eps)

	var ws linalg.Workspace
	normed := make([]float32, seq*h)
	qkvBuf := make([]float32, seq*3*h)
	attnOut := make([]float32, seq*h)
	projBuf := make([]float32, seq*h)
	wiBuf := make([]float32, seq*2*inter)
	gegluBuf := make([]float32, seq*inter)
	scores := make([]float32, seq)
	scale := float32(1.0 / math.Sqrt(float64(hd)))

	for li := range m.layers {
		lw := &m.layers[li]
		inAttn := x
		if lw.attnNormW != nil {
			layerNormNoBiasInto(normed, x, lw.attnNormW, seq, h, eps)
			inAttn = normed
		}
		lw.wqkv.MatmulBTInto(&ws, inAttn, qkvBuf, seq)

		inv := m.localInv
		if lw.isGlobal {
			inv = m.globalInv
		}
		applyRoPEQKV(qkvBuf, seq, nH, hd, inv)

		for head := range nH {
			hOff := head * hd
			for qi := range seq {
				qVec := qkvBuf[qi*3*h+hOff : qi*3*h+hOff+hd]
				lo, hi := 0, seq
				if !lw.isGlobal {
					if qi-halfWin > lo {
						lo = qi - halfWin
					}
					if qi+halfWin+1 < hi {
						hi = qi + halfWin + 1
					}
				}
				maxS := float32(math.Inf(-1))
				for ki := lo; ki < hi; ki++ {
					kVec := qkvBuf[ki*3*h+h+hOff : ki*3*h+h+hOff+hd]
					var dot float32
					for d := range hd {
						dot += qVec[d] * kVec[d]
					}
					s := dot * scale
					scores[ki] = s
					if s > maxS {
						maxS = s
					}
				}
				var sum float32
				for ki := lo; ki < hi; ki++ {
					w := float32(math.Exp(float64(scores[ki] - maxS)))
					scores[ki] = w
					sum += w
				}
				invSum := 1.0 / sum
				dst := attnOut[qi*h+hOff : qi*h+hOff+hd]
				for d := range hd {
					dst[d] = 0
				}
				for ki := lo; ki < hi; ki++ {
					w := scores[ki] * invSum
					vVec := qkvBuf[ki*3*h+2*h+hOff : ki*3*h+2*h+hOff+hd]
					for d := range hd {
						dst[d] += w * vVec[d]
					}
				}
			}
		}
		lw.wo.MatmulBTInto(&ws, attnOut, projBuf, seq)
		for i := range x {
			x[i] += projBuf[i]
		}

		layerNormNoBiasInto(normed, x, lw.mlpNormW, seq, h, eps)
		lw.wi.MatmulBTInto(&ws, normed, wiBuf, seq)
		for t := range seq {
			inPart := wiBuf[t*2*inter : t*2*inter+inter]
			gatePart := wiBuf[t*2*inter+inter : (t+1)*2*inter]
			dst := gegluBuf[t*inter : (t+1)*inter]
			for j := range inter {
				dst[j] = geluErfScalar(inPart[j]) * gatePart[j]
			}
		}
		lw.woMLP.MatmulBTInto(&ws, gegluBuf, projBuf, seq)
		for i := range x {
			x[i] += projBuf[i]
		}
	}

	layerNormNoBiasInPlace(x, m.finalNormW, seq, h, eps)

	pooled := make([]float32, h)
	if m.Cfg.ClassifierPooling == "mean" {
		invSeq := float32(1.0 / float64(seq))
		for t := range seq {
			row := x[t*h : (t+1)*h]
			for d := range h {
				pooled[d] += row[d]
			}
		}
		for d := range h {
			pooled[d] *= invSeq
		}
	} else {
		copy(pooled, x[:h])
	}

	headOut := make([]float32, h)
	m.headDenseW.MatmulBTInto(&ws, pooled, headOut, 1)
	if m.headDenseB != nil {
		for d := range h {
			headOut[d] += m.headDenseB[d]
		}
	}
	for d := range h {
		headOut[d] = geluErfScalar(headOut[d])
	}
	layerNormNoBiasInPlace(headOut, m.headNormW, 1, h, eps)

	logits := make([]float32, m.numLabels)
	m.classifierW.MatmulBTInto(&ws, headOut, logits, 1)
	if m.classifierB != nil {
		for i := range logits {
			logits[i] += m.classifierB[i]
		}
	}
	return logits, nil
}

func ropeInvFreq(headDim int, theta float64) []float64 {
	half := headDim / 2
	inv := make([]float64, half)
	for i := range half {
		inv[i] = 1.0 / math.Pow(theta, float64(2*i)/float64(headDim))
	}
	return inv
}

func applyRoPEQKV(qkv []float32, seq, nH, hd int, inv []float64) {
	half := hd / 2
	h := nH * hd
	for pos := range seq {
		p := float64(pos)
		for head := range nH {
			qBase := pos*3*h + head*hd
			kBase := qBase + h
			for i := range half {
				ang := p * inv[i]
				c, s := float32(math.Cos(ang)), float32(math.Sin(ang))
				q0, q1 := qkv[qBase+i], qkv[qBase+half+i]
				qkv[qBase+i] = q0*c - q1*s
				qkv[qBase+half+i] = q1*c + q0*s
				k0, k1 := qkv[kBase+i], qkv[kBase+half+i]
				qkv[kBase+i] = k0*c - k1*s
				qkv[kBase+half+i] = k1*c + k0*s
			}
		}
	}
}

func layerNormNoBiasInto(dst, src, w []float32, rows, dim int, eps float64) {
	for r := range rows {
		in := src[r*dim : (r+1)*dim]
		out := dst[r*dim : (r+1)*dim]
		var mean float64
		for _, v := range in {
			mean += float64(v)
		}
		mean /= float64(dim)
		var vr float64
		for _, v := range in {
			d := float64(v) - mean
			vr += d * d
		}
		invStd := 1.0 / math.Sqrt(vr/float64(dim)+eps)
		for i, v := range in {
			out[i] = float32((float64(v)-mean)*invStd) * w[i]
		}
	}
}

func layerNormNoBiasInPlace(x, w []float32, rows, dim int, eps float64) {
	layerNormNoBiasInto(x, x, w, rows, dim, eps)
}

func geluErfScalar(x float32) float32 {
	const invSqrt2 = 0.70710678118654752440084436210484903928483593768847
	return float32(0.5 * float64(x) * (1.0 + math.Erf(float64(x)*invSqrt2)))
}
