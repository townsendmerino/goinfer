package deberta

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/safetensors"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// Config mirrors HuggingFace DebertaV2Config fields needed for sequence classification,
// NLI decision models, and cross-encoder reranking.
type Config struct {
	ModelType             string   `json:"model_type"`
	Architectures         []string `json:"architectures"`
	VocabSize             int      `json:"vocab_size"`
	HiddenSize            int      `json:"hidden_size"`
	EmbeddingSize         int      `json:"embedding_size"`
	IntermediateSize      int      `json:"intermediate_size"`
	NumHiddenLayers       int      `json:"num_hidden_layers"`
	NumAttentionHeads     int      `json:"num_attention_heads"`
	AttentionHeadSize     int      `json:"attention_head_size"`
	HiddenAct             string   `json:"hidden_act"`
	MaxPositionEmbeddings int      `json:"max_position_embeddings"`
	TypeVocabSize         int      `json:"type_vocab_size"`
	LayerNormEps          float64  `json:"layer_norm_eps"`
	RelativeAttention     bool     `json:"relative_attention"`
	MaxRelativePositions  int      `json:"max_relative_positions"`
	PositionBuckets       int      `json:"position_buckets"`
	PositionBiasedInput   *bool    `json:"position_biased_input"`
	PosAttType            []string `json:"pos_att_type"`
	ShareAttKey           bool     `json:"share_att_key"`
	NormRelEbd            string   `json:"norm_rel_ebd"`
	PoolerHiddenSize      int      `json:"pooler_hidden_size"`
	PoolerHiddenAct       string   `json:"pooler_hidden_act"`
	PadTokenID            int      `json:"pad_token_id"`
	CLSTokenID            int      `json:"cls_token_id"`
	SEPTokenID            int      `json:"sep_token_id"`
	BOSTokenID            int      `json:"bos_token_id"`
	EOSTokenID            int      `json:"eos_token_id"`
}

func (c *Config) posBiasedInput() bool {
	if c.PositionBiasedInput == nil {
		return true
	}
	return *c.PositionBiasedInput
}

func (c *Config) normalize() error {
	if c.ModelType != "deberta-v2" && c.ModelType != "deberta" {
		return fmt.Errorf("deberta: unsupported model_type %q", c.ModelType)
	}
	if c.HiddenSize <= 0 || c.IntermediateSize <= 0 || c.NumHiddenLayers <= 0 || c.NumAttentionHeads <= 0 || c.VocabSize <= 0 {
		return fmt.Errorf("deberta: invalid dims hidden=%d inter=%d layers=%d heads=%d vocab=%d",
			c.HiddenSize, c.IntermediateSize, c.NumHiddenLayers, c.NumAttentionHeads, c.VocabSize)
	}
	if c.AttentionHeadSize <= 0 {
		if c.HiddenSize%c.NumAttentionHeads != 0 {
			return fmt.Errorf("deberta: hidden_size %d not divisible by num_attention_heads %d", c.HiddenSize, c.NumAttentionHeads)
		}
		c.AttentionHeadSize = c.HiddenSize / c.NumAttentionHeads
	}
	if c.EmbeddingSize <= 0 {
		c.EmbeddingSize = c.HiddenSize
	}
	if c.HiddenAct == "" {
		c.HiddenAct = "gelu"
	}
	if c.MaxPositionEmbeddings <= 0 {
		c.MaxPositionEmbeddings = 512
	}
	if c.LayerNormEps <= 0 {
		c.LayerNormEps = 1e-7
	}
	if c.MaxRelativePositions < 1 {
		c.MaxRelativePositions = c.MaxPositionEmbeddings
	}
	if c.PoolerHiddenSize <= 0 {
		c.PoolerHiddenSize = c.HiddenSize
	}
	if c.PoolerHiddenAct == "" {
		c.PoolerHiddenAct = "gelu"
	}
	if c.CLSTokenID == 0 {
		c.CLSTokenID = c.BOSTokenID
	}
	if c.SEPTokenID == 0 {
		c.SEPTokenID = c.EOSTokenID
	}
	return nil
}

// IsDeBERTaV2 reports whether dir contains a config.json with model_type "deberta-v2" or "deberta".
func IsDeBERTaV2(dir string) bool {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return false
	}
	var hdr struct {
		ModelType string `json:"model_type"`
	}
	return json.Unmarshal(raw, &hdr) == nil && (hdr.ModelType == "deberta-v2" || hdr.ModelType == "deberta")
}

type layerWeights struct {
	qW, kW, vW, oW     linalg.WeightMat
	qB, kB, vB, oB     []float32
	posKW, posQW       linalg.WeightMat
	posKB, posQB       []float32
	hasPosK, hasPosQ   bool
	attnNormW          []float32
	attnNormB          []float32
	interW, outW       linalg.WeightMat
	interB, outB       []float32
	outNormW, outNormB []float32
}

// Model is a loaded DeBERTa-v2/v3 sequence-classification / NLI / cross-encoder runner.
type Model struct {
	Cfg         Config
	tk          *tokenizer.Tokenizer
	st          *safetensors.SafetensorsFile
	wordEmb     []float32
	posEmb      []float32
	typeEmb     []float32
	embedProjW  linalg.WeightMat
	hasEmbProj  bool
	embNormW    []float32
	embNormB    []float32
	relEmb      []float32
	attSpan     int
	hasC2P      bool
	hasP2C      bool
	layers      []layerWeights
	poolerW     linalg.WeightMat
	poolerB     []float32
	hasPooler   bool
	classifierW linalg.WeightMat
	classifierB []float32
	numLabels   int
}

// Tokenizer returns the loaded tokenizer for this checkpoint.
func (m *Model) Tokenizer() *tokenizer.Tokenizer { return m.tk }

// NumLabels returns the classifier output dimension (1 for rerankers, >=2 for NLI/classification).
func (m *Model) NumLabels() int { return m.numLabels }

// Close releases the underlying mmap'd safetensors file(s).
func (m *Model) Close() error {
	if m == nil || m.st == nil {
		return nil
	}
	err := m.st.Close()
	m.st = nil
	return err
}

type stReader struct{ st *safetensors.SafetensorsFile }

func (r stReader) has(name string) bool {
	_, err := r.st.Tensor(name)
	return err == nil
}

func (r stReader) f32(name string) ([]float32, []int, error) {
	info, err := r.st.Tensor(name)
	if err != nil {
		return nil, nil, fmt.Errorf("deberta: tensor %q: %w", name, err)
	}
	data, err := r.st.TensorF32(name, info.Shape...)
	if err != nil {
		return nil, nil, fmt.Errorf("deberta: tensor %q: %w", name, err)
	}
	return data, info.Shape, nil
}

func (r stReader) mat(name string) (linalg.WeightMat, error) {
	d, sh, err := r.f32(name)
	if err != nil {
		return linalg.WeightMat{}, err
	}
	if len(sh) != 2 {
		return linalg.WeightMat{}, fmt.Errorf("deberta: tensor %q shape %v, want 2D", name, sh)
	}
	return linalg.WrapF32(d, sh[0], sh[1]), nil
}

// Load opens a DeBERTa-v2/v3 sequence-classification checkpoint directory.
func Load(dir string) (*Model, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("deberta: read config.json: %w", err)
	}
	var cfg Config
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("deberta: parse config.json: %w", err)
	}
	if err := cfg.normalize(); err != nil {
		return nil, err
	}
	tk, err := tokenizer.Load(dir)
	if err != nil {
		return nil, fmt.Errorf("deberta: load tokenizer: %w", err)
	}
	resolveSpecialTokens(&cfg, tk)

	idxPath := filepath.Join(dir, "model.safetensors.index.json")
	var st *safetensors.SafetensorsFile
	if _, statErr := os.Stat(idxPath); statErr == nil {
		st, err = safetensors.OpenSafetensorsShardedMmap(idxPath)
	} else {
		st, err = safetensors.OpenSafetensorsMmap(filepath.Join(dir, "model.safetensors"))
	}
	if err != nil {
		return nil, fmt.Errorf("deberta: open safetensors: %w", err)
	}

	m := &Model{Cfg: cfg, tk: tk, st: st}
	rd := stReader{st}
	prefix := "deberta."
	if !rd.has(prefix + "embeddings.word_embeddings.weight") {
		prefix = ""
	}
	if err := m.loadEmbeddings(rd, prefix); err != nil {
		_ = m.Close()
		return nil, err
	}
	m.layers = make([]layerWeights, cfg.NumHiddenLayers)
	for i := range cfg.NumHiddenLayers {
		if err := m.loadLayer(rd, fmt.Sprintf("%sencoder.layer.%d.", prefix, i), &m.layers[i]); err != nil {
			_ = m.Close()
			return nil, err
		}
	}
	if err := m.loadHead(rd); err != nil {
		_ = m.Close()
		return nil, err
	}
	return m, nil
}

func resolveSpecialTokens(cfg *Config, tk *tokenizer.Tokenizer) {
	if cfg.CLSTokenID == 0 {
		for _, tok := range []string{"[CLS]", "<s>"} {
			if id, ok := tk.TokenID(tok); ok {
				cfg.CLSTokenID = id
				break
			}
		}
	}
	if cfg.SEPTokenID == 0 {
		for _, tok := range []string{"[SEP]", "</s>"} {
			if id, ok := tk.TokenID(tok); ok {
				cfg.SEPTokenID = id
				break
			}
		}
	}
}

func (m *Model) loadEmbeddings(rd stReader, prefix string) error {
	var err error
	if m.wordEmb, _, err = rd.f32(prefix + "embeddings.word_embeddings.weight"); err != nil {
		return err
	}
	if m.Cfg.posBiasedInput() && rd.has(prefix+"embeddings.position_embeddings.weight") {
		if m.posEmb, _, err = rd.f32(prefix + "embeddings.position_embeddings.weight"); err != nil {
			return err
		}
	}
	if m.Cfg.TypeVocabSize > 0 && rd.has(prefix+"embeddings.token_type_embeddings.weight") {
		if m.typeEmb, _, err = rd.f32(prefix + "embeddings.token_type_embeddings.weight"); err != nil {
			return err
		}
	}
	if m.Cfg.EmbeddingSize != m.Cfg.HiddenSize && rd.has(prefix+"embeddings.embed_proj.weight") {
		if m.embedProjW, err = rd.mat(prefix + "embeddings.embed_proj.weight"); err != nil {
			return err
		}
		m.hasEmbProj = true
	}
	if m.embNormW, _, err = rd.f32(prefix + "embeddings.LayerNorm.weight"); err != nil {
		return err
	}
	if m.embNormB, _, err = rd.f32(prefix + "embeddings.LayerNorm.bias"); err != nil {
		return err
	}
	if !m.Cfg.RelativeAttention {
		return nil
	}
	m.attSpan = m.Cfg.MaxRelativePositions
	if m.Cfg.PositionBuckets > 0 {
		m.attSpan = m.Cfg.PositionBuckets
	}
	m.hasC2P = slices.Contains(m.Cfg.PosAttType, "c2p")
	m.hasP2C = slices.Contains(m.Cfg.PosAttType, "p2c")
	relRaw, _, err := rd.f32(prefix + "encoder.rel_embeddings.weight")
	if err != nil {
		return err
	}
	if strings.Contains(strings.ToLower(m.Cfg.NormRelEbd), "layer_norm") && rd.has(prefix+"encoder.LayerNorm.weight") {
		nw, _, err := rd.f32(prefix + "encoder.LayerNorm.weight")
		if err != nil {
			return err
		}
		nb, _, err := rd.f32(prefix + "encoder.LayerNorm.bias")
		if err != nil {
			return err
		}
		rows := len(relRaw) / m.Cfg.HiddenSize
		m.relEmb = make([]float32, len(relRaw))
		for r := range rows {
			layerNormInto(m.relEmb[r*m.Cfg.HiddenSize:(r+1)*m.Cfg.HiddenSize], relRaw[r*m.Cfg.HiddenSize:(r+1)*m.Cfg.HiddenSize], nw, nb, m.Cfg.LayerNormEps)
		}
		return nil
	}
	m.relEmb = relRaw
	return nil
}

func (m *Model) loadLayer(rd stReader, lp string, L *layerWeights) error {
	var err error
	if L.qW, err = rd.mat(lp + "attention.self.query_proj.weight"); err != nil {
		return err
	}
	if L.qB, _, err = rd.f32(lp + "attention.self.query_proj.bias"); err != nil {
		return err
	}
	if L.kW, err = rd.mat(lp + "attention.self.key_proj.weight"); err != nil {
		return err
	}
	if L.kB, _, err = rd.f32(lp + "attention.self.key_proj.bias"); err != nil {
		return err
	}
	if L.vW, err = rd.mat(lp + "attention.self.value_proj.weight"); err != nil {
		return err
	}
	if L.vB, _, err = rd.f32(lp + "attention.self.value_proj.bias"); err != nil {
		return err
	}
	if m.Cfg.RelativeAttention && !m.Cfg.ShareAttKey {
		if m.hasC2P && rd.has(lp+"attention.self.pos_key_proj.weight") {
			if L.posKW, err = rd.mat(lp + "attention.self.pos_key_proj.weight"); err != nil {
				return err
			}
			if rd.has(lp + "attention.self.pos_key_proj.bias") {
				if L.posKB, _, err = rd.f32(lp + "attention.self.pos_key_proj.bias"); err != nil {
					return err
				}
			}
			L.hasPosK = true
		}
		if m.hasP2C && rd.has(lp+"attention.self.pos_query_proj.weight") {
			if L.posQW, err = rd.mat(lp + "attention.self.pos_query_proj.weight"); err != nil {
				return err
			}
			if rd.has(lp + "attention.self.pos_query_proj.bias") {
				if L.posQB, _, err = rd.f32(lp + "attention.self.pos_query_proj.bias"); err != nil {
					return err
				}
			}
			L.hasPosQ = true
		}
	}
	if L.oW, err = rd.mat(lp + "attention.output.dense.weight"); err != nil {
		return err
	}
	if L.oB, _, err = rd.f32(lp + "attention.output.dense.bias"); err != nil {
		return err
	}
	if L.attnNormW, _, err = rd.f32(lp + "attention.output.LayerNorm.weight"); err != nil {
		return err
	}
	if L.attnNormB, _, err = rd.f32(lp + "attention.output.LayerNorm.bias"); err != nil {
		return err
	}
	if L.interW, err = rd.mat(lp + "intermediate.dense.weight"); err != nil {
		return err
	}
	if L.interB, _, err = rd.f32(lp + "intermediate.dense.bias"); err != nil {
		return err
	}
	if L.outW, err = rd.mat(lp + "output.dense.weight"); err != nil {
		return err
	}
	if L.outB, _, err = rd.f32(lp + "output.dense.bias"); err != nil {
		return err
	}
	if L.outNormW, _, err = rd.f32(lp + "output.LayerNorm.weight"); err != nil {
		return err
	}
	if L.outNormB, _, err = rd.f32(lp + "output.LayerNorm.bias"); err != nil {
		return err
	}
	return nil
}

func (m *Model) loadHead(rd stReader) error {
	var err error
	if rd.has("pooler.dense.weight") {
		if m.poolerW, err = rd.mat("pooler.dense.weight"); err != nil {
			return err
		}
		if m.poolerB, _, err = rd.f32("pooler.dense.bias"); err != nil {
			return err
		}
		m.hasPooler = true
	}
	if m.classifierW, err = rd.mat("classifier.weight"); err != nil {
		return err
	}
	if m.classifierB, _, err = rd.f32("classifier.bias"); err != nil {
		return err
	}
	m.numLabels = m.classifierW.Rows()
	return nil
}

// makeLogBucketPos mirrors HF DeBERTa-v2 make_log_bucket_position(relPos, bucketSize, maxPos).
func makeLogBucketPos(relPos, bucketSize, maxPos int) int {
	mid := bucketSize / 2
	absPos := relPos
	if absPos < 0 {
		absPos = -absPos
	}
	if absPos <= mid {
		return relPos
	}
	sign := 1
	if relPos < 0 {
		sign = -1
	}
	logPos := int(math.Ceil(math.Log(float64(absPos)/float64(mid))/math.Log(float64(maxPos-1)/float64(mid))*float64(mid-1))) + mid
	return logPos * sign
}

func (m *Model) buildRelativePos(seqLen int) []int {
	rel := make([]int, seqLen*seqLen)
	bucket, maxPos := m.Cfg.PositionBuckets, m.Cfg.MaxRelativePositions
	for i := range seqLen {
		for j := range seqLen {
			d := i - j
			if bucket > 0 && maxPos > 0 {
				d = makeLogBucketPos(d, bucket, maxPos)
			}
			rel[i*seqLen+j] = d
		}
	}
	return rel
}

func (m *Model) embedTokens(ws *linalg.Workspace, ids, tokenTypeIDs []int) ([]float32, error) {
	seqLen, H, E := len(ids), m.Cfg.HiddenSize, m.Cfg.EmbeddingSize
	emb := make([]float32, seqLen*E)
	for t, id := range ids {
		if id < 0 || id >= m.Cfg.VocabSize {
			return nil, fmt.Errorf("deberta: token id %d out of vocab [0,%d)", id, m.Cfg.VocabSize)
		}
		dst := emb[t*E : (t+1)*E]
		copy(dst, m.wordEmb[id*E:(id+1)*E])
		if m.posEmb != nil {
			p := m.posEmb[t*E : (t+1)*E]
			for d := range E {
				dst[d] += p[d]
			}
		}
		if m.typeEmb != nil && len(tokenTypeIDs) == seqLen {
			if tid := tokenTypeIDs[t]; tid >= 0 && tid < m.Cfg.TypeVocabSize {
				te := m.typeEmb[tid*E : (tid+1)*E]
				for d := range E {
					dst[d] += te[d]
				}
			}
		}
	}
	x := make([]float32, seqLen*H)
	if m.hasEmbProj {
		proj := make([]float32, seqLen*H)
		m.embedProjW.MatmulBTInto(ws, emb, proj, seqLen)
		for t := range seqLen {
			layerNormInto(x[t*H:(t+1)*H], proj[t*H:(t+1)*H], m.embNormW, m.embNormB, m.Cfg.LayerNormEps)
		}
		return x, nil
	}
	for t := range seqLen {
		layerNormInto(x[t*H:(t+1)*H], emb[t*H:(t+1)*H], m.embNormW, m.embNormB, m.Cfg.LayerNormEps)
	}
	return x, nil
}

type forwardScratch struct {
	ws                           linalg.Workspace
	qBuf, kBuf, vBuf, ctxBuf     []float32
	posQBuf, posKBuf             []float32
	scores, oBuf, ffnMid, ffnOut []float32
	relPos                       []int
	invScale                     float32
}

// ForwardLogits runs a full bidirectional DeBERTa-v2 forward pass on ids (and optional
// tokenTypeIDs, defaulting to all zeros when nil) and returns the raw classifier logits.
func (m *Model) ForwardLogits(ids []int, tokenTypeIDs []int) ([]float32, error) {
	seqLen := len(ids)
	if seqLen == 0 {
		return nil, fmt.Errorf("deberta: empty input")
	}
	if seqLen > m.Cfg.MaxPositionEmbeddings {
		return nil, fmt.Errorf("deberta: sequence length %d exceeds max_position_embeddings %d", seqLen, m.Cfg.MaxPositionEmbeddings)
	}
	H, inter := m.Cfg.HiddenSize, m.Cfg.IntermediateSize
	allHead := m.Cfg.NumAttentionHeads * m.Cfg.AttentionHeadSize
	relLen := 2 * m.attSpan
	scaleFactor := 1
	if m.Cfg.RelativeAttention {
		if m.hasC2P {
			scaleFactor++
		}
		if m.hasP2C {
			scaleFactor++
		}
	}
	sc := forwardScratch{
		qBuf:     make([]float32, seqLen*allHead),
		kBuf:     make([]float32, seqLen*allHead),
		vBuf:     make([]float32, seqLen*allHead),
		ctxBuf:   make([]float32, seqLen*allHead),
		scores:   make([]float32, seqLen),
		oBuf:     make([]float32, seqLen*H),
		ffnMid:   make([]float32, seqLen*inter),
		ffnOut:   make([]float32, seqLen*H),
		invScale: float32(1.0 / math.Sqrt(float64(m.Cfg.AttentionHeadSize*scaleFactor))),
	}
	if m.Cfg.RelativeAttention {
		sc.relPos = m.buildRelativePos(seqLen)
		if m.hasP2C {
			sc.posQBuf = make([]float32, relLen*allHead)
		}
		if m.hasC2P {
			sc.posKBuf = make([]float32, relLen*allHead)
		}
	}
	x, err := m.embedTokens(&sc.ws, ids, tokenTypeIDs)
	if err != nil {
		return nil, err
	}
	for l := range m.layers {
		m.runLayer(&sc, &m.layers[l], x, seqLen)
	}
	pooled := x[:H]
	if m.hasPooler {
		p := make([]float32, m.Cfg.PoolerHiddenSize)
		m.poolerW.MatmulBTInto(&sc.ws, pooled, p, 1)
		addBias(p, m.poolerB)
		applyAct(p, m.Cfg.PoolerHiddenAct)
		pooled = p
	}
	logits := make([]float32, m.numLabels)
	m.classifierW.MatmulBTInto(&sc.ws, pooled, logits, 1)
	addBias(logits, m.classifierB)
	return logits, nil
}

func (m *Model) runLayer(sc *forwardScratch, L *layerWeights, x []float32, seqLen int) {
	H, inter := m.Cfg.HiddenSize, m.Cfg.IntermediateSize
	nH, hd := m.Cfg.NumAttentionHeads, m.Cfg.AttentionHeadSize
	allHead := nH * hd
	attSpan, relLen := m.attSpan, 2*m.attSpan
	eps := m.Cfg.LayerNormEps

	L.qW.MatmulBTInto(&sc.ws, x, sc.qBuf, seqLen)
	L.kW.MatmulBTInto(&sc.ws, x, sc.kBuf, seqLen)
	L.vW.MatmulBTInto(&sc.ws, x, sc.vBuf, seqLen)
	for t := range seqLen {
		addBias(sc.qBuf[t*allHead:(t+1)*allHead], L.qB)
		addBias(sc.kBuf[t*allHead:(t+1)*allHead], L.kB)
		addBias(sc.vBuf[t*allHead:(t+1)*allHead], L.vB)
	}
	if m.Cfg.RelativeAttention {
		if m.hasC2P {
			kw, kb := &L.kW, L.kB
			if !m.Cfg.ShareAttKey && L.hasPosK {
				kw, kb = &L.posKW, L.posKB
			}
			kw.MatmulBTInto(&sc.ws, m.relEmb[:relLen*H], sc.posKBuf, relLen)
			for r := range relLen {
				addBias(sc.posKBuf[r*allHead:(r+1)*allHead], kb)
			}
		}
		if m.hasP2C {
			qw, qb := &L.qW, L.qB
			if !m.Cfg.ShareAttKey && L.hasPosQ {
				qw, qb = &L.posQW, L.posQB
			}
			qw.MatmulBTInto(&sc.ws, m.relEmb[:relLen*H], sc.posQBuf, relLen)
			for r := range relLen {
				addBias(sc.posQBuf[r*allHead:(r+1)*allHead], qb)
			}
		}
	}

	for h := range nH {
		hOff := h * hd
		for i := range seqLen {
			qi := sc.qBuf[i*allHead+hOff : i*allHead+hOff+hd]
			mx := float32(math.Inf(-1))
			for j := range seqLen {
				kj := sc.kBuf[j*allHead+hOff : j*allHead+hOff+hd]
				s := dotF32(qi, kj) * sc.invScale
				if m.Cfg.RelativeAttention {
					if m.hasC2P {
						idx := clampInt(sc.relPos[i*seqLen+j]+attSpan, 0, relLen-1)
						s += dotF32(qi, sc.posKBuf[idx*allHead+hOff:idx*allHead+hOff+hd]) * sc.invScale
					}
					if m.hasP2C {
						idx := clampInt(-sc.relPos[j*seqLen+i]+attSpan, 0, relLen-1)
						s += dotF32(kj, sc.posQBuf[idx*allHead+hOff:idx*allHead+hOff+hd]) * sc.invScale
					}
				}
				sc.scores[j] = s
				if s > mx {
					mx = s
				}
			}
			var sum float64
			for j := range seqLen {
				w := float32(math.Exp(float64(sc.scores[j] - mx)))
				sc.scores[j] = w
				sum += float64(w)
			}
			invSum := float32(1.0 / sum)
			out := sc.ctxBuf[i*allHead+hOff : i*allHead+hOff+hd]
			clear(out)
			for j := range seqLen {
				w := sc.scores[j] * invSum
				vj := sc.vBuf[j*allHead+hOff : j*allHead+hOff+hd]
				for d := range hd {
					out[d] += w * vj[d]
				}
			}
		}
	}

	L.oW.MatmulBTInto(&sc.ws, sc.ctxBuf, sc.oBuf, seqLen)
	for t := range seqLen {
		xt := x[t*H : (t+1)*H]
		ot := sc.oBuf[t*H : (t+1)*H]
		for d := range H {
			ot[d] += L.oB[d] + xt[d]
		}
		layerNormInto(xt, ot, L.attnNormW, L.attnNormB, eps)
	}
	L.interW.MatmulBTInto(&sc.ws, x, sc.ffnMid, seqLen)
	for t := range seqLen {
		row := sc.ffnMid[t*inter : (t+1)*inter]
		addBias(row, L.interB)
		applyAct(row, m.Cfg.HiddenAct)
	}
	L.outW.MatmulBTInto(&sc.ws, sc.ffnMid, sc.ffnOut, seqLen)
	for t := range seqLen {
		xt := x[t*H : (t+1)*H]
		ft := sc.ffnOut[t*H : (t+1)*H]
		for d := range H {
			ft[d] += L.outB[d] + xt[d]
		}
		layerNormInto(xt, ft, L.outNormW, L.outNormB, eps)
	}
}

// EncodePair tokenizes (query, doc) as [CLS] query [SEP] doc [SEP] with token_type_ids
// (0 for query segment, 1 for doc segment), truncating to MaxPositionEmbeddings.
func (m *Model) EncodePair(query, doc string) ([]int, []int, error) {
	qIDs, err := m.tk.Encode(query, false)
	if err != nil {
		return nil, nil, err
	}
	dIDs, err := m.tk.Encode(doc, false)
	if err != nil {
		return nil, nil, err
	}
	maxPair := m.Cfg.MaxPositionEmbeddings - 3
	if maxPair < 0 {
		maxPair = 0
	}
	for len(qIDs)+len(dIDs) > maxPair {
		if len(dIDs) >= len(qIDs) && len(dIDs) > 0 {
			dIDs = dIDs[:len(dIDs)-1]
		} else if len(qIDs) > 0 {
			qIDs = qIDs[:len(qIDs)-1]
		}
	}
	ids := make([]int, 0, len(qIDs)+len(dIDs)+3)
	types := make([]int, 0, len(qIDs)+len(dIDs)+3)
	ids = append(ids, m.Cfg.CLSTokenID)
	types = append(types, 0)
	ids = append(ids, qIDs...)
	for range qIDs {
		types = append(types, 0)
	}
	ids = append(ids, m.Cfg.SEPTokenID)
	types = append(types, 0)
	ids = append(ids, dIDs...)
	for range dIDs {
		types = append(types, 1)
	}
	ids = append(ids, m.Cfg.SEPTokenID)
	types = append(types, 1)
	return ids, types, nil
}

// ScorePair scores a single (query, document) pair, returning the log-odds relevance score
// and token count. For 1-label rerankers this is logit[0]; for 2-label classifiers it is
// logit[1] - logit[0].
func (m *Model) ScorePair(query, doc string) (float64, int, error) {
	ids, types, err := m.EncodePair(query, doc)
	if err != nil {
		return 0, 0, err
	}
	logits, err := m.ForwardLogits(ids, types)
	if err != nil {
		return 0, 0, err
	}
	if len(logits) == 1 {
		return float64(logits[0]), len(ids), nil
	}
	return float64(logits[1] - logits[0]), len(ids), nil
}

// Rerank scores each document against query, returning scores in document order and total tokens.
func (m *Model) Rerank(query string, docs []string) ([]float64, int, error) {
	scores := make([]float64, len(docs))
	total := 0
	for i, doc := range docs {
		s, n, err := m.ScorePair(query, doc)
		if err != nil {
			return nil, 0, fmt.Errorf("document %d: %w", i, err)
		}
		scores[i] = s
		total += n
	}
	return scores, total, nil
}

func layerNormInto(dst, x, w, b []float32, eps float64) {
	var mean float64
	for _, v := range x {
		mean += float64(v)
	}
	mean /= float64(len(x))
	var vr float64
	for _, v := range x {
		d := float64(v) - mean
		vr += d * d
	}
	inv := float32(1.0 / math.Sqrt(vr/float64(len(x))+eps))
	m32 := float32(mean)
	for i, v := range x {
		dst[i] = (v-m32)*inv*w[i] + b[i]
	}
}

func addBias(x, b []float32) {
	if len(b) == 0 {
		return
	}
	for i := range x {
		x[i] += b[i]
	}
}

func dotF32(a, b []float32) float32 {
	var s float32
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func applyAct(x []float32, act string) {
	switch act {
	case "relu":
		for i, v := range x {
			if v < 0 {
				x[i] = 0
			}
		}
	case "tanh":
		for i, v := range x {
			x[i] = float32(math.Tanh(float64(v)))
		}
	case "silu":
		for i, v := range x {
			x[i] = float32(float64(v) / (1.0 + math.Exp(-float64(v))))
		}
	case "gelu_new", "gelu_fast":
		const c = 0.7978845608028654
		for i, v := range x {
			fv := float64(v)
			x[i] = float32(0.5 * fv * (1.0 + math.Tanh(c*(fv+0.044715*fv*fv*fv))))
		}
	default:
		for i, v := range x {
			fv := float64(v)
			x[i] = float32(0.5 * fv * (1.0 + math.Erf(fv/math.Sqrt2)))
		}
	}
}
