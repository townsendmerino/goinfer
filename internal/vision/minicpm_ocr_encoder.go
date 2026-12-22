package vision

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/safetensors"
)

// MiniCPMOcrVisionConfig mirrors openbmb/MiniCPM-OCR-1.0's vision_config plus outer merger fields.
type MiniCPMOcrVisionConfig struct {
	HiddenSize        int     `json:"hidden_size"`
	IntermediateSize  int     `json:"intermediate_size"`
	NumHiddenLayers   int     `json:"num_hidden_layers"`
	NumAttentionHeads int     `json:"num_attention_heads"`
	NumChannels       int     `json:"num_channels"`
	ImageSize         int     `json:"image_size"`
	PatchSize         int     `json:"patch_size"`
	LayerNormEps      float64 `json:"layer_norm_eps"`
	HiddenAct         string  `json:"hidden_act"`

	// Outer config.json fields controlling mid-layer vit_merger and post-encoder merger.
	InsertLayerID int `json:"-"`
	MergerTimes   int `json:"-"`
	LLMEmbedDim   int `json:"-"`
}

func (c MiniCPMOcrVisionConfig) validate() error {
	switch {
	case c.HiddenSize <= 0 || c.IntermediateSize <= 0 || c.NumHiddenLayers <= 0 || c.NumAttentionHeads <= 0:
		return fmt.Errorf("minicpm_ocr_vision: invalid dims hidden=%d inter=%d layers=%d heads=%d",
			c.HiddenSize, c.IntermediateSize, c.NumHiddenLayers, c.NumAttentionHeads)
	case c.HiddenSize%c.NumAttentionHeads != 0:
		return fmt.Errorf("minicpm_ocr_vision: hidden_size %d not divisible by num_attention_heads %d",
			c.HiddenSize, c.NumAttentionHeads)
	case c.ImageSize <= 0 || c.PatchSize <= 0 || c.ImageSize%c.PatchSize != 0:
		return fmt.Errorf("minicpm_ocr_vision: image_size %d not divisible by patch_size %d",
			c.ImageSize, c.PatchSize)
	case c.InsertLayerID >= c.NumHiddenLayers:
		return fmt.Errorf("minicpm_ocr_vision: insert_layer_id %d >= num_hidden_layers %d",
			c.InsertLayerID, c.NumHiddenLayers)
	case c.MergerTimes <= 0 || c.LLMEmbedDim <= 0:
		return fmt.Errorf("minicpm_ocr_vision: invalid merger_times=%d llm_embed_dim=%d",
			c.MergerTimes, c.LLMEmbedDim)
	}
	return nil
}

func (c MiniCPMOcrVisionConfig) gridSide() int { return c.ImageSize / c.PatchSize }
func (c MiniCPMOcrVisionConfig) numChannels() int {
	if c.NumChannels > 0 {
		return c.NumChannels
	}
	return 3
}
func (c MiniCPMOcrVisionConfig) patchDim() int {
	return c.numChannels() * c.PatchSize * c.PatchSize
}

type miniCPMOcrAttn struct {
	qW, kW, vW, outW linalg.WeightMat
	qB, kB, vB, outB []float32
}

type miniCPMOcrBlock struct {
	ln1W, ln1B []float32
	attn       miniCPMOcrAttn
	ln2W, ln2B []float32
	fc1W, fc2W linalg.WeightMat
	fc1B, fc2B []float32
}

type miniCPMOcrViTMerger struct {
	ln1W, ln1B       []float32
	attn             miniCPMOcrAttn
	preNormW, preNB  []float32
	lin1W, lin2W     linalg.WeightMat
	lin1B, lin2B     []float32
	windowHiddenSize int
	windowInterSize  int
}

type miniCPMOcrDownsampleMLP struct {
	preNormW, preNB []float32
	lin1W, lin2W    linalg.WeightMat
	lin1B, lin2B    []float32
	inDim, outDim   int
}

// MiniCPMOcrVisionEncoder implements OpenBMB MiniCPM-OCR-1.0's variable-resolution SigLIP
// vision tower with mid-layer 2x2 window-attention resampler (vit_merger) and post-encoder
// 2x2 spatial downsample MLP merger.
type MiniCPMOcrVisionEncoder struct {
	Cfg      MiniCPMOcrVisionConfig
	patchW   linalg.WeightMat // [hidden, patchDim]
	patchB   []float32        // [hidden]
	posEmbed []float32        // [gridSide*gridSide, hidden]
	blocks   []miniCPMOcrBlock
	vitMerge *miniCPMOcrViTMerger
	postLNW  []float32
	postLNB  []float32
	mergers  []miniCPMOcrDownsampleMLP
	maps     towerMaps
}

// Close releases mmap'd weight files held by the encoder.
func (e *MiniCPMOcrVisionEncoder) Close() error { e.maps.close(); return nil }

// LoadMiniCPMOcrVisionEncoder loads a MiniCPM-OCR-1.0 vision tower and merger from dir.
func LoadMiniCPMOcrVisionEncoder(dir string, quant bool) (*MiniCPMOcrVisionEncoder, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("minicpm_ocr_vision: read config.json: %w", err)
	}
	var outer struct {
		ModelType      string                 `json:"model_type"`
		InsertLayerID  *int                   `json:"insert_layer_id"`
		DownsampleMode string                 `json:"downsample_mode"`
		MergerTimes    int                    `json:"merger_times"`
		VisionConfig   MiniCPMOcrVisionConfig `json:"vision_config"`
		TextConfig     struct {
			HiddenSize int `json:"hidden_size"`
		} `json:"text_config"`
	}
	if err := json.Unmarshal(raw, &outer); err != nil {
		return nil, fmt.Errorf("minicpm_ocr_vision: parse config.json: %w", err)
	}
	cfg := outer.VisionConfig
	if cfg.LayerNormEps == 0 {
		cfg.LayerNormEps = 1e-6
	}
	if outer.InsertLayerID != nil {
		cfg.InsertLayerID = *outer.InsertLayerID
	} else {
		cfg.InsertLayerID = 6
	}
	cfg.MergerTimes = outer.MergerTimes
	if cfg.MergerTimes <= 0 {
		cfg.MergerTimes = 1
	}
	cfg.LLMEmbedDim = outer.TextConfig.HiddenSize
	if err := cfg.validate(); err != nil {
		return nil, err
	}

	st, err := openWeights(dir)
	if err != nil {
		return nil, fmt.Errorf("minicpm_ocr_vision: open weights: %w", err)
	}
	enc, err := loadMiniCPMOcrVisionFrom(cfg, st, quant)
	if err != nil {
		_ = st.Close()
		return nil, err
	}
	enc.maps.keep(st)
	return enc, nil
}

func loadMiniCPMOcrVisionFrom(cfg MiniCPMOcrVisionConfig, st *safetensors.SafetensorsFile, quant bool) (*MiniCPMOcrVisionEncoder, error) {
	h, inter, pDim := cfg.HiddenSize, cfg.IntermediateSize, cfg.patchDim()
	vt := tensorPrefix(st, "embeddings.patch_embedding.weight", "model.vision_tower.")
	mp := tensorPrefix(st, "mlp.0.linear_1.weight", "model.merger.")

	enc := &MiniCPMOcrVisionEncoder{Cfg: cfg}
	pw, err := st.TensorF32(vt+"embeddings.patch_embedding.weight", h, cfg.numChannels(), cfg.PatchSize, cfg.PatchSize)
	if err != nil {
		return nil, fmt.Errorf("minicpm_ocr_vision: patch_embedding.weight: %w", err)
	}
	enc.patchW = newQMat(pw, h, pDim, quant)
	if enc.patchB, err = st.TensorF32(vt+"embeddings.patch_embedding.bias", h); err != nil {
		return nil, fmt.Errorf("minicpm_ocr_vision: patch_embedding.bias: %w", err)
	}
	nPos := cfg.gridSide() * cfg.gridSide()
	if enc.posEmbed, err = st.TensorF32(vt+"embeddings.position_embedding.weight", nPos, h); err != nil {
		return nil, fmt.Errorf("minicpm_ocr_vision: position_embedding.weight: %w", err)
	}

	enc.blocks = make([]miniCPMOcrBlock, cfg.NumHiddenLayers)
	for i := range cfg.NumHiddenLayers {
		lp := fmt.Sprintf("%sencoder.layers.%d.", vt, i)
		if enc.blocks[i], err = loadMiniCPMOcrBlock(st, lp, h, inter, quant); err != nil {
			return nil, fmt.Errorf("minicpm_ocr_vision: layer %d: %w", i, err)
		}
	}

	if cfg.InsertLayerID >= 0 {
		vm, err := loadMiniCPMOcrViTMerger(st, vt+"vit_merger.", h, inter, quant)
		if err != nil {
			return nil, fmt.Errorf("minicpm_ocr_vision: vit_merger: %w", err)
		}
		enc.vitMerge = vm
	}

	if enc.postLNW, err = st.TensorF32(vt+"post_layernorm.weight", h); err != nil {
		return nil, fmt.Errorf("minicpm_ocr_vision: post_layernorm.weight: %w", err)
	}
	if enc.postLNB, err = st.TensorF32(vt+"post_layernorm.bias", h); err != nil {
		return nil, fmt.Errorf("minicpm_ocr_vision: post_layernorm.bias: %w", err)
	}

	enc.mergers = make([]miniCPMOcrDownsampleMLP, cfg.MergerTimes)
	for k := range cfg.MergerTimes {
		outDim := h
		if k == cfg.MergerTimes-1 {
			outDim = cfg.LLMEmbedDim
		}
		mlpPfx := fmt.Sprintf("%smlp.%d.", mp, k)
		if enc.mergers[k], err = loadMiniCPMOcrDownsampleMLP(st, mlpPfx, 4*h, outDim, quant); err != nil {
			return nil, fmt.Errorf("minicpm_ocr_vision: merger.mlp.%d: %w", k, err)
		}
	}
	return enc, nil
}

func loadMiniCPMOcrAttn(st *safetensors.SafetensorsFile, pfx string, h int, quant bool) (miniCPMOcrAttn, error) {
	var a miniCPMOcrAttn
	loadProj := func(name string) (linalg.WeightMat, []float32, error) {
		w, err := st.TensorF32(pfx+name+".weight", h, h)
		if err != nil {
			return linalg.WeightMat{}, nil, err
		}
		b, err := st.TensorF32(pfx+name+".bias", h)
		if err != nil {
			return linalg.WeightMat{}, nil, err
		}
		return newQMat(w, h, h, quant), b, nil
	}
	var err error
	if a.qW, a.qB, err = loadProj("q_proj"); err != nil {
		return a, err
	}
	if a.kW, a.kB, err = loadProj("k_proj"); err != nil {
		return a, err
	}
	if a.vW, a.vB, err = loadProj("v_proj"); err != nil {
		return a, err
	}
	if a.outW, a.outB, err = loadProj("out_proj"); err != nil {
		return a, err
	}
	return a, nil
}

func loadMiniCPMOcrBlock(st *safetensors.SafetensorsFile, lp string, h, inter int, quant bool) (miniCPMOcrBlock, error) {
	var b miniCPMOcrBlock
	var err error
	if b.ln1W, err = st.TensorF32(lp+"layer_norm1.weight", h); err != nil {
		return b, err
	}
	if b.ln1B, err = st.TensorF32(lp+"layer_norm1.bias", h); err != nil {
		return b, err
	}
	if b.attn, err = loadMiniCPMOcrAttn(st, lp+"self_attn.", h, quant); err != nil {
		return b, err
	}
	if b.ln2W, err = st.TensorF32(lp+"layer_norm2.weight", h); err != nil {
		return b, err
	}
	if b.ln2B, err = st.TensorF32(lp+"layer_norm2.bias", h); err != nil {
		return b, err
	}
	fc1, err := st.TensorF32(lp+"mlp.fc1.weight", inter, h)
	if err != nil {
		return b, err
	}
	b.fc1W = newQMat(fc1, inter, h, quant)
	if b.fc1B, err = st.TensorF32(lp+"mlp.fc1.bias", inter); err != nil {
		return b, err
	}
	fc2, err := st.TensorF32(lp+"mlp.fc2.weight", h, inter)
	if err != nil {
		return b, err
	}
	b.fc2W = newQMat(fc2, h, inter, quant)
	if b.fc2B, err = st.TensorF32(lp+"mlp.fc2.bias", h); err != nil {
		return b, err
	}
	return b, nil
}

func loadMiniCPMOcrViTMerger(st *safetensors.SafetensorsFile, pfx string, h, inter int, quant bool) (*miniCPMOcrViTMerger, error) {
	wh, wi := 4*h, 4*inter
	m := &miniCPMOcrViTMerger{windowHiddenSize: wh, windowInterSize: wi}
	var err error
	if m.ln1W, err = st.TensorF32(pfx+"layer_norm1.weight", h); err != nil {
		return nil, err
	}
	if m.ln1B, err = st.TensorF32(pfx+"layer_norm1.bias", h); err != nil {
		return nil, err
	}
	if m.attn, err = loadMiniCPMOcrAttn(st, pfx+"self_attn.", h, quant); err != nil {
		return nil, err
	}
	if m.preNormW, err = st.TensorF32(pfx+"pre_norm.weight", wh); err != nil {
		return nil, err
	}
	if m.preNB, err = st.TensorF32(pfx+"pre_norm.bias", wh); err != nil {
		return nil, err
	}
	l1, err := st.TensorF32(pfx+"linear_1.weight", wi, wh)
	if err != nil {
		return nil, err
	}
	m.lin1W = newQMat(l1, wi, wh, quant)
	if m.lin1B, err = st.TensorF32(pfx+"linear_1.bias", wi); err != nil {
		return nil, err
	}
	l2, err := st.TensorF32(pfx+"linear_2.weight", h, wi)
	if err != nil {
		return nil, err
	}
	m.lin2W = newQMat(l2, h, wi, quant)
	if m.lin2B, err = st.TensorF32(pfx+"linear_2.bias", h); err != nil {
		return nil, err
	}
	return m, nil
}

func loadMiniCPMOcrDownsampleMLP(st *safetensors.SafetensorsFile, pfx string, inDim, outDim int, quant bool) (miniCPMOcrDownsampleMLP, error) {
	m := miniCPMOcrDownsampleMLP{inDim: inDim, outDim: outDim}
	var err error
	if m.preNormW, err = st.TensorF32(pfx+"pre_norm.weight", inDim); err != nil {
		return m, err
	}
	if m.preNB, err = st.TensorF32(pfx+"pre_norm.bias", inDim); err != nil {
		return m, err
	}
	l1, err := st.TensorF32(pfx+"linear_1.weight", inDim, inDim)
	if err != nil {
		return m, err
	}
	m.lin1W = newQMat(l1, inDim, inDim, quant)
	if m.lin1B, err = st.TensorF32(pfx+"linear_1.bias", inDim); err != nil {
		return m, err
	}
	l2, err := st.TensorF32(pfx+"linear_2.weight", outDim, inDim)
	if err != nil {
		return m, err
	}
	m.lin2W = newQMat(l2, outDim, inDim, quant)
	if m.lin2B, err = st.TensorF32(pfx+"linear_2.bias", outDim); err != nil {
		return m, err
	}
	return m, nil
}

// ForwardSlice encodes one NCHW image slice ([C, gridH*patch, gridW*patch]) through the
// SigLIP encoder, mid-layer 2x2 window-attention vit_merger, post_layernorm, and 2x2
// spatial downsample merger, returning [numTokens * llm_embed_dim] and numTokens.
func (e *MiniCPMOcrVisionEncoder) ForwardSlice(nchw []float32, gridH, gridW int) ([]float32, int, error) {
	cfg := e.Cfg
	div := 1 << cfg.MergerTimes
	if e.vitMerge != nil {
		div *= 2
	}
	if gridH <= 0 || gridW <= 0 || gridH%div != 0 || gridW%div != 0 {
		return nil, 0, fmt.Errorf("minicpm_ocr_vision: grid (%d,%d) must be positive multiples of %d", gridH, gridW, div)
	}
	ch, p := cfg.numChannels(), cfg.PatchSize
	imgH, imgW := gridH*p, gridW*p
	if len(nchw) != ch*imgH*imgW {
		return nil, 0, fmt.Errorf("minicpm_ocr_vision: nchw len %d, want %d ([%d,%d,%d])", len(nchw), ch*imgH*imgW, ch, imgH, imgW)
	}

	ws := &linalg.Workspace{}
	nP := gridH * gridW
	hDim := cfg.HiddenSize
	pDim := cfg.patchDim()

	// Extract [nP, pDim] patches in [C, p, p] layout matching nn.Conv2d valid stride=p.
	patches := make([]float32, nP*pDim)
	for pr := range gridH {
		for pc := range gridW {
			dst := patches[(pr*gridW+pc)*pDim:]
			di := 0
			for c := range ch {
				cOff := c * imgH * imgW
				for dy := range p {
					rowOff := cOff + (pr*p+dy)*imgW + pc*p
					copy(dst[di:di+p], nchw[rowOff:rowOff+p])
					di += p
				}
			}
		}
	}

	hidden := make([]float32, nP*hDim)
	e.patchW.MatmulBTInto(ws, patches, hidden, nP)
	addBias(hidden, e.patchB, nP, hDim)

	// Add nearest-neighbor 2D position embeddings (matching transformers get_vision_nearest_position_ids).
	posIDs := miniCPMOcrNearestPosIDs(gridH, gridW, cfg.gridSide())
	for i, pid := range posIDs {
		dst := hidden[i*hDim : (i+1)*hDim]
		src := e.posEmbed[pid*hDim : (pid+1)*hDim]
		for j := range hDim {
			dst[j] += src[j]
		}
	}

	curH, curW := gridH, gridW
	for idx := range e.blocks {
		hidden = e.runBlock(&e.blocks[idx], hidden, curH*curW, ws)
		if e.vitMerge != nil && idx == cfg.InsertLayerID {
			hidden = e.runViTMerger(hidden, curH, curW, ws)
			curH /= 2
			curW /= 2
		}
	}

	hidden = layerNorm(hidden, e.postLNW, e.postLNB, curH*curW, hDim, cfg.LayerNormEps)

	for k := range e.mergers {
		merged := spatialMerge2x2(hidden, curH, curW, hDim)
		curH /= 2
		curW /= 2
		nTok := curH * curW
		m := &e.mergers[k]
		normed := layerNorm(merged, m.preNormW, m.preNB, nTok, m.inDim, 1e-6)
		mid := make([]float32, nTok*m.inDim)
		m.lin1W.MatmulBTInto(ws, normed, mid, nTok)
		addBias(mid, m.lin1B, nTok, m.inDim)
		geluErfInPlace(mid)
		out := make([]float32, nTok*m.outDim)
		m.lin2W.MatmulBTInto(ws, mid, out, nTok)
		addBias(out, m.lin2B, nTok, m.outDim)
		hidden = out
		hDim = m.outDim
	}

	return hidden, curH * curW, nil
}

func (e *MiniCPMOcrVisionEncoder) runBlock(b *miniCPMOcrBlock, x []float32, nTok int, ws *linalg.Workspace) []float32 {
	h, inter := e.Cfg.HiddenSize, e.Cfg.IntermediateSize
	norm1 := layerNorm(x, b.ln1W, b.ln1B, nTok, h, e.Cfg.LayerNormEps)
	attOut := e.runAttn(&b.attn, norm1, nTok, nTok, ws)
	addResidual(x, attOut)

	norm2 := layerNorm(x, b.ln2W, b.ln2B, nTok, h, e.Cfg.LayerNormEps)
	fc1 := make([]float32, nTok*inter)
	b.fc1W.MatmulBTInto(ws, norm2, fc1, nTok)
	addBias(fc1, b.fc1B, nTok, inter)
	geluTanh(fc1)
	fc2 := make([]float32, nTok*h)
	b.fc2W.MatmulBTInto(ws, fc1, fc2, nTok)
	addBias(fc2, b.fc2B, nTok, h)
	addResidual(x, fc2)
	return x
}

// runViTMerger applies 2x2 window self-attention + residual, then 2x2 concat MLP + mean residual.
func (e *MiniCPMOcrVisionEncoder) runViTMerger(x []float32, gridH, gridW int, ws *linalg.Workspace) []float32 {
	m := e.vitMerge
	h := e.Cfg.HiddenSize
	nTok := gridH * gridW
	nWin := nTok / 4

	// Reorder tokens into contiguous 2x2 windows.
	winX := make([]float32, nTok*h)
	dstTok := 0
	for wr := range gridH / 2 {
		for wc := range gridW / 2 {
			for dr := range 2 {
				for dc := range 2 {
					srcIdx := (wr*2+dr)*gridW + (wc*2 + dc)
					copy(winX[dstTok*h:(dstTok+1)*h], x[srcIdx*h:(srcIdx+1)*h])
					dstTok++
				}
			}
		}
	}

	norm1 := layerNorm(winX, m.ln1W, m.ln1B, nTok, h, e.Cfg.LayerNormEps)
	attOut := e.runAttn(&m.attn, norm1, nTok, 4, ws)
	addResidual(winX, attOut)

	// Patch residual is the mean across the 4 tokens in each 2x2 window.
	patchRes := make([]float32, nWin*h)
	for w := range nWin {
		dst := patchRes[w*h : (w+1)*h]
		for k := range 4 {
			src := winX[(w*4+k)*h : (w*4+k+1)*h]
			for j := range h {
				dst[j] += src[j]
			}
		}
		for j := range h {
			dst[j] *= 0.25
		}
	}

	normed := layerNorm(winX, m.preNormW, m.preNB, nWin, m.windowHiddenSize, e.Cfg.LayerNormEps)
	mid := make([]float32, nWin*m.windowInterSize)
	m.lin1W.MatmulBTInto(ws, normed, mid, nWin)
	addBias(mid, m.lin1B, nWin, m.windowInterSize)
	geluTanh(mid)
	out := make([]float32, nWin*h)
	m.lin2W.MatmulBTInto(ws, mid, out, nWin)
	addBias(out, m.lin2B, nWin, h)
	addResidual(out, patchRes)
	return out
}

// runAttn computes bidirectional multi-head self-attention in chunks of chunkSize tokens
// (chunkSize == nTok for full-slice attention, chunkSize == 4 for 2x2 window attention).
func (e *MiniCPMOcrVisionEncoder) runAttn(a *miniCPMOcrAttn, x []float32, nTok, chunkSize int, ws *linalg.Workspace) []float32 {
	h := e.Cfg.HiddenSize
	nH := e.Cfg.NumAttentionHeads
	hd := h / nH
	scale := 1.0 / math.Sqrt(float64(hd))

	q := make([]float32, nTok*h)
	k := make([]float32, nTok*h)
	v := make([]float32, nTok*h)
	a.qW.MatmulBTInto(ws, x, q, nTok)
	addBias(q, a.qB, nTok, h)
	a.kW.MatmulBTInto(ws, x, k, nTok)
	addBias(k, a.kB, nTok, h)
	a.vW.MatmulBTInto(ws, x, v, nTok)
	addBias(v, a.vB, nTok, h)

	ctx := make([]float32, nTok*h)
	scores := make([]float64, chunkSize)
	for base := 0; base < nTok; base += chunkSize {
		for head := range nH {
			hOff := head * hd
			for qi := range chunkSize {
				qRow := q[(base+qi)*h+hOff : (base+qi)*h+hOff+hd]
				mx := math.Inf(-1)
				for ki := range chunkSize {
					kRow := k[(base+ki)*h+hOff : (base+ki)*h+hOff+hd]
					var dot float64
					for d := range hd {
						dot += float64(qRow[d]) * float64(kRow[d])
					}
					s := dot * scale
					scores[ki] = s
					if s > mx {
						mx = s
					}
				}
				var sum float64
				for ki := range chunkSize {
					eVal := math.Exp(scores[ki] - mx)
					scores[ki] = eVal
					sum += eVal
				}
				invSum := 1.0 / sum
				cRow := ctx[(base+qi)*h+hOff : (base+qi)*h+hOff+hd]
				for ki := range chunkSize {
					w := scores[ki] * invSum
					vRow := v[(base+ki)*h+hOff : (base+ki)*h+hOff+hd]
					for d := range hd {
						cRow[d] += float32(w * float64(vRow[d]))
					}
				}
			}
		}
	}

	out := make([]float32, nTok*h)
	a.outW.MatmulBTInto(ws, ctx, out, nTok)
	addBias(out, a.outB, nTok, h)
	return out
}

func spatialMerge2x2(x []float32, gridH, gridW, dim int) []float32 {
	mH, mW := gridH/2, gridW/2
	out := make([]float32, mH*mW*4*dim)
	idx := 0
	for r := range mH {
		for c := range mW {
			for dr := range 2 {
				for dc := range 2 {
					src := (r*2+dr)*gridW + (c*2 + dc)
					copy(out[idx*dim:(idx+1)*dim], x[src*dim:(src+1)*dim])
					idx++
				}
			}
		}
	}
	return out
}

// miniCPMOcrNearestPosIDs matches transformers.vision_utils.get_vision_nearest_position_ids.
func miniCPMOcrNearestPosIDs(height, width, numPatchesPerSide int) []int {
	step := float32(1.0 / float64(numPatchesPerSide))
	var bounds []float32
	for v := step; v < 1.0; v += step {
		bounds = append(bounds, v)
	}
	bucketizeRight := func(x float32) int {
		lo, hi := 0, len(bounds)
		for lo < hi {
			mid := (lo + hi) / 2
			if bounds[mid] <= x {
				lo = mid + 1
			} else {
				hi = mid
			}
		}
		if lo >= numPatchesPerSide {
			lo = numPatchesPerSide - 1
		}
		return lo
	}
	out := make([]int, 0, height*width)
	for r := range height {
		bh := bucketizeRight(float32(r) / float32(height))
		for c := range width {
			bw := bucketizeRight(float32(c) / float32(width))
			out = append(out, bh*numPatchesPerSide+bw)
		}
	}
	return out
}

func geluErfInPlace(x []float32) {
	const invSqrt2 = 0.7071067811865475
	for i, v := range x {
		f := float64(v)
		x[i] = float32(0.5 * f * (1.0 + math.Erf(f*invSqrt2)))
	}
}
