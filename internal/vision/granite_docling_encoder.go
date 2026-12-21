package vision

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/safetensors"
)

// GraniteDoclingVisionConfig mirrors HF GraniteDoclingVisionConfig + top-level density router fields.
type GraniteDoclingVisionConfig struct {
	HiddenSize             int     `json:"hidden_size"`
	IntermediateSize       int     `json:"intermediate_size"`
	NumHiddenLayers        int     `json:"num_hidden_layers"`
	NumAttentionHeads      int     `json:"num_attention_heads"`
	NumChannels            int     `json:"num_channels"`
	ImageSize              int     `json:"image_size"`
	PatchSize              int     `json:"patch_size"`
	LayerNormEps           float64 `json:"layer_norm_eps"`
	HiddenAct              string  `json:"hidden_act"`
	OutHiddenSize          int     `json:"out_hidden_size"`
	ScaleFactor            int     `json:"scale_factor"`
	UseFineRoute           bool    `json:"use_fine_route"`
	DeepstackVisualIndexes []int   `json:"deepstack_visual_indexes"`

	// Density router parameters (from top-level config.json).
	DensityRouterHiddenSize int     `json:"-"`
	DensityRouterThreshold  float64 `json:"-"`
}

const graniteDoclingConnectorLNEps = 1e-5 // PyTorch nn.LayerNorm default eps

func (c GraniteDoclingVisionConfig) validate() error {
	switch {
	case c.HiddenSize <= 0 || c.IntermediateSize <= 0 || c.NumHiddenLayers <= 0 || c.NumAttentionHeads <= 0:
		return fmt.Errorf("granite_docling_vision: invalid dims hidden=%d inter=%d layers=%d heads=%d",
			c.HiddenSize, c.IntermediateSize, c.NumHiddenLayers, c.NumAttentionHeads)
	case c.HiddenSize%c.NumAttentionHeads != 0:
		return fmt.Errorf("granite_docling_vision: hidden_size %d not divisible by num_attention_heads %d",
			c.HiddenSize, c.NumAttentionHeads)
	case c.ImageSize <= 0 || c.PatchSize <= 0 || c.ImageSize%c.PatchSize != 0:
		return fmt.Errorf("granite_docling_vision: image_size=%d must be divisible by patch_size=%d",
			c.ImageSize, c.PatchSize)
	case c.OutHiddenSize <= 0 || c.OutHiddenSize%4 != 0:
		return fmt.Errorf("granite_docling_vision: out_hidden_size=%d must be positive and divisible by 4", c.OutHiddenSize)
	case c.ScaleFactor <= 0 || (c.ImageSize/c.PatchSize)%c.ScaleFactor != 0:
		return fmt.Errorf("granite_docling_vision: grid side %d not divisible by scale_factor %d",
			c.ImageSize/c.PatchSize, c.ScaleFactor)
	case c.UseFineRoute && (c.ScaleFactor%2 != 0 || c.ScaleFactor < 2):
		return fmt.Errorf("granite_docling_vision: use_fine_route requires even scale_factor >= 2, got %d", c.ScaleFactor)
	case !deepstackIndexesOK(c.DeepstackVisualIndexes, c.NumHiddenLayers):
		return fmt.Errorf("granite_docling_vision: invalid deepstack_visual_indexes %v for %d layers",
			c.DeepstackVisualIndexes, c.NumHiddenLayers)
	}
	return nil
}

func (c GraniteDoclingVisionConfig) gridSide() int { return c.ImageSize / c.PatchSize }
func (c GraniteDoclingVisionConfig) numPatches() int {
	g := c.gridSide()
	return g * g
}
func (c GraniteDoclingVisionConfig) patchDim() int {
	ch := c.NumChannels
	if ch <= 0 {
		ch = 3
	}
	return ch * c.PatchSize * c.PatchSize
}

type graniteDoclingBlock struct {
	ln1W, ln1B       []float32
	qW, kW, vW, outW linalg.WeightMat
	qB, kB, vB, outB []float32
	ln2W, ln2B       []float32
	fc1W, fc2W       linalg.WeightMat
	fc1B, fc2B       []float32
}

type graniteDoclingDeepstackMerger struct {
	lnW, lnB  []float32
	lin1W     linalg.WeightMat
	lin1B     []float32
	lin2W     linalg.WeightMat
	lin2B     []float32
	mergedDim int
	outDim    int
}

type graniteDoclingConnectorPath struct {
	scaleFactor int
	mergedDim   int
	tokensSide  int
	projW       linalg.WeightMat // [outDim, mergedDim], no bias
	posEmbed    []float32        // [tokensSide*tokensSide, outDim]
	deepstack   []graniteDoclingDeepstackMerger
}

type graniteDoclingDensityRouter struct {
	attW, attB   []float32 // [1, hidden], [1]
	normW, normB []float32 // [hidden]
	fc1W         linalg.WeightMat
	fc1B         []float32 // [routerHidden]
	fc2W, fc2B   []float32 // [1, routerHidden], [1]
	routerHidden int
	threshold    float64
}

// GraniteDoclingVisionEncoder implements GraniteDoclingVisionModel + GraniteDoclingConnector
// + optional GraniteDoclingDensityRouter (IBM Granite Docling v2 500M / 2B).
type GraniteDoclingVisionEncoder struct {
	Cfg      GraniteDoclingVisionConfig
	patchW   linalg.WeightMat // [hidden, patchDim]
	patchB   []float32        // [hidden]
	posEmbed []float32        // [numPatches, hidden]
	blocks   []graniteDoclingBlock
	postLNW  []float32
	postLNB  []float32

	// Connector shared norms and output projection.
	lnInW, lnInB   []float32
	lnMidW, lnMidB []float32
	mlpFC2W        linalg.WeightMat // [outDim, outDim], no bias
	lnOutW, lnOutB []float32

	coarse graniteDoclingConnectorPath
	fine   *graniteDoclingConnectorPath
	router *graniteDoclingDensityRouter
}

// GraniteDoclingVisionOutput holds the projected image tokens and per-layer DeepStack features.
type GraniteDoclingVisionOutput struct {
	ImageFeatures []float32   // [numTiles * tokensPerTile, outHiddenSize]
	DeepStack     [][]float32 // len(DeepstackVisualIndexes), each [numTiles * tokensPerTile, outHiddenSize]
	TokensPerTile int
	UsedFine      bool
	RouterProb    float32
}

// LoadGraniteDoclingVisionEncoder loads the vision tower, connector, and density router from a
// HuggingFace checkpoint directory containing config.json and model.safetensors (or sharded index).
func LoadGraniteDoclingVisionEncoder(dir string, quant bool) (*GraniteDoclingVisionEncoder, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("granite_docling_vision: read config.json: %w", err)
	}
	var top struct {
		VisionConfig            GraniteDoclingVisionConfig `json:"vision_config"`
		DensityRouterHiddenSize int                        `json:"density_router_hidden_size"`
		DensityRouterThreshold  float64                    `json:"density_router_threshold"`
	}
	if err := json.Unmarshal(raw, &top); err != nil {
		return nil, fmt.Errorf("granite_docling_vision: parse config.json: %w", err)
	}
	cfg := top.VisionConfig
	if cfg.NumChannels == 0 {
		cfg.NumChannels = 3
	}
	if cfg.LayerNormEps == 0 {
		cfg.LayerNormEps = 1e-6
	}
	cfg.DensityRouterHiddenSize = top.DensityRouterHiddenSize
	cfg.DensityRouterThreshold = top.DensityRouterThreshold
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	st, err := openWeights(dir)
	if err != nil {
		return nil, fmt.Errorf("granite_docling_vision: open weights: %w", err)
	}
	defer st.Close()
	return loadGraniteDoclingVisionFrom(cfg, st, quant)
}

func loadGraniteDoclingVisionFrom(cfg GraniteDoclingVisionConfig, st *safetensors.SafetensorsFile, quant bool) (*GraniteDoclingVisionEncoder, error) {
	pfx := tensorPrefix(st, "embeddings.patch_embedding.weight", "model.vision_model.")
	h, inter, outD := cfg.HiddenSize, cfg.IntermediateSize, cfg.OutHiddenSize
	pDim, nP := cfg.patchDim(), cfg.numPatches()

	enc := &GraniteDoclingVisionEncoder{Cfg: cfg}
	pw, err := st.TensorF32(pfx+"embeddings.patch_embedding.weight", h, cfg.NumChannels, cfg.PatchSize, cfg.PatchSize)
	if err != nil {
		return nil, err
	}
	enc.patchW = newQMat(pw, h, pDim, false) // never quantize patch embed
	if enc.patchB, err = st.TensorF32(pfx+"embeddings.patch_embedding.bias", h); err != nil {
		return nil, err
	}
	if enc.posEmbed, err = st.TensorF32(pfx+"embeddings.position_embedding.weight", nP, h); err != nil {
		return nil, err
	}
	enc.blocks = make([]graniteDoclingBlock, cfg.NumHiddenLayers)
	for i := range cfg.NumHiddenLayers {
		lp := fmt.Sprintf("%sencoder.layers.%d.", pfx, i)
		b, err := loadGraniteDoclingBlock(st, lp, h, inter, quant)
		if err != nil {
			return nil, err
		}
		enc.blocks[i] = b
	}
	if enc.postLNW, err = st.TensorF32(pfx+"post_layernorm.weight", h); err != nil {
		return nil, err
	}
	if enc.postLNB, err = st.TensorF32(pfx+"post_layernorm.bias", h); err != nil {
		return nil, err
	}

	cp := pfx + "connector."
	if enc.lnInW, err = st.TensorF32(cp+"ln_in.weight", h); err != nil {
		return nil, err
	}
	if enc.lnInB, err = st.TensorF32(cp+"ln_in.bias", h); err != nil {
		return nil, err
	}
	if enc.lnMidW, err = st.TensorF32(cp+"ln_mid.weight", outD); err != nil {
		return nil, err
	}
	if enc.lnMidB, err = st.TensorF32(cp+"ln_mid.bias", outD); err != nil {
		return nil, err
	}
	fc2w, err := st.TensorF32(cp+"mlp_fc2.weight", outD, outD)
	if err != nil {
		return nil, err
	}
	enc.mlpFC2W = newQMat(fc2w, outD, outD, quant)
	if enc.lnOutW, err = st.TensorF32(cp+"ln_out.weight", outD); err != nil {
		return nil, err
	}
	if enc.lnOutB, err = st.TensorF32(cp+"ln_out.bias", outD); err != nil {
		return nil, err
	}

	if enc.coarse, err = loadGraniteDoclingConnectorPath(st, cp+"coarse.", cfg, cfg.ScaleFactor, quant); err != nil {
		return nil, err
	}
	if cfg.UseFineRoute {
		fp, err := loadGraniteDoclingConnectorPath(st, cp+"fine.", cfg, cfg.ScaleFactor/2, quant)
		if err != nil {
			return nil, err
		}
		enc.fine = &fp
	}

	if cfg.DensityRouterHiddenSize > 0 {
		rp := tensorPrefix(st, "density_router.att.weight", "model.density_router.")
		if _, err := st.Tensor(rp + "att.weight"); err == nil {
			r, err := loadGraniteDoclingDensityRouter(st, rp, h, cfg.DensityRouterHiddenSize, cfg.DensityRouterThreshold)
			if err != nil {
				return nil, err
			}
			enc.router = r
		}
	}
	return enc, nil
}

func loadGraniteDoclingBlock(st *safetensors.SafetensorsFile, lp string, h, inter int, quant bool) (graniteDoclingBlock, error) {
	var b graniteDoclingBlock
	var err error
	if b.ln1W, err = st.TensorF32(lp+"layer_norm1.weight", h); err != nil {
		return b, err
	}
	if b.ln1B, err = st.TensorF32(lp+"layer_norm1.bias", h); err != nil {
		return b, err
	}
	loadProj := func(name string, rows, cols int) (linalg.WeightMat, []float32, error) {
		w, err := st.TensorF32(lp+name+".weight", rows, cols)
		if err != nil {
			return linalg.WeightMat{}, nil, err
		}
		bias, err := st.TensorF32(lp+name+".bias", rows)
		if err != nil {
			return linalg.WeightMat{}, nil, err
		}
		return newQMat(w, rows, cols, quant), bias, nil
	}
	if b.qW, b.qB, err = loadProj("self_attn.q_proj", h, h); err != nil {
		return b, err
	}
	if b.kW, b.kB, err = loadProj("self_attn.k_proj", h, h); err != nil {
		return b, err
	}
	if b.vW, b.vB, err = loadProj("self_attn.v_proj", h, h); err != nil {
		return b, err
	}
	if b.outW, b.outB, err = loadProj("self_attn.out_proj", h, h); err != nil {
		return b, err
	}
	if b.ln2W, err = st.TensorF32(lp+"layer_norm2.weight", h); err != nil {
		return b, err
	}
	if b.ln2B, err = st.TensorF32(lp+"layer_norm2.bias", h); err != nil {
		return b, err
	}
	if b.fc1W, b.fc1B, err = loadProj("mlp.fc1", inter, h); err != nil {
		return b, err
	}
	if b.fc2W, b.fc2B, err = loadProj("mlp.fc2", h, inter); err != nil {
		return b, err
	}
	return b, nil
}

func loadGraniteDoclingConnectorPath(st *safetensors.SafetensorsFile, pfx string, cfg GraniteDoclingVisionConfig, sf int, quant bool) (graniteDoclingConnectorPath, error) {
	mergedDim := cfg.HiddenSize * sf * sf
	outD := cfg.OutHiddenSize
	tokensSide := cfg.gridSide() / sf
	pw, err := st.TensorF32(pfx+"projection.weight", outD, mergedDim)
	if err != nil {
		return graniteDoclingConnectorPath{}, err
	}
	p := graniteDoclingConnectorPath{
		scaleFactor: sf,
		mergedDim:   mergedDim,
		tokensSide:  tokensSide,
		projW:       newQMat(pw, outD, mergedDim, quant),
		posEmbed:    buildGraniteDoclingPosEmbed(outD, tokensSide),
		deepstack:   make([]graniteDoclingDeepstackMerger, len(cfg.DeepstackVisualIndexes)),
	}
	for k := range cfg.DeepstackVisualIndexes {
		mp := fmt.Sprintf("%sdeepstack_mergers.%d.", pfx, k)
		var m graniteDoclingDeepstackMerger
		m.mergedDim, m.outDim = mergedDim, outD
		if m.lnW, err = st.TensorF32(mp+"layer_norm.weight", mergedDim); err != nil {
			return graniteDoclingConnectorPath{}, err
		}
		if m.lnB, err = st.TensorF32(mp+"layer_norm.bias", mergedDim); err != nil {
			return graniteDoclingConnectorPath{}, err
		}
		w1, err := st.TensorF32(mp+"linear_1.weight", outD, mergedDim)
		if err != nil {
			return graniteDoclingConnectorPath{}, err
		}
		m.lin1W = newQMat(w1, outD, mergedDim, quant)
		if m.lin1B, err = st.TensorF32(mp+"linear_1.bias", outD); err != nil {
			return graniteDoclingConnectorPath{}, err
		}
		w2, err := st.TensorF32(mp+"linear_2.weight", outD, outD)
		if err != nil {
			return graniteDoclingConnectorPath{}, err
		}
		m.lin2W = newQMat(w2, outD, outD, quant)
		if m.lin2B, err = st.TensorF32(mp+"linear_2.bias", outD); err != nil {
			return graniteDoclingConnectorPath{}, err
		}
		p.deepstack[k] = m
	}
	return p, nil
}

func loadGraniteDoclingDensityRouter(st *safetensors.SafetensorsFile, pfx string, h, rh int, thresh float64) (*graniteDoclingDensityRouter, error) {
	r := &graniteDoclingDensityRouter{routerHidden: rh, threshold: thresh}
	var err error
	if r.attW, err = st.TensorF32(pfx+"att.weight", 1, h); err != nil {
		return nil, err
	}
	if r.attB, err = st.TensorF32(pfx+"att.bias", 1); err != nil {
		return nil, err
	}
	if r.normW, err = st.TensorF32(pfx+"norm.weight", h); err != nil {
		return nil, err
	}
	if r.normB, err = st.TensorF32(pfx+"norm.bias", h); err != nil {
		return nil, err
	}
	fc1w, err := st.TensorF32(pfx+"fc1.weight", rh, h)
	if err != nil {
		return nil, err
	}
	r.fc1W = newQMat(fc1w, rh, h, false)
	if r.fc1B, err = st.TensorF32(pfx+"fc1.bias", rh); err != nil {
		return nil, err
	}
	if r.fc2W, err = st.TensorF32(pfx+"fc2.weight", 1, rh); err != nil {
		return nil, err
	}
	if r.fc2B, err = st.TensorF32(pfx+"fc2.bias", 1); err != nil {
		return nil, err
	}
	return r, nil
}

// buildGraniteDoclingPosEmbed matches GraniteDoclingPositionEmbedding.build:
// 2D sinusoidal position embedding of gridSize x gridSize tokens rolled by embedDim/2
// so the layout is [emb_w.sin, emb_w.cos, emb_h.sin, emb_h.cos] in row-major order.
func buildGraniteDoclingPosEmbed(embedDim, gridSize int) []float32 {
	posDim := embedDim / 4
	omega := make([]float64, posDim)
	for i := range posDim {
		omega[i] = 1.0 / math.Pow(10000.0, float64(i)/float64(posDim))
	}
	out := make([]float32, gridSize*gridSize*embedDim)
	for gh := range gridSize {
		for gw := range gridSize {
			row := out[(gh*gridSize+gw)*embedDim:]
			for i := range posDim {
				ew := float64(gw) * omega[i]
				eh := float64(gh) * omega[i]
				row[i] = float32(math.Sin(ew))
				row[posDim+i] = float32(math.Cos(ew))
				row[2*posDim+i] = float32(math.Sin(eh))
				row[3*posDim+i] = float32(math.Cos(eh))
			}
		}
	}
	return out
}

// graniteDoclingPixelShuffle matches GraniteDoclingConnectorPath.pixel_shuffle:
// input [gridSide*gridSide, dim] -> output [(gridSide/sf)^2, dim*sf*sf].
func graniteDoclingPixelShuffle(x []float32, gridSide, dim, sf int) []float32 {
	outH := gridSide / sf
	outW := gridSide / sf
	outDim := dim * sf * sf
	out := make([]float32, outH*outW*outDim)
	for oh := range outH {
		for ow := range outW {
			dst := out[(oh*outW+ow)*outDim:]
			for sh := range sf {
				h := oh*sf + sh
				for sw := range sf {
					w := ow*sf + sw
					src := x[(h*gridSide+w)*dim : (h*gridSide+w+1)*dim]
					// HF: view(H, W/sf, D*sf) -> permute(W/sf, H, D*sf) -> reshape(W/sf, H/sf, D*sf*sf) -> permute(H/sf, W/sf, D*sf*sf)
					// Inside each (oh, ow) block, sh is the outer index and sw is the inner index!
					off := (sh*sf + sw) * dim
					copy(dst[off:off+dim], src)
				}
			}
		}
	}
	return out
}

// Forward runs the vision encoder, optional density router, connector, and DeepStack mergers on
// numTiles NCHW tiles of shape [numTiles, C, ImageSize, ImageSize].
// fineRoute must be "coarse", "fine", or "auto".
func (e *GraniteDoclingVisionEncoder) Forward(tilesNCHW []float32, numTiles int, fineRoute string) (*GraniteDoclingVisionOutput, error) {
	if numTiles <= 0 {
		return nil, fmt.Errorf("granite_docling_vision: numTiles must be > 0, got %d", numTiles)
	}
	tileElems := e.Cfg.NumChannels * e.Cfg.ImageSize * e.Cfg.ImageSize
	if len(tilesNCHW) != numTiles*tileElems {
		return nil, fmt.Errorf("granite_docling_vision: tiles length %d != %d*%d", len(tilesNCHW), numTiles, tileElems)
	}
	h, nP, gSide := e.Cfg.HiddenSize, e.Cfg.numPatches(), e.Cfg.gridSide()
	nDS := len(e.Cfg.DeepstackVisualIndexes)
	encoded := make([]float32, numTiles*nP*h)
	dsTaps := make([][]float32, nDS)
	for k := range nDS {
		dsTaps[k] = make([]float32, numTiles*nP*h)
	}
	var ws linalg.Workspace
	for t := range numTiles {
		tileH, tileDS := e.encodeTile(tilesNCHW[t*tileElems:(t+1)*tileElems], &ws)
		copy(encoded[t*nP*h:(t+1)*nP*h], tileH)
		for k := range nDS {
			copy(dsTaps[k][t*nP*h:(t+1)*nP*h], tileDS[k])
		}
	}

	var usedFine bool
	var routerProb float32
	switch fineRoute {
	case "", "coarse":
		usedFine = false
	case "fine":
		if e.fine == nil {
			return nil, fmt.Errorf("granite_docling_vision: fine route requested but use_fine_route=false")
		}
		usedFine = true
	case "auto":
		if e.router != nil && e.fine != nil {
			logit := e.router.score(encoded, numTiles, nP, h, &ws)
			routerProb = float32(1.0 / (1.0 + math.Exp(-float64(logit))))
			usedFine = float64(routerProb) >= e.router.threshold
		}
	default:
		return nil, fmt.Errorf("granite_docling_vision: invalid fineRoute %q (want coarse, fine, or auto)", fineRoute)
	}

	path := &e.coarse
	if usedFine {
		path = e.fine
	}
	tokPerTile := path.tokensSide * path.tokensSide
	outD := e.Cfg.OutHiddenSize
	imgOut := make([]float32, numTiles*tokPerTile*outD)
	dsOut := make([][]float32, nDS)
	for k := range nDS {
		dsOut[k] = make([]float32, numTiles*tokPerTile*outD)
	}
	lnInOut := make([]float32, nP*h)
	projBuf := make([]float32, tokPerTile*outD)
	midBuf := make([]float32, tokPerTile*outD)
	fc2Buf := make([]float32, tokPerTile*outD)
	for t := range numTiles {
		layerNormInto(lnInOut, encoded[t*nP*h:(t+1)*nP*h], e.lnInW, e.lnInB, nP, h, graniteDoclingConnectorLNEps)
		shuf := graniteDoclingPixelShuffle(lnInOut, gSide, h, path.scaleFactor)
		path.projW.MatmulBTInto(&ws, shuf, projBuf, tokPerTile)
		for i := range projBuf {
			projBuf[i] += path.posEmbed[i]
		}
		layerNormInto(midBuf, projBuf, e.lnMidW, e.lnMidB, tokPerTile, outD, graniteDoclingConnectorLNEps)
		geluErf(midBuf)
		e.mlpFC2W.MatmulBTInto(&ws, midBuf, fc2Buf, tokPerTile)
		layerNormInto(imgOut[t*tokPerTile*outD:(t+1)*tokPerTile*outD], fc2Buf, e.lnOutW, e.lnOutB, tokPerTile, outD, graniteDoclingConnectorLNEps)

		for k, m := range path.deepstack {
			dsShuf := graniteDoclingPixelShuffle(dsTaps[k][t*nP*h:(t+1)*nP*h], gSide, h, path.scaleFactor)
			dsLN := layerNorm(dsShuf, m.lnW, m.lnB, tokPerTile, m.mergedDim, graniteDoclingConnectorLNEps)
			m.lin1W.MatmulBTInto(&ws, dsLN, midBuf, tokPerTile)
			addBias(midBuf, m.lin1B, tokPerTile, outD)
			geluErf(midBuf)
			dst := dsOut[k][t*tokPerTile*outD : (t+1)*tokPerTile*outD]
			m.lin2W.MatmulBTInto(&ws, midBuf, dst, tokPerTile)
			addBias(dst, m.lin2B, tokPerTile, outD)
		}
	}
	return &GraniteDoclingVisionOutput{
		ImageFeatures: imgOut,
		DeepStack:     dsOut,
		TokensPerTile: tokPerTile,
		UsedFine:      usedFine,
		RouterProb:    routerProb,
	}, nil
}

func (e *GraniteDoclingVisionEncoder) encodeTile(tileNCHW []float32, ws *linalg.Workspace) ([]float32, [][]float32) {
	h, inter, nH := e.Cfg.HiddenSize, e.Cfg.IntermediateSize, e.Cfg.NumAttentionHeads
	hd := h / nH
	gSide, ps, ch, nP := e.Cfg.gridSide(), e.Cfg.PatchSize, e.Cfg.NumChannels, e.Cfg.numPatches()
	pDim := e.Cfg.patchDim()

	// Patchify NCHW [C, H, W] -> [nP, C*ps*ps] in row-major patch order.
	patches := make([]float32, nP*pDim)
	plane := e.Cfg.ImageSize * e.Cfg.ImageSize
	for py := range gSide {
		for px := range gSide {
			dst := patches[(py*gSide+px)*pDim:]
			off := 0
			for c := range ch {
				cBase := c * plane
				for dy := range ps {
					rowBase := cBase + (py*ps+dy)*e.Cfg.ImageSize + px*ps
					copy(dst[off:off+ps], tileNCHW[rowBase:rowBase+ps])
					off += ps
				}
			}
		}
	}

	x := make([]float32, nP*h)
	e.patchW.MatmulBTInto(ws, patches, x, nP)
	addBias(x, e.patchB, nP, h)
	for i := range x {
		x[i] += e.posEmbed[i]
	}

	normed := make([]float32, nP*h)
	qBuf := make([]float32, nP*h)
	kBuf := make([]float32, nP*h)
	vBuf := make([]float32, nP*h)
	attnOut := make([]float32, nP*h)
	projOut := make([]float32, nP*h)
	mlpMid := make([]float32, nP*inter)
	scores := make([]float32, nP)
	scale := float32(1.0 / math.Sqrt(float64(hd)))

	var taps [][]float32
	for li := range e.blocks {
		b := &e.blocks[li]
		layerNormInto(normed, x, b.ln1W, b.ln1B, nP, h, e.Cfg.LayerNormEps)
		b.qW.MatmulBTInto(ws, normed, qBuf, nP)
		addBias(qBuf, b.qB, nP, h)
		b.kW.MatmulBTInto(ws, normed, kBuf, nP)
		addBias(kBuf, b.kB, nP, h)
		b.vW.MatmulBTInto(ws, normed, vBuf, nP)
		addBias(vBuf, b.vB, nP, h)

		// Full unmasked multi-head self-attention.
		for head := range nH {
			hOff := head * hd
			for qi := range nP {
				qVec := qBuf[qi*h+hOff : qi*h+hOff+hd]
				maxS := float32(math.Inf(-1))
				for ki := range nP {
					kVec := kBuf[ki*h+hOff : ki*h+hOff+hd]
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
				for ki := range nP {
					w := float32(math.Exp(float64(scores[ki] - maxS)))
					scores[ki] = w
					sum += w
				}
				inv := 1.0 / sum
				dst := attnOut[qi*h+hOff : qi*h+hOff+hd]
				for d := range hd {
					dst[d] = 0
				}
				for ki := range nP {
					w := scores[ki] * inv
					vVec := vBuf[ki*h+hOff : ki*h+hOff+hd]
					for d := range hd {
						dst[d] += w * vVec[d]
					}
				}
			}
		}
		b.outW.MatmulBTInto(ws, attnOut, projOut, nP)
		addBias(projOut, b.outB, nP, h)
		for i := range x {
			x[i] += projOut[i]
		}

		layerNormInto(normed, x, b.ln2W, b.ln2B, nP, h, e.Cfg.LayerNormEps)
		b.fc1W.MatmulBTInto(ws, normed, mlpMid, nP)
		addBias(mlpMid, b.fc1B, nP, inter)
		if e.Cfg.HiddenAct == "gelu" {
			geluErf(mlpMid)
		} else {
			geluTanh(mlpMid)
		}
		b.fc2W.MatmulBTInto(ws, mlpMid, projOut, nP)
		addBias(projOut, b.fc2B, nP, h)
		for i := range x {
			x[i] += projOut[i]
		}

		if slices.Contains(e.Cfg.DeepstackVisualIndexes, li) {
			taps = append(taps, slices.Clone(x))
		}
	}
	layerNormInto(normed, x, e.postLNW, e.postLNB, nP, h, e.Cfg.LayerNormEps)
	return normed, taps
}

func (r *graniteDoclingDensityRouter) score(encoded []float32, numTiles, nP, h int, ws *linalg.Workspace) float32 {
	sampleFeat := make([]float32, h)
	logits := make([]float32, nP)
	for t := range numTiles {
		tile := encoded[t*nP*h : (t+1)*nP*h]
		maxL := float32(math.Inf(-1))
		for p := range nP {
			row := tile[p*h : (p+1)*h]
			dot := r.attB[0]
			for d := range h {
				dot += row[d] * r.attW[d]
			}
			logits[p] = dot
			if dot > maxL {
				maxL = dot
			}
		}
		var sum float32
		for p := range nP {
			w := float32(math.Exp(float64(logits[p] - maxL)))
			logits[p] = w
			sum += w
		}
		inv := 1.0 / sum
		for p := range nP {
			w := logits[p] * inv
			row := tile[p*h : (p+1)*h]
			for d := range h {
				sampleFeat[d] += w * row[d]
			}
		}
	}
	invT := float32(1.0 / float64(numTiles))
	for d := range h {
		sampleFeat[d] *= invT
	}
	normed := layerNorm(sampleFeat, r.normW, r.normB, 1, h, graniteDoclingConnectorLNEps)
	mid := make([]float32, r.routerHidden)
	r.fc1W.MatmulBTInto(ws, normed, mid, 1)
	addBias(mid, r.fc1B, 1, r.routerHidden)
	geluErf(mid)
	out := r.fc2B[0]
	for d := range r.routerHidden {
		out += mid[d] * r.fc2W[d]
	}
	return out
}
