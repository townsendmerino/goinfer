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

// MuseGlimmerVisionConfig mirrors HF MuseGlimmerVisionConfig plus the top-level
// adapter/projection fields needed to turn pixel patches into text-hidden embeddings.
type MuseGlimmerVisionConfig struct {
	PatchSize         int      `json:"patch_size"`
	PosEmbHeight      int      `json:"pos_emb_height"`
	PosEmbWidth       int      `json:"pos_emb_width"`
	NumAttentionHeads int      `json:"num_attention_heads"`
	NumHiddenLayers   int      `json:"num_hidden_layers"`
	HiddenSize        int      `json:"hidden_size"`
	IntermediateSize  int      `json:"intermediate_size"`
	HiddenAct         string   `json:"hidden_act"`
	PatchTemporal     int      `json:"patch_temporal"`
	MergeSize         int      `json:"merge_size"`
	LayerNormEps      float64  `json:"layer_norm_eps"`
	LayerTypes        []string `json:"layer_types"`
	RopeParameters    struct {
		RopeTheta float64 `json:"rope_theta"`
	} `json:"rope_parameters"`

	// Top-level MuseGlimmerConfig adapter / projection fields.
	OutHiddenSize       int     `json:"-"`
	ProjectorHiddenSize int     `json:"-"`
	ProjectorHiddenAct  string  `json:"-"`
	TextHiddenSize      int     `json:"-"`
	TextRMSNormEps      float64 `json:"-"`
}

func (c *MuseGlimmerVisionConfig) withDefaults() {
	if c.PatchSize <= 0 {
		c.PatchSize = 14
	}
	if c.PosEmbHeight <= 0 {
		c.PosEmbHeight = 32
	}
	if c.PosEmbWidth <= 0 {
		c.PosEmbWidth = c.PosEmbHeight
	}
	if c.PatchTemporal <= 0 {
		c.PatchTemporal = 2
	}
	if c.MergeSize <= 0 {
		c.MergeSize = 2
	}
	if c.LayerNormEps == 0 {
		c.LayerNormEps = 1e-5
	}
	if c.HiddenAct == "" {
		c.HiddenAct = "gelu"
	}
	if c.RopeParameters.RopeTheta == 0 {
		c.RopeParameters.RopeTheta = 10000.0
	}
	if len(c.LayerTypes) == 0 && c.NumHiddenLayers > 0 {
		c.LayerTypes = make([]string, c.NumHiddenLayers)
		for i := range c.NumHiddenLayers {
			if (i+1)%4 == 0 || i == c.NumHiddenLayers-1 {
				c.LayerTypes[i] = "full_attention"
			} else {
				c.LayerTypes[i] = "window_attention"
			}
		}
	}
	if c.OutHiddenSize <= 0 {
		c.OutHiddenSize = c.HiddenSize * c.MergeSize * c.MergeSize
	}
	if c.ProjectorHiddenAct == "" {
		c.ProjectorHiddenAct = "gelu"
	}
	if c.TextRMSNormEps == 0 {
		c.TextRMSNormEps = 1e-6
	}
}

func (c MuseGlimmerVisionConfig) validate() error {
	if c.HiddenSize <= 0 || c.NumAttentionHeads <= 0 || c.HiddenSize%c.NumAttentionHeads != 0 {
		return fmt.Errorf("muse_glimmer_vision: invalid hidden=%d heads=%d", c.HiddenSize, c.NumAttentionHeads)
	}
	if c.NumHiddenLayers <= 0 || len(c.LayerTypes) != c.NumHiddenLayers {
		return fmt.Errorf("muse_glimmer_vision: invalid layers=%d layer_types=%d", c.NumHiddenLayers, len(c.LayerTypes))
	}
	if c.PosEmbHeight != c.PosEmbWidth {
		return fmt.Errorf("muse_glimmer_vision: non-square pos_emb %dx%d not supported", c.PosEmbHeight, c.PosEmbWidth)
	}
	return nil
}

type museGlimmerLayer struct {
	norm1W, norm1B []float32
	norm2W, norm2B []float32
	qW, kW, vW, oW linalg.WeightMat
	qB, kB, vB, oB []float32
	fc1W, fc2W     linalg.WeightMat
	fc1B, fc2B     []float32
}

// MuseGlimmerVisionEncoder runs Muse Glimmer 1.5's vision tower (windowed/full 2D-RoPE ViT +
// pixel shuffle) plus its vision adapter, linear projection, and parameterless perception_emb_norm.
type MuseGlimmerVisionEncoder struct {
	Cfg MuseGlimmerVisionConfig
	st  *safetensors.SafetensorsFile

	patchEmbed linalg.WeightMat // [H, patch_temporal*3*patch_size^2]
	posTable   []float32        // [pos_h*pos_w, H]
	lnPreW     []float32
	lnPreB     []float32
	layers     []museGlimmerLayer
	lnPostW    []float32
	lnPostB    []float32

	hasAdapter bool
	adapterFC1 linalg.WeightMat // [projH, outH]
	adapterFC2 linalg.WeightMat // [projH, projH]
	visionProj linalg.WeightMat // [textH, projH]
}

// Close releases the underlying mmap'd safetensors file(s).
func (e *MuseGlimmerVisionEncoder) Close() error {
	if e == nil || e.st == nil {
		return nil
	}
	err := e.st.Close()
	e.st = nil
	return err
}

// LoadMuseGlimmerVisionEncoder loads Muse Glimmer's vision tower (and optional adapter/projection)
// from a checkpoint directory.
func LoadMuseGlimmerVisionEncoder(dir string) (*MuseGlimmerVisionEncoder, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("muse_glimmer_vision: read config.json: %w", err)
	}
	var top struct {
		VisionConfig        *MuseGlimmerVisionConfig `json:"vision_config"`
		OutHiddenSize       int                      `json:"out_hidden_size"`
		ProjectorHiddenSize int                      `json:"projector_hidden_size"`
		ProjectorHiddenAct  string                   `json:"projector_hidden_act"`
		TextConfig          struct {
			HiddenSize int     `json:"hidden_size"`
			RMSNormEps float64 `json:"rms_norm_eps"`
		} `json:"text_config"`
	}
	if err := json.Unmarshal(raw, &top); err != nil {
		return nil, fmt.Errorf("muse_glimmer_vision: parse config.json: %w", err)
	}
	if top.VisionConfig == nil {
		return nil, fmt.Errorf("muse_glimmer_vision: config.json has no vision_config")
	}
	cfg := *top.VisionConfig
	cfg.OutHiddenSize = top.OutHiddenSize
	cfg.ProjectorHiddenSize = top.ProjectorHiddenSize
	cfg.ProjectorHiddenAct = top.ProjectorHiddenAct
	cfg.TextHiddenSize = top.TextConfig.HiddenSize
	cfg.TextRMSNormEps = top.TextConfig.RMSNormEps
	cfg.withDefaults()
	if err := cfg.validate(); err != nil {
		return nil, err
	}

	var st *safetensors.SafetensorsFile
	idx := filepath.Join(dir, "model.safetensors.index.json")
	if _, statErr := os.Stat(idx); statErr == nil {
		st, err = safetensors.OpenSafetensorsShardedMmap(idx)
	} else {
		st, err = safetensors.OpenSafetensorsMmap(filepath.Join(dir, "model.safetensors"))
	}
	if err != nil {
		return nil, fmt.Errorf("muse_glimmer_vision: open safetensors: %w", err)
	}
	return loadMuseGlimmerVisionFrom(cfg, st)
}

func loadMuseGlimmerVisionFrom(cfg MuseGlimmerVisionConfig, st *safetensors.SafetensorsFile) (*MuseGlimmerVisionEncoder, error) {
	fail := func(err error) (*MuseGlimmerVisionEncoder, error) {
		_ = st.Close()
		return nil, err
	}
	pfx := ""
	if _, err := st.Tensor("model.vision_tower.patch_embedder.patch_embedding.weight"); err == nil {
		pfx = "model."
	} else if _, err := st.Tensor("vision_tower.patch_embedder.patch_embedding.weight"); err != nil {
		return fail(fmt.Errorf("muse_glimmer_vision: missing vision_tower.patch_embedder.patch_embedding.weight"))
	}

	loadVec := func(name string, n int) ([]float32, error) {
		v, err := st.TensorF32(name, n)
		if err != nil {
			return nil, fmt.Errorf("muse_glimmer_vision: %s: %w", name, err)
		}
		return v, nil
	}
	loadMat := func(name string, rows, cols int) (linalg.WeightMat, error) {
		v, err := st.TensorF32(name, rows, cols)
		if err != nil {
			return linalg.WeightMat{}, fmt.Errorf("muse_glimmer_vision: %s: %w", name, err)
		}
		return linalg.WrapF32(v, rows, cols), nil
	}

	h := cfg.HiddenSize
	inter := cfg.IntermediateSize
	patchDim := cfg.PatchTemporal * 3 * cfg.PatchSize * cfg.PatchSize
	posN := cfg.PosEmbHeight * cfg.PosEmbWidth

	e := &MuseGlimmerVisionEncoder{
		Cfg:    cfg,
		st:     st,
		layers: make([]museGlimmerLayer, cfg.NumHiddenLayers),
	}
	var err error
	vp := pfx + "vision_tower."
	if e.patchEmbed, err = loadMat(vp+"patch_embedder.patch_embedding.weight", h, patchDim); err != nil {
		return fail(err)
	}
	if e.posTable, err = st.TensorF32(vp+"patch_embedder.position_embedding_table.weight", posN, h); err != nil {
		return fail(fmt.Errorf("muse_glimmer_vision: position_embedding_table: %w", err))
	}
	if e.lnPreW, err = loadVec(vp+"ln_pre.weight", h); err != nil {
		return fail(err)
	}
	if e.lnPreB, err = loadVec(vp+"ln_pre.bias", h); err != nil {
		return fail(err)
	}
	for i := range cfg.NumHiddenLayers {
		lp := fmt.Sprintf("%slayers.%d.", vp, i)
		L := &e.layers[i]
		if L.norm1W, err = loadVec(lp+"norm1.weight", h); err != nil {
			return fail(err)
		}
		if L.norm1B, err = loadVec(lp+"norm1.bias", h); err != nil {
			return fail(err)
		}
		if L.norm2W, err = loadVec(lp+"norm2.weight", h); err != nil {
			return fail(err)
		}
		if L.norm2B, err = loadVec(lp+"norm2.bias", h); err != nil {
			return fail(err)
		}
		if L.qW, err = loadMat(lp+"attn.q_proj.weight", h, h); err != nil {
			return fail(err)
		}
		if L.qB, err = loadVec(lp+"attn.q_proj.bias", h); err != nil {
			return fail(err)
		}
		if L.kW, err = loadMat(lp+"attn.k_proj.weight", h, h); err != nil {
			return fail(err)
		}
		if L.kB, err = loadVec(lp+"attn.k_proj.bias", h); err != nil {
			return fail(err)
		}
		if L.vW, err = loadMat(lp+"attn.v_proj.weight", h, h); err != nil {
			return fail(err)
		}
		if L.vB, err = loadVec(lp+"attn.v_proj.bias", h); err != nil {
			return fail(err)
		}
		if L.oW, err = loadMat(lp+"attn.proj.weight", h, h); err != nil {
			return fail(err)
		}
		if L.oB, err = loadVec(lp+"attn.proj.bias", h); err != nil {
			return fail(err)
		}
		if L.fc1W, err = loadMat(lp+"mlp.fc1.weight", inter, h); err != nil {
			return fail(err)
		}
		if L.fc1B, err = loadVec(lp+"mlp.fc1.bias", inter); err != nil {
			return fail(err)
		}
		if L.fc2W, err = loadMat(lp+"mlp.fc2.weight", h, inter); err != nil {
			return fail(err)
		}
		if L.fc2B, err = loadVec(lp+"mlp.fc2.bias", h); err != nil {
			return fail(err)
		}
	}
	if e.lnPostW, err = loadVec(vp+"ln_post.weight", h); err != nil {
		return fail(err)
	}
	if e.lnPostB, err = loadVec(vp+"ln_post.bias", h); err != nil {
		return fail(err)
	}

	if _, err := st.Tensor(pfx + "vision_adapter.fc1.weight"); err == nil && cfg.ProjectorHiddenSize > 0 && cfg.TextHiddenSize > 0 {
		if e.adapterFC1, err = loadMat(pfx+"vision_adapter.fc1.weight", cfg.ProjectorHiddenSize, cfg.OutHiddenSize); err != nil {
			return fail(err)
		}
		if e.adapterFC2, err = loadMat(pfx+"vision_adapter.fc2.weight", cfg.ProjectorHiddenSize, cfg.ProjectorHiddenSize); err != nil {
			return fail(err)
		}
		if e.visionProj, err = loadMat(pfx+"vision_projection.weight", cfg.TextHiddenSize, cfg.ProjectorHiddenSize); err != nil {
			return fail(err)
		}
		e.hasAdapter = true
	}
	return e, nil
}

// Forward runs the vision tower (and adapter + projection + perception_emb_norm when present)
// on packed patch vectors `patches` [totalPatches, patchDim] with per-image grids `grids` [N][3]
// (t, h, w). Returns [totalMergedTokens, outDim] where outDim is TextHiddenSize when the adapter
// is loaded, else HiddenSize*MergeSize*MergeSize.
func (e *MuseGlimmerVisionEncoder) Forward(patches []float32, grids [][3]int) ([]float32, error) {
	if len(grids) == 0 {
		return nil, fmt.Errorf("muse_glimmer_vision: empty grids")
	}
	cfg := e.Cfg
	h := cfg.HiddenSize
	patchDim := cfg.PatchTemporal * 3 * cfg.PatchSize * cfg.PatchSize
	total := 0
	for _, g := range grids {
		if g[0] <= 0 || g[1] <= 0 || g[2] <= 0 || g[1]%cfg.MergeSize != 0 || g[2]%cfg.MergeSize != 0 {
			return nil, fmt.Errorf("muse_glimmer_vision: invalid grid %v (merge=%d)", g, cfg.MergeSize)
		}
		total += g[0] * g[1] * g[2]
	}
	if len(patches) != total*patchDim {
		return nil, fmt.Errorf("muse_glimmer_vision: patches len %d != %d*%d", len(patches), total, patchDim)
	}

	var ws linalg.Workspace
	// 1. Patch embedding + bilinear(align_corners=False, padding="zeros") position embeddings.
	x := make([]float32, total*h)
	e.patchEmbed.MatmulBTInto(&ws, patches, x, total)
	e.addPosEmbeds(x, grids)

	// 2. ln_pre.
	applyLayerNormRows(x, e.lnPreW, e.lnPreB, total, h, cfg.LayerNormEps)

	// 3. Window ordering and cumulative seqlens (spatial_merge_size=1; merge is deferred to pixel_shuffle).
	cuFull := make([]int, 1, len(grids)+1)
	for _, g := range grids {
		cuFull = append(cuFull, cuFull[len(cuFull)-1]+g[0]*g[1]*g[2])
	}
	winIdx, cuWin := museGlimmerWindowIndex(grids, cfg.PosEmbHeight)
	posW, posH := museGlimmerPosIDs(grids, winIdx)

	// Permute x into window order.
	xw := make([]float32, total*h)
	for i, src := range winIdx {
		copy(xw[i*h:(i+1)*h], x[src*h:(src+1)*h])
	}
	x = xw

	// Precompute 2D RoPE cos/sin [total, headDim]: [freq_w, freq_h, freq_w, freq_h].
	nH := cfg.NumAttentionHeads
	hd := h / nH
	cos, sin := museGlimmerRoPE(posW, posH, hd, cfg.RopeParameters.RopeTheta)

	// 4. Transformer layers.
	normBuf := make([]float32, total*h)
	q := make([]float32, total*h)
	k := make([]float32, total*h)
	v := make([]float32, total*h)
	attnOut := make([]float32, total*h)
	projOut := make([]float32, total*h)
	mlpMid := make([]float32, total*cfg.IntermediateSize)
	scale := float32(1.0 / math.Sqrt(float64(hd)))

	for li := range cfg.NumHiddenLayers {
		L := &e.layers[li]
		copy(normBuf, x)
		applyLayerNormRows(normBuf, L.norm1W, L.norm1B, total, h, 1e-5)

		L.qW.MatmulBTInto(&ws, normBuf, q, total)
		L.kW.MatmulBTInto(&ws, normBuf, k, total)
		L.vW.MatmulBTInto(&ws, normBuf, v, total)
		addBiasRows(q, L.qB, total, h)
		addBiasRows(k, L.kB, total, h)
		addBiasRows(v, L.vB, total, h)

		applyVisionRoPE2D(q, cos, sin, total, nH, hd)
		applyVisionRoPE2D(k, cos, sin, total, nH, hd)

		cu := cuWin
		if cfg.LayerTypes[li] == "full_attention" {
			cu = cuFull
		}
		bidirectionalChunkAttn(q, k, v, attnOut, cu, nH, hd, scale)

		L.oW.MatmulBTInto(&ws, attnOut, projOut, total)
		addBiasRows(projOut, L.oB, total, h)
		for i := range x {
			x[i] += projOut[i]
		}

		copy(normBuf, x)
		applyLayerNormRows(normBuf, L.norm2W, L.norm2B, total, h, 1e-5)
		L.fc1W.MatmulBTInto(&ws, normBuf, mlpMid, total)
		addBiasRows(mlpMid, L.fc1B, total, cfg.IntermediateSize)
		applyVisionAct(mlpMid, cfg.HiddenAct)
		L.fc2W.MatmulBTInto(&ws, mlpMid, projOut, total)
		addBiasRows(projOut, L.fc2B, total, h)
		for i := range x {
			x[i] += projOut[i]
		}
	}

	// 5. Reverse window permutation -> ln_post -> pixel_shuffle.
	unperm := make([]float32, total*h)
	for i, dst := range winIdx {
		copy(unperm[dst*h:(dst+1)*h], x[i*h:(i+1)*h])
	}
	applyLayerNormRows(unperm, e.lnPostW, e.lnPostB, total, h, cfg.LayerNormEps)

	shufIdx := museGlimmerPixelShuffleIndex(grids, cfg.MergeSize)
	m2 := cfg.MergeSize * cfg.MergeSize
	nOut := total / m2
	outH := h * m2
	shuffled := make([]float32, nOut*outH)
	// hidden_states[shufIdx].view(-1, m2, h).permute(0, 2, 1).reshape(-1, h*m2)
	for b := range nOut {
		for m := range m2 {
			src := unperm[shufIdx[b*m2+m]*h : (shufIdx[b*m2+m]+1)*h]
			for c := range h {
				shuffled[b*outH+c*m2+m] = src[c]
			}
		}
	}

	if !e.hasAdapter {
		return shuffled, nil
	}
	// 6. vision_adapter: act(fc2(act(fc1(x)))) -> vision_projection -> perception_emb_norm.
	pH := cfg.ProjectorHiddenSize
	a1 := make([]float32, nOut*pH)
	a2 := make([]float32, nOut*pH)
	e.adapterFC1.MatmulBTInto(&ws, shuffled, a1, nOut)
	applyVisionAct(a1, cfg.ProjectorHiddenAct)
	e.adapterFC2.MatmulBTInto(&ws, a1, a2, nOut)
	applyVisionAct(a2, cfg.ProjectorHiddenAct)

	out := make([]float32, nOut*cfg.TextHiddenSize)
	e.visionProj.MatmulBTInto(&ws, a2, out, nOut)
	applyUnitRMSNormRows(out, nOut, cfg.TextHiddenSize, cfg.TextRMSNormEps)
	return out, nil
}

func (e *MuseGlimmerVisionEncoder) addPosEmbeds(x []float32, grids [][3]int) {
	side := e.Cfg.PosEmbHeight
	h := e.Cfg.HiddenSize
	axisTaps := func(idx, size int) ([2]int, [2]float32) {
		src := (float64(idx)+0.5)*float64(side)/float64(size) - 0.5
		fl := int(math.Floor(src))
		var taps [2]int
		var wts [2]float32
		for k := range 2 {
			raw := fl + k
			taps[k] = min(max(raw, 0), side-1)
			d := math.Abs(src - float64(raw))
			wt := max(0.0, 1.0-d)
			if raw < 0 || raw >= side {
				wt = 0
			}
			wts[k] = float32(wt)
		}
		return taps, wts
	}
	tok := 0
	for _, g := range grids {
		gt, gh, gw := g[0], g[1], g[2]
		for range gt {
			for r := range gh {
				rt, rw := axisTaps(r, gh)
				for c := range gw {
					ct, cw := axisTaps(c, gw)
					dst := x[tok*h : (tok+1)*h]
					for kr := range 2 {
						for kc := range 2 {
							w := rw[kr] * cw[kc]
							if w == 0 {
								continue
							}
							src := e.posTable[(rt[kr]*side+ct[kc])*h:]
							for d := range h {
								dst[d] += w * src[d]
							}
						}
					}
					tok++
				}
			}
		}
	}
}

func museGlimmerWindowIndex(grids [][3]int, winSide int) (winIdx []int, cuWin []int) {
	cuWin = []int{0}
	base := 0
	for _, g := range grids {
		gt, gh, gw := g[0], g[1], g[2]
		nwh := (gh + winSide - 1) / winSide
		nww := (gw + winSide - 1) / winSide
		for f := range gt {
			fOff := base + f*gh*gw
			for wh := range nwh {
				r0 := wh * winSide
				r1 := min(r0+winSide, gh)
				for ww := range nww {
					c0 := ww * winSide
					c1 := min(c0+winSide, gw)
					cnt := 0
					for r := r0; r < r1; r++ {
						for c := c0; c < c1; c++ {
							winIdx = append(winIdx, fOff+r*gw+c)
							cnt++
						}
					}
					if cnt > 0 {
						cuWin = append(cuWin, cuWin[len(cuWin)-1]+cnt)
					}
				}
			}
		}
		base += gt * gh * gw
	}
	return winIdx, cuWin
}

func museGlimmerPosIDs(grids [][3]int, winIdx []int) (posW, posH []int) {
	total := len(winIdx)
	rawW := make([]int, 0, total)
	rawH := make([]int, 0, total)
	for _, g := range grids {
		gt, gh, gw := g[0], g[1], g[2]
		for range gt {
			for r := range gh {
				for c := range gw {
					// flip(-1) + 1: col+1 first (w_ids), row+1 second (h_ids).
					rawW = append(rawW, c+1)
					rawH = append(rawH, r+1)
				}
			}
		}
	}
	posW = make([]int, total)
	posH = make([]int, total)
	for i, src := range winIdx {
		posW[i] = rawW[src]
		posH[i] = rawH[src]
	}
	return posW, posH
}

func museGlimmerRoPE(posW, posH []int, hd int, theta float64) (cos, sin []float32) {
	spatialDim := hd / 2
	qtr := spatialDim / 2
	invFreq := make([]float64, qtr)
	for d := range qtr {
		invFreq[d] = 1.0 / math.Pow(theta, float64(2*d)/float64(spatialDim))
	}
	n := len(posW)
	cos = make([]float32, n*hd)
	sin = make([]float32, n*hd)
	for i := range n {
		w := float64(posW[i])
		h := float64(posH[i])
		base := i * hd
		for d := range qtr {
			fw := w * invFreq[d]
			fh := h * invFreq[d]
			cw, sw := float32(math.Cos(fw)), float32(math.Sin(fw))
			ch, sh := float32(math.Cos(fh)), float32(math.Sin(fh))
			// [freq_w, freq_h, freq_w, freq_h]
			cos[base+d] = cw
			sin[base+d] = sw
			cos[base+qtr+d] = ch
			sin[base+qtr+d] = sh
			cos[base+2*qtr+d] = cw
			sin[base+2*qtr+d] = sw
			cos[base+3*qtr+d] = ch
			sin[base+3*qtr+d] = sh
		}
	}
	return cos, sin
}

func applyVisionRoPE2D(x, cos, sin []float32, seq, nH, hd int) {
	half := hd / 2
	for s := range seq {
		cRow := cos[s*hd : (s+1)*hd]
		sRow := sin[s*hd : (s+1)*hd]
		for hi := range nH {
			row := x[(s*nH+hi)*hd : (s*nH+hi+1)*hd]
			for d := range half {
				x1, x2 := row[d], row[half+d]
				row[d] = x1*cRow[d] - x2*sRow[d]
				row[half+d] = x2*cRow[half+d] + x1*sRow[half+d]
			}
		}
	}
}

func bidirectionalChunkAttn(q, k, v, out []float32, cu []int, nH, hd int, scale float32) {
	dim := nH * hd
	var scores []float32
	for ci := 0; ci+1 < len(cu); ci++ {
		s0, s1 := cu[ci], cu[ci+1]
		L := s1 - s0
		if len(scores) < L {
			scores = make([]float32, L)
		}
		sc := scores[:L]
		for hi := range nH {
			for qi := range L {
				qRow := q[(s0+qi)*dim+hi*hd:]
				mx := float32(math.Inf(-1))
				for ki := range L {
					kRow := k[(s0+ki)*dim+hi*hd:]
					var dot float32
					for d := range hd {
						dot += qRow[d] * kRow[d]
					}
					s := dot * scale
					sc[ki] = s
					if s > mx {
						mx = s
					}
				}
				var sum float64
				for ki := range L {
					e := math.Exp(float64(sc[ki] - mx))
					sc[ki] = float32(e)
					sum += e
				}
				inv := float32(1.0 / sum)
				oRow := out[(s0+qi)*dim+hi*hd : (s0+qi)*dim+(hi+1)*hd]
				clear(oRow)
				for ki := range L {
					wt := sc[ki] * inv
					vRow := v[(s0+ki)*dim+hi*hd:]
					for d := range hd {
						oRow[d] += wt * vRow[d]
					}
				}
			}
		}
	}
}

func museGlimmerPixelShuffleIndex(grids [][3]int, merge int) []int {
	var out []int
	off := 0
	for _, g := range grids {
		gt, gh, gw := g[0], g[1], g[2]
		bh, bw := gh/merge, gw/merge
		for f := range gt {
			fOff := off + f*gh*gw
			for br := range bh {
				for bc := range bw {
					for mr := range merge {
						for mc := range merge {
							out = append(out, fOff+(br*merge+mr)*gw+(bc*merge+mc))
						}
					}
				}
			}
		}
		off += gt * gh * gw
	}
	return out
}

func applyLayerNormRows(x, w, b []float32, rows, dim int, eps float64) {
	for r := range rows {
		row := x[r*dim : (r+1)*dim]
		var mean float64
		for _, v := range row {
			mean += float64(v)
		}
		mean /= float64(dim)
		var vsum float64
		for _, v := range row {
			d := float64(v) - mean
			vsum += d * d
		}
		inv := 1.0 / math.Sqrt(vsum/float64(dim)+eps)
		for i, v := range row {
			row[i] = float32((float64(v)-mean)*inv)*w[i] + b[i]
		}
	}
}

func applyUnitRMSNormRows(x []float32, rows, dim int, eps float64) {
	for r := range rows {
		row := x[r*dim : (r+1)*dim]
		var ss float64
		for _, v := range row {
			ss += float64(v) * float64(v)
		}
		inv := float32(1.0 / math.Sqrt(ss/float64(dim)+eps))
		for i := range row {
			row[i] *= inv
		}
	}
}

func addBiasRows(x, b []float32, rows, dim int) {
	for r := range rows {
		row := x[r*dim : (r+1)*dim]
		for i := range dim {
			row[i] += b[i]
		}
	}
}

func applyVisionAct(x []float32, act string) {
	switch act {
	case "silu":
		for i, v := range x {
			x[i] = v / (1.0 + float32(math.Exp(float64(-v))))
		}
	case "gelu_pytorch_tanh":
		const c = 0.7978845608028654 // sqrt(2/pi)
		for i, v := range x {
			f := float64(v)
			x[i] = float32(0.5 * f * (1.0 + math.Tanh(c*(f+0.044715*f*f*f))))
		}
	default: // "gelu" (exact erf)
		const invSqrt2 = 0.7071067811865476
		for i, v := range x {
			f := float64(v)
			x[i] = float32(0.5 * f * (1.0 + math.Erf(f*invSqrt2)))
		}
	}
}
