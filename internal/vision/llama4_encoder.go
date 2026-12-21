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

// Llama4VisionConfig mirrors HF Llama4VisionConfig plus the text hidden size for
// Llama4MultiModalProjector.
type Llama4VisionConfig struct {
	ImageSize          int     `json:"image_size"`
	PatchSize          int     `json:"patch_size"`
	NumChannels        int     `json:"num_channels"`
	HiddenSize         int     `json:"hidden_size"`
	IntermediateSize   int     `json:"intermediate_size"`
	NumAttentionHeads  int     `json:"num_attention_heads"`
	NumHiddenLayers    int     `json:"num_hidden_layers"`
	PixelShuffleRatio  float64 `json:"pixel_shuffle_ratio"`
	ProjectorInputDim  int     `json:"projector_input_dim"`
	ProjectorOutputDim int     `json:"projector_output_dim"`
	VisionOutputDim    int     `json:"vision_output_dim"`
	NormEps            float64 `json:"norm_eps"`
	RopeTheta          float64 `json:"rope_theta"`
	RopeParameters     struct {
		RopeTheta float64 `json:"rope_theta"`
	} `json:"rope_parameters"`

	TextHiddenSize int `json:"-"`
}

func (c *Llama4VisionConfig) withDefaults() {
	if c.ImageSize <= 0 {
		c.ImageSize = 336
	}
	if c.PatchSize <= 0 {
		c.PatchSize = 14
	}
	if c.NumChannels <= 0 {
		c.NumChannels = 3
	}
	if c.PixelShuffleRatio <= 0 {
		c.PixelShuffleRatio = 0.5
	}
	if c.NormEps == 0 {
		c.NormEps = 1e-5
	}
	if c.RopeParameters.RopeTheta > 0 {
		c.RopeTheta = c.RopeParameters.RopeTheta
	}
	if c.RopeTheta == 0 {
		c.RopeTheta = 10000.0
	}
	if c.VisionOutputDim <= 0 {
		c.VisionOutputDim = c.ProjectorOutputDim
	}
}

func (c Llama4VisionConfig) validate() error {
	if c.HiddenSize <= 0 || c.NumAttentionHeads <= 0 || c.HiddenSize%c.NumAttentionHeads != 0 {
		return fmt.Errorf("llama4_vision: invalid hidden=%d heads=%d", c.HiddenSize, c.NumAttentionHeads)
	}
	if c.NumHiddenLayers <= 0 || c.ImageSize%c.PatchSize != 0 {
		return fmt.Errorf("llama4_vision: invalid layers=%d image=%d patch=%d", c.NumHiddenLayers, c.ImageSize, c.PatchSize)
	}
	return nil
}

type llama4VisionLayer struct {
	inNormW, inNormB     []float32
	postNormW, postNormB []float32
	qW, kW, vW, oW       linalg.WeightMat
	qB, kB, vB, oB       []float32
	fc1W, fc2W           linalg.WeightMat
	fc1B, fc2B           []float32
}

// Llama4VisionEncoder runs Llama 4's vision tower (unfold patch embed + CLS + 2D complex RoPE
// ViT + pixel shuffle + VisionMLP2 adapter) plus optional multi_modal_projector.linear_1.
type Llama4VisionEncoder struct {
	Cfg Llama4VisionConfig
	st  *safetensors.SafetensorsFile

	patchLinear linalg.WeightMat // [H, C*P*P]
	classEmbed  []float32        // [H]
	posEmbed    []float32        // [grid*grid+1, H]
	lnPreW      []float32
	lnPreB      []float32
	layers      []llama4VisionLayer
	lnPostW     []float32
	lnPostB     []float32

	adapterFC1 linalg.WeightMat // [projIn, shuffledDim]
	adapterFC2 linalg.WeightMat // [projOut, projIn]

	hasProjector bool
	mmProj       linalg.WeightMat // [textH, projOut]
}

// Close releases the underlying mmap'd safetensors file(s).
func (e *Llama4VisionEncoder) Close() error {
	if e == nil || e.st == nil {
		return nil
	}
	err := e.st.Close()
	e.st = nil
	return err
}

// LoadLlama4VisionEncoder loads Llama 4's vision tower (and optional multi_modal_projector)
// from a checkpoint directory.
func LoadLlama4VisionEncoder(dir string) (*Llama4VisionEncoder, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, fmt.Errorf("llama4_vision: read config.json: %w", err)
	}
	var top struct {
		VisionConfig *Llama4VisionConfig `json:"vision_config"`
		TextConfig   struct {
			HiddenSize int `json:"hidden_size"`
		} `json:"text_config"`
	}
	if err := json.Unmarshal(raw, &top); err != nil {
		return nil, fmt.Errorf("llama4_vision: parse config.json: %w", err)
	}
	var cfg Llama4VisionConfig
	if top.VisionConfig != nil {
		cfg = *top.VisionConfig
		cfg.TextHiddenSize = top.TextConfig.HiddenSize
	} else {
		if err := json.Unmarshal(raw, &cfg); err != nil {
			return nil, fmt.Errorf("llama4_vision: parse flat config.json: %w", err)
		}
	}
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
		return nil, fmt.Errorf("llama4_vision: open safetensors: %w", err)
	}
	return loadLlama4VisionFrom(cfg, st)
}

func loadLlama4VisionFrom(cfg Llama4VisionConfig, st *safetensors.SafetensorsFile) (*Llama4VisionEncoder, error) {
	fail := func(err error) (*Llama4VisionEncoder, error) {
		_ = st.Close()
		return nil, err
	}
	pfx := ""
	switch {
	case hasTensor(st, "vision_model.patch_embedding.linear.weight"):
		pfx = "vision_model."
	case hasTensor(st, "model.vision_model.patch_embedding.linear.weight"):
		pfx = "model.vision_model."
	case hasTensor(st, "patch_embedding.linear.weight"):
		pfx = ""
	default:
		return fail(fmt.Errorf("llama4_vision: missing patch_embedding.linear.weight"))
	}

	loadVec := func(name string, n int) ([]float32, error) {
		v, err := st.TensorF32(name, n)
		if err != nil {
			return nil, fmt.Errorf("llama4_vision: %s: %w", name, err)
		}
		return v, nil
	}
	loadMat := func(name string, rows, cols int) (linalg.WeightMat, error) {
		v, err := st.TensorF32(name, rows, cols)
		if err != nil {
			return linalg.WeightMat{}, fmt.Errorf("llama4_vision: %s: %w", name, err)
		}
		return linalg.WrapF32(v, rows, cols), nil
	}

	h := cfg.HiddenSize
	inter := cfg.IntermediateSize
	grid := cfg.ImageSize / cfg.PatchSize
	nP := grid*grid + 1
	patchDim := cfg.NumChannels * cfg.PatchSize * cfg.PatchSize

	e := &Llama4VisionEncoder{
		Cfg:    cfg,
		st:     st,
		layers: make([]llama4VisionLayer, cfg.NumHiddenLayers),
	}
	var err error
	if e.patchLinear, err = loadMat(pfx+"patch_embedding.linear.weight", h, patchDim); err != nil {
		return fail(err)
	}
	if e.classEmbed, err = loadVec(pfx+"class_embedding", h); err != nil {
		return fail(err)
	}
	if e.posEmbed, err = st.TensorF32(pfx+"positional_embedding_vlm", nP, h); err != nil {
		return fail(fmt.Errorf("llama4_vision: positional_embedding_vlm: %w", err))
	}
	if e.lnPreW, err = loadVec(pfx+"layernorm_pre.weight", h); err != nil {
		return fail(err)
	}
	if e.lnPreB, err = loadVec(pfx+"layernorm_pre.bias", h); err != nil {
		return fail(err)
	}
	for i := range cfg.NumHiddenLayers {
		lp := fmt.Sprintf("%smodel.layers.%d.", pfx, i)
		L := &e.layers[i]
		if L.inNormW, err = loadVec(lp+"input_layernorm.weight", h); err != nil {
			return fail(err)
		}
		if L.inNormB, err = loadVec(lp+"input_layernorm.bias", h); err != nil {
			return fail(err)
		}
		if L.postNormW, err = loadVec(lp+"post_attention_layernorm.weight", h); err != nil {
			return fail(err)
		}
		if L.postNormB, err = loadVec(lp+"post_attention_layernorm.bias", h); err != nil {
			return fail(err)
		}
		if L.qW, err = loadMat(lp+"self_attn.q_proj.weight", h, h); err != nil {
			return fail(err)
		}
		if L.qB, err = loadVec(lp+"self_attn.q_proj.bias", h); err != nil {
			return fail(err)
		}
		if L.kW, err = loadMat(lp+"self_attn.k_proj.weight", h, h); err != nil {
			return fail(err)
		}
		if L.kB, err = loadVec(lp+"self_attn.k_proj.bias", h); err != nil {
			return fail(err)
		}
		if L.vW, err = loadMat(lp+"self_attn.v_proj.weight", h, h); err != nil {
			return fail(err)
		}
		if L.vB, err = loadVec(lp+"self_attn.v_proj.bias", h); err != nil {
			return fail(err)
		}
		if L.oW, err = loadMat(lp+"self_attn.o_proj.weight", h, h); err != nil {
			return fail(err)
		}
		if L.oB, err = loadVec(lp+"self_attn.o_proj.bias", h); err != nil {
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
	if e.lnPostW, err = loadVec(pfx+"layernorm_post.weight", h); err != nil {
		return fail(err)
	}
	if e.lnPostB, err = loadVec(pfx+"layernorm_post.bias", h); err != nil {
		return fail(err)
	}
	fc1Info, err := st.Tensor(pfx + "vision_adapter.mlp.fc1.weight")
	if err != nil || len(fc1Info.Shape) != 2 {
		return fail(fmt.Errorf("llama4_vision: vision_adapter.mlp.fc1.weight: %w", err))
	}
	fc2Info, err := st.Tensor(pfx + "vision_adapter.mlp.fc2.weight")
	if err != nil || len(fc2Info.Shape) != 2 {
		return fail(fmt.Errorf("llama4_vision: vision_adapter.mlp.fc2.weight: %w", err))
	}
	if e.adapterFC1, err = loadMat(pfx+"vision_adapter.mlp.fc1.weight", fc1Info.Shape[0], fc1Info.Shape[1]); err != nil {
		return fail(err)
	}
	if e.adapterFC2, err = loadMat(pfx+"vision_adapter.mlp.fc2.weight", fc2Info.Shape[0], fc2Info.Shape[1]); err != nil {
		return fail(err)
	}

	for _, mp := range []string{"multi_modal_projector.linear_1.weight", "model.multi_modal_projector.linear_1.weight"} {
		if info, err := st.Tensor(mp); err == nil && len(info.Shape) == 2 {
			if e.mmProj, err = loadMat(mp, info.Shape[0], info.Shape[1]); err != nil {
				return fail(err)
			}
			e.hasProjector = true
			break
		}
	}
	return e, nil
}

func hasTensor(st *safetensors.SafetensorsFile, name string) bool {
	_, err := st.Tensor(name)
	return err == nil
}

// Forward runs Llama 4's vision tower on `numTiles` RGB tiles in NCHW layout:
// `pixels` has shape [numTiles, C, imageSize, imageSize]. Returns [numTiles * outPatchesPerTile, outDim].
func (e *Llama4VisionEncoder) Forward(pixels []float32, numTiles int) ([]float32, error) {
	if numTiles <= 0 {
		return nil, fmt.Errorf("llama4_vision: numTiles=%d <= 0", numTiles)
	}
	cfg := e.Cfg
	C, imgS, P := cfg.NumChannels, cfg.ImageSize, cfg.PatchSize
	tileElems := C * imgS * imgS
	if len(pixels) != numTiles*tileElems {
		return nil, fmt.Errorf("llama4_vision: pixels len %d != %d*%d", len(pixels), numTiles, tileElems)
	}
	h := cfg.HiddenSize
	nH := cfg.NumAttentionHeads
	hd := h / nH
	grid := imgS / P
	nPatches := grid * grid
	seq := nPatches + 1
	patchDim := C * P * P

	// Precompute 2D complex RoPE cos/sin [seq, hd/2].
	cos, sin := llama4VisionRoPE(grid, hd, cfg.RopeTheta)

	var ws linalg.Workspace
	unfolded := make([]float32, nPatches*patchDim)
	x := make([]float32, seq*h)
	normBuf := make([]float32, seq*h)
	q := make([]float32, seq*h)
	k := make([]float32, seq*h)
	v := make([]float32, seq*h)
	attnOut := make([]float32, seq*h)
	projOut := make([]float32, seq*h)
	mlpMid := make([]float32, seq*cfg.IntermediateSize)
	scale := float32(1.0 / math.Sqrt(float64(hd)))
	cu := []int{0, seq}

	outH := int(math.Round(float64(grid) * cfg.PixelShuffleRatio))
	outW := outH
	outPatches := outH * outW
	shufC := int(math.Round(float64(h) / (cfg.PixelShuffleRatio * cfg.PixelShuffleRatio)))
	a1Dim := e.adapterFC1.Rows()
	a2Dim := e.adapterFC2.Rows()
	outDim := a2Dim
	if e.hasProjector {
		outDim = e.mmProj.Rows()
	}
	allOut := make([]float32, numTiles*outPatches*outDim)
	a1 := make([]float32, outPatches*a1Dim)
	a2 := make([]float32, outPatches*a2Dim)

	for tile := range numTiles {
		// 1. Unfold [C, imgS, imgS] -> [nPatches, C*P*P] matching torch.nn.Unfold(P, stride=P).permute(0,2,1).
		tPix := pixels[tile*tileElems : (tile+1)*tileElems]
		for pr := range grid {
			for pc := range grid {
				dst := unfolded[(pr*grid+pc)*patchDim:]
				idx := 0
				for c := range C {
					cOff := c * imgS * imgS
					for dr := range P {
						rowOff := cOff + (pr*P+dr)*imgS + pc*P
						for dc := range P {
							dst[idx] = tPix[rowOff+dc]
							idx++
						}
					}
				}
			}
		}

		// 2. Patch linear + trailing CLS + positional_embedding_vlm + layernorm_pre.
		e.patchLinear.MatmulBTInto(&ws, unfolded, x[:nPatches*h], nPatches)
		copy(x[nPatches*h:seq*h], e.classEmbed)
		for i := range seq * h {
			x[i] += e.posEmbed[i]
		}
		applyLayerNormRows(x, e.lnPreW, e.lnPreB, seq, h, 1e-5)

		// 3. Transformer encoder layers.
		for li := range cfg.NumHiddenLayers {
			L := &e.layers[li]
			copy(normBuf, x)
			applyLayerNormRows(normBuf, L.inNormW, L.inNormB, seq, h, 1e-5)

			L.qW.MatmulBTInto(&ws, normBuf, q, seq)
			L.kW.MatmulBTInto(&ws, normBuf, k, seq)
			L.vW.MatmulBTInto(&ws, normBuf, v, seq)
			addBiasRows(q, L.qB, seq, h)
			addBiasRows(k, L.kB, seq, h)
			addBiasRows(v, L.vB, seq, h)

			applyLlama4ComplexRoPE(q, cos, sin, seq, nH, hd)
			applyLlama4ComplexRoPE(k, cos, sin, seq, nH, hd)
			bidirectionalChunkAttn(q, k, v, attnOut, cu, nH, hd, scale)

			L.oW.MatmulBTInto(&ws, attnOut, projOut, seq)
			addBiasRows(projOut, L.oB, seq, h)
			for i := range x {
				x[i] += projOut[i]
			}

			copy(normBuf, x)
			applyLayerNormRows(normBuf, L.postNormW, L.postNormB, seq, h, 1e-5)
			L.fc1W.MatmulBTInto(&ws, normBuf, mlpMid, seq)
			addBiasRows(mlpMid, L.fc1B, seq, cfg.IntermediateSize)
			applyVisionAct(mlpMid, "gelu")
			L.fc2W.MatmulBTInto(&ws, mlpMid, projOut, seq)
			addBiasRows(projOut, L.fc2B, seq, h)
			for i := range x {
				x[i] += projOut[i]
			}
		}

		// 4. layernorm_post, drop CLS, pixel_shuffle, adapter MLP2, optional multi_modal_projector.
		applyLayerNormRows(x, e.lnPostW, e.lnPostB, seq, h, 1e-5)
		shuf := llama4PixelShuffle(x[:nPatches*h], grid, h, cfg.PixelShuffleRatio, outH, outW, shufC)
		e.adapterFC1.MatmulBTInto(&ws, shuf, a1, outPatches)
		applyVisionAct(a1, "gelu")
		e.adapterFC2.MatmulBTInto(&ws, a1, a2, outPatches)
		applyVisionAct(a2, "gelu")

		dst := allOut[tile*outPatches*outDim : (tile+1)*outPatches*outDim]
		if e.hasProjector {
			e.mmProj.MatmulBTInto(&ws, a2, dst, outPatches)
		} else {
			copy(dst, a2)
		}
	}
	return allOut, nil
}

func llama4VisionRoPE(grid, hd int, theta float64) (cos, sin []float32) {
	half := hd / 2
	qtr := half / 2
	ropeFreq := make([]float64, qtr)
	for d := range qtr {
		ropeFreq[d] = 1.0 / math.Pow(theta, float64(2*d)/float64(half))
	}
	seq := grid*grid + 1
	cos = make([]float32, seq*half)
	sin = make([]float32, seq*half)
	for p := range grid * grid {
		fx := float64(p%grid + 1)
		fy := float64(p/grid + 1)
		base := p * half
		for d := range qtr {
			ax := fx * ropeFreq[d]
			cos[base+d] = float32(math.Cos(ax))
			sin[base+d] = float32(math.Sin(ax))
			ay := fy * ropeFreq[d]
			cos[base+qtr+d] = float32(math.Cos(ay))
			sin[base+qtr+d] = float32(math.Sin(ay))
		}
	}
	// Trailing CLS token has angle 0 -> cos=1, sin=0.
	base := grid * grid * half
	for d := range half {
		cos[base+d] = 1
	}
	return cos, sin
}

func applyLlama4ComplexRoPE(x, cos, sin []float32, seq, nH, hd int) {
	half := hd / 2
	for s := range seq {
		cRow := cos[s*half:]
		sRow := sin[s*half:]
		for hi := range nH {
			row := x[(s*nH+hi)*hd:]
			for d := range half {
				re, im := row[2*d], row[2*d+1]
				c, sn := cRow[d], sRow[d]
				row[2*d] = re*c - im*sn
				row[2*d+1] = re*sn + im*c
			}
		}
	}
}

// llama4PixelShuffle mirrors modeling_llama4.py's pixel_shuffle exactly:
// [H, W, C] -> view(H, W*r, C/r).permute(1, 0, 2) -> view(H*r, W*r, C/r^2).permute(1, 0, 2) -> [H*W*r^2, C/r^2].
func llama4PixelShuffle(in []float32, grid, C int, ratio float64, outH, outW, outC int) []float32 {
	midC := int(math.Round(float64(C) / ratio))
	// Step 1: view(grid, outW, midC) then permute(1, 0, 2) -> [outW, grid, midC]
	t1 := make([]float32, len(in))
	for r := range grid {
		for w2 := range outW {
			src := in[(r*outW+w2)*midC : (r*outW+w2+1)*midC]
			dst := t1[(w2*grid+r)*midC : (w2*grid+r+1)*midC]
			copy(dst, src)
		}
	}
	// Step 2: view(outH, outW, outC) then permute(1, 0, 2) -> [outW, outH, outC]
	// Note: t1 has shape [outW, grid, midC] flattened = outW * grid * midC == outH * outW * outC.
	out := make([]float32, len(in))
	for i := range outH {
		for j := range outW {
			src := t1[(i*outW+j)*outC : (i*outW+j+1)*outC]
			dst := out[(j*outH+i)*outC : (j*outH+i+1)*outC]
			copy(dst, src)
		}
	}
	return out
}
