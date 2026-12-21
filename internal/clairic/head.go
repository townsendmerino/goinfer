package clairic

import (
	"fmt"
	"path/filepath"

	"github.com/townsendmerino/aikit/v2/safetensors"
)

type layerNorm struct {
	weight []float32
	bias   []float32
}

type linearLayer struct {
	weight []float32 // [outDim, inDim] row-major
	bias   []float32 // [outDim] or nil
	outDim int
	inDim  int
}

type mhaWeights struct {
	inProjWeight  []float32 // [3*d, d]
	inProjBias    []float32 // [3*d]
	outProjWeight []float32 // [d, d]
	outProjBias   []float32 // [d]
	dim           int
}

type routeLayer struct {
	selfAttn  mhaWeights
	crossAttn mhaWeights
	linear1   linearLayer
	linear2   linearLayer
	norm1     layerNorm
	norm2     layerNorm
	norm3     layerNorm
}

// Head holds the loaded F32 weights of a Cloudflare Clairic typed-extraction head.
type Head struct {
	Cfg HeadConfig

	norm      layerNorm
	tokenNorm layerNorm
	null      linearLayer

	spanQuery  linearLayer
	spanKey    linearLayer
	lengthBias []float32 // [MaxSpan]
	tagQuery   linearLayer
	tagKey     linearLayer
	tagBias    [2]float32
	trim       linearLayer // optional (SpanTrim)

	// Linear readout heads (when Cfg.Readout == "linear").
	numberLin linearLayer
	dateLin   linearLayer
	timeLin   linearLayer

	// Lexical readout & 2-layer TransformerDecoder router (when Cfg.Readout == "lexical").
	routeIn        linearLayer
	kindEmbedding  []float32 // [10, RouteWidth]
	memoryIn       linearLayer
	routeLayers    []routeLayer
	routeNorm      layerNorm
	routeOut       linearLayer
	routeGate      float32
	digitRows      []float32 // [10, HiddenSize] (pre-normalized unit rows)
	monthRows      []float32 // [12, HiddenSize] (pre-normalized unit rows)
	signRows       []float32 // [2, HiddenSize] (pre-normalized unit rows)
	lexicalScale   [3]float32
	slotDown       linearLayer
	slotUp         []float32 // [DigitSlots, SlotRank, 10]
	monthUp        []float32 // [SlotRank, 12]
	signUp         []float32 // [SlotRank, 2]
	slotResidual   linearLayer
	residualGate   float32
	exponent       linearLayer
	slotRouteScale []float32 // [8], optional (AnswerSlotRouting)

	// Estimate, list-end, number-groups, and number-pointer heads.
	itemEnd         linearLayer
	bins            linearLayer
	offset          linearLayer
	overflow        linearLayer
	estimateGate    linearLayer // optional (EstimateLexical)
	estimateSpread  linearLayer // optional (EstimateLexical)
	numberGroupDown linearLayer // optional (NumberGroups)
	numberGroupUp   linearLayer // optional (NumberGroups)
	copyQuery       linearLayer // optional (NumberPointer)
	copyGate        linearLayer // optional (NumberPointer)
}

// LoadHead loads clair_head_config.json and clair_head.safetensors from dir.
func LoadHead(dir string) (*Head, error) {
	cfg, err := LoadConfig(dir)
	if err != nil {
		return nil, err
	}
	st, err := safetensors.OpenSafetensors(filepath.Join(dir, "clair_head.safetensors"))
	if err != nil {
		return nil, fmt.Errorf("clairic: open head safetensors: %w", err)
	}
	defer st.Close()

	h := &Head{Cfg: cfg}
	if err := h.loadCommon(st); err != nil {
		return nil, err
	}
	if cfg.Readout == "lexical" {
		if err := h.loadLexical(st); err != nil {
			return nil, err
		}
	} else {
		if err := h.loadLinearReadout(st); err != nil {
			return nil, err
		}
	}
	if err := h.loadOptional(st); err != nil {
		return nil, err
	}
	return h, nil
}

func (h *Head) loadCommon(st *safetensors.SafetensorsFile) error {
	hs, pw := h.Cfg.HiddenSize, h.Cfg.PointerWidth
	var err error
	if h.norm, err = loadLN(st, "norm", hs); err != nil {
		return err
	}
	if h.tokenNorm, err = loadLN(st, "token_norm", hs); err != nil {
		return err
	}
	if h.null, err = loadLinear(st, "null", 1, hs, true); err != nil {
		return err
	}
	if h.spanQuery, err = loadLinear(st, "span_query", 2*pw, hs, true); err != nil {
		return err
	}
	if h.spanKey, err = loadLinear(st, "span_key", 2*pw, hs, true); err != nil {
		return err
	}
	if h.lengthBias, err = st.TensorF32("length_bias", MaxSpan); err != nil {
		return fmt.Errorf("clairic: length_bias: %w", err)
	}
	if h.tagQuery, err = loadLinear(st, "tag_query", 2*pw, hs, true); err != nil {
		return err
	}
	if h.tagKey, err = loadLinear(st, "tag_key", pw, hs, true); err != nil {
		return err
	}
	tb, err := st.TensorF32("tag_bias", 2)
	if err != nil {
		return fmt.Errorf("clairic: tag_bias: %w", err)
	}
	copy(h.tagBias[:], tb)
	if h.itemEnd, err = loadLinear(st, "item_end", 1, hs, true); err != nil {
		return err
	}
	if h.bins, err = loadLinear(st, "bins", h.Cfg.Bins, hs, true); err != nil {
		return err
	}
	if h.offset, err = loadLinear(st, "offset", h.Cfg.Bins, hs, true); err != nil {
		return err
	}
	if h.overflow, err = loadLinear(st, "overflow", 2, hs, true); err != nil {
		return err
	}
	return nil
}

func (h *Head) loadLinearReadout(st *safetensors.SafetensorsFile) error {
	hs := h.Cfg.HiddenSize
	var err error
	if h.numberLin, err = loadLinear(st, "number", NumberWidth, hs, true); err != nil {
		return err
	}
	if h.dateLin, err = loadLinear(st, "date", DateWidth, hs, true); err != nil {
		return err
	}
	if h.timeLin, err = loadLinear(st, "time", TimeWidth, hs, true); err != nil {
		return err
	}
	return nil
}

func (h *Head) loadLexical(st *safetensors.SafetensorsFile) error {
	hs, rw, sr := h.Cfg.HiddenSize, h.Cfg.RouteWidth, h.Cfg.SlotRank
	var err error
	if h.routeIn, err = loadLinear(st, "route_in", rw, hs, false); err != nil {
		return err
	}
	if h.kindEmbedding, err = st.TensorF32("kind_embedding.weight", len(RouteKinds)+2, rw); err != nil {
		return fmt.Errorf("clairic: kind_embedding.weight: %w", err)
	}
	if h.memoryIn, err = loadLinear(st, "memory_in", rw, hs, false); err != nil {
		return err
	}
	h.routeLayers = make([]routeLayer, h.Cfg.RouteLayers)
	for i := range h.routeLayers {
		if h.routeLayers[i], err = loadRouteLayer(st, fmt.Sprintf("route_layers.%d", i), rw); err != nil {
			return err
		}
	}
	if h.routeNorm, err = loadLN(st, "route_norm", rw); err != nil {
		return err
	}
	if h.routeOut, err = loadLinear(st, "route_out", hs, rw, true); err != nil {
		return err
	}
	if h.routeGate, err = loadScalar(st, "route_gate"); err != nil {
		return err
	}
	if h.digitRows, err = loadUnitRows(st, "digit_rows", 10, hs); err != nil {
		return err
	}
	if h.monthRows, err = loadUnitRows(st, "month_rows", 12, hs); err != nil {
		return err
	}
	if h.signRows, err = loadUnitRows(st, "sign_rows", 2, hs); err != nil {
		return err
	}
	ls, err := st.TensorF32("lexical_scale", 3)
	if err != nil {
		return fmt.Errorf("clairic: lexical_scale: %w", err)
	}
	copy(h.lexicalScale[:], ls)
	if h.slotDown, err = loadLinear(st, "slot_down", (DigitSlots+2)*sr, hs, false); err != nil {
		return err
	}
	if h.slotUp, err = st.TensorF32("slot_up", DigitSlots, sr, 10); err != nil {
		return fmt.Errorf("clairic: slot_up: %w", err)
	}
	if h.monthUp, err = st.TensorF32("month_up", sr, 12); err != nil {
		return fmt.Errorf("clairic: month_up: %w", err)
	}
	if h.signUp, err = st.TensorF32("sign_up", sr, 2); err != nil {
		return fmt.Errorf("clairic: sign_up: %w", err)
	}
	if h.slotResidual, err = loadLinear(st, "slot_residual", DigitSlots*10+12+2, rw, true); err != nil {
		return err
	}
	if h.residualGate, err = loadScalar(st, "residual_gate"); err != nil {
		return err
	}
	if h.exponent, err = loadLinear(st, "exponent", ExponentClasses, hs, true); err != nil {
		return err
	}
	return nil
}

func (h *Head) loadOptional(st *safetensors.SafetensorsFile) error {
	hs, pw := h.Cfg.HiddenSize, h.Cfg.PointerWidth
	var err error
	if h.Cfg.SpanTrim {
		if h.trim, err = loadLinear(st, "trim", 2*TrimClasses, hs, true); err != nil {
			return err
		}
	}
	if h.Cfg.AnswerSlotRouting {
		if h.slotRouteScale, err = st.TensorF32("slot_route_scale", len(RouteKinds)); err != nil {
			return fmt.Errorf("clairic: slot_route_scale: %w", err)
		}
	}
	if h.Cfg.EstimateLexical {
		if h.estimateGate, err = loadLinear(st, "estimate_gate", 1, hs, true); err != nil {
			return err
		}
		if h.estimateSpread, err = loadLinear(st, "estimate_spread", 1+LexicalDigits, hs, true); err != nil {
			return err
		}
	}
	if h.Cfg.NumberGroups {
		if h.numberGroupDown, err = loadLinear(st, "number_group_down", GroupRank, hs, true); err != nil {
			return err
		}
		if h.numberGroupUp, err = loadLinear(st, "number_group_up", NumberGroups*GroupClasses, GroupRank, true); err != nil {
			return err
		}
	}
	if h.Cfg.NumberPointer {
		if h.copyQuery, err = loadLinear(st, "copy_query", 2*pw, hs, true); err != nil {
			return err
		}
		if h.copyGate, err = loadLinear(st, "copy_gate", 1, hs, true); err != nil {
			return err
		}
	}
	return nil
}

func loadLN(st *safetensors.SafetensorsFile, prefix string, dim int) (layerNorm, error) {
	w, err := st.TensorF32(prefix+".weight", dim)
	if err != nil {
		return layerNorm{}, fmt.Errorf("clairic: %s.weight: %w", prefix, err)
	}
	b, err := st.TensorF32(prefix+".bias", dim)
	if err != nil {
		return layerNorm{}, fmt.Errorf("clairic: %s.bias: %w", prefix, err)
	}
	return layerNorm{weight: w, bias: b}, nil
}

func loadLinear(st *safetensors.SafetensorsFile, prefix string, outDim, inDim int, hasBias bool) (linearLayer, error) {
	w, err := st.TensorF32(prefix+".weight", outDim, inDim)
	if err != nil {
		return linearLayer{}, fmt.Errorf("clairic: %s.weight: %w", prefix, err)
	}
	var b []float32
	if hasBias {
		b, err = st.TensorF32(prefix+".bias", outDim)
		if err != nil {
			return linearLayer{}, fmt.Errorf("clairic: %s.bias: %w", prefix, err)
		}
	}
	return linearLayer{weight: w, bias: b, outDim: outDim, inDim: inDim}, nil
}

func loadMHA(st *safetensors.SafetensorsFile, prefix string, dim int) (mhaWeights, error) {
	inW, err := st.TensorF32(prefix+".in_proj_weight", 3*dim, dim)
	if err != nil {
		return mhaWeights{}, fmt.Errorf("clairic: %s.in_proj_weight: %w", prefix, err)
	}
	inB, err := st.TensorF32(prefix+".in_proj_bias", 3*dim)
	if err != nil {
		return mhaWeights{}, fmt.Errorf("clairic: %s.in_proj_bias: %w", prefix, err)
	}
	outW, err := st.TensorF32(prefix+".out_proj.weight", dim, dim)
	if err != nil {
		return mhaWeights{}, fmt.Errorf("clairic: %s.out_proj.weight: %w", prefix, err)
	}
	outB, err := st.TensorF32(prefix+".out_proj.bias", dim)
	if err != nil {
		return mhaWeights{}, fmt.Errorf("clairic: %s.out_proj.bias: %w", prefix, err)
	}
	return mhaWeights{
		inProjWeight:  inW,
		inProjBias:    inB,
		outProjWeight: outW,
		outProjBias:   outB,
		dim:           dim,
	}, nil
}

func loadRouteLayer(st *safetensors.SafetensorsFile, prefix string, rw int) (routeLayer, error) {
	var rl routeLayer
	var err error
	if rl.selfAttn, err = loadMHA(st, prefix+".self_attn", rw); err != nil {
		return routeLayer{}, err
	}
	if rl.crossAttn, err = loadMHA(st, prefix+".multihead_attn", rw); err != nil {
		return routeLayer{}, err
	}
	if rl.linear1, err = loadLinear(st, prefix+".linear1", 4*rw, rw, true); err != nil {
		return routeLayer{}, err
	}
	if rl.linear2, err = loadLinear(st, prefix+".linear2", rw, 4*rw, true); err != nil {
		return routeLayer{}, err
	}
	if rl.norm1, err = loadLN(st, prefix+".norm1", rw); err != nil {
		return routeLayer{}, err
	}
	if rl.norm2, err = loadLN(st, prefix+".norm2", rw); err != nil {
		return routeLayer{}, err
	}
	if rl.norm3, err = loadLN(st, prefix+".norm3", rw); err != nil {
		return routeLayer{}, err
	}
	return rl, nil
}

func loadScalar(st *safetensors.SafetensorsFile, name string) (float32, error) {
	v, err := st.TensorF32(name)
	if err != nil {
		return 0, fmt.Errorf("clairic: %s: %w", name, err)
	}
	if len(v) != 1 {
		return 0, fmt.Errorf("clairic: %s has %d elements, want 1", name, len(v))
	}
	return v[0], nil
}

func loadUnitRows(st *safetensors.SafetensorsFile, name string, rows, dim int) ([]float32, error) {
	v, err := st.TensorF32(name, rows, dim)
	if err != nil {
		return nil, fmt.Errorf("clairic: %s: %w", name, err)
	}
	for r := range rows {
		normalizeUnitInPlace(v[r*dim : (r+1)*dim])
	}
	return v, nil
}
