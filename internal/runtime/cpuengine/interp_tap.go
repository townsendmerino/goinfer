package cpuengine

import (
	"fmt"
	"math"
	"slices"

	"github.com/townsendmerino/goinfer/decoder/interp"
)

// CacheInterp holds per-pass interpretability configuration, causal ablation masks,
// and captured intermediates on a Cache. A nil pointer disables all taps and ablations
// with a single check at operation boundaries.
type CacheInterp struct {
	Spec   interp.TraceSpec
	Ablate interp.AblationSpec
	Embed  []float32
	Trace  interp.StepTrace
}

// ForwardTrace runs one token forward and returns the next-token logits alongside the
// intermediates requested by spec. Output logits and KV mutations are bit-identical to Forward.
func (m *Engine) ForwardTrace(id int, cache *Cache, spec interp.TraceSpec) ([]float32, interp.StepTrace, error) {
	lg, tr, _, err := m.ForwardAblate(id, cache, interp.AblationSpec{}, spec)
	return lg, tr, err
}

// ForwardAblate runs one token forward under ablate and records any taps requested by spec,
// returning the logits, the captured trace, and (when spec.Sublayers is true) the pre-layer-0
// embedding vector. When both ablate and spec are zero, cache.Interp remains nil.
func (m *Engine) ForwardAblate(id int, cache *Cache, ablate interp.AblationSpec, spec interp.TraceSpec) ([]float32, interp.StepTrace, []float32, error) {
	nL := m.W.Arch.NumLayers
	for _, l := range spec.Layers {
		if l < 0 || l >= nL {
			return nil, interp.StepTrace{}, nil, fmt.Errorf("decoder.ForwardTrace: layer %d out of range [0,%d)", l, nL)
		}
	}
	if spec.Sublayers && m.Program().InterpSublayersUncovered() {
		return nil, interp.StepTrace{}, nil, fmt.Errorf("decoder.ForwardTrace: %w (%s)", interp.ErrSublayersUnsupported, m.W.Arch.Name)
	}
	pos := cache.Pos()
	attnLayers := m.Program().AttnLayerCount()
	if !spec.Active() && !ablate.Active() {
		lg, err := m.Forward(id, cache)
		return lg, interp.StepTrace{Pos: pos, AttnLayersCovered: attnLayers, TotalLayers: nL}, nil, err
	}
	ci := &CacheInterp{
		Spec:   spec,
		Ablate: ablate,
		Trace: interp.StepTrace{
			Pos:               pos,
			AttnLayersCovered: attnLayers,
			TotalLayers:       nL,
		},
	}
	if spec.TopAttn > 0 {
		ci.Trace.Attention = make([][]interp.HeadAttn, nL)
	}
	if spec.Sublayers {
		ci.Trace.Sublayers = make([]interp.LayerSublayers, nL)
		for l := range ci.Trace.Sublayers {
			ci.Trace.Sublayers[l].Layer = l
		}
	}
	prev := cache.Interp
	cache.Interp = ci
	defer func() { cache.Interp = prev }()

	lg, err := m.Forward(id, cache)
	if err != nil {
		return nil, interp.StepTrace{}, nil, err
	}
	if ci.Trace.Attention != nil {
		anyAttn := false
		for _, ha := range ci.Trace.Attention {
			if len(ha) > 0 {
				anyAttn = true
				break
			}
		}
		if !anyAttn {
			ci.Trace.Attention = nil
		}
	}
	return lg, ci.Trace, ci.Embed, nil
}

func (c *Cache) wantNeurons(layer int) int {
	if c == nil || c.Interp == nil || c.Interp.Spec.TopNeurons <= 0 || !c.Interp.Spec.WantsLayer(layer) {
		return 0
	}
	return c.Interp.Spec.TopNeurons
}

func (c *Cache) wantAttn(layer int) int {
	if c == nil || c.Interp == nil || c.Interp.Spec.TopAttn <= 0 || !c.Interp.Spec.WantsLayer(layer) {
		return 0
	}
	return c.Interp.Spec.TopAttn
}

func (c *Cache) wantRouter(layer int) bool {
	return c != nil && c.Interp != nil && c.Interp.Spec.Router && c.Interp.Spec.WantsLayer(layer)
}

func (c *Cache) wantSublayers() bool {
	return c != nil && c.Interp != nil && c.Interp.Spec.Sublayers
}

func (c *Cache) hasKeyMask() bool {
	return c != nil && c.Interp != nil && len(c.Interp.Ablate.MaskKeySpans) > 0
}

func (c *Cache) keyMasked(absPos int) bool {
	return c != nil && c.Interp != nil && c.Interp.Ablate.KeyMasked(absPos)
}

func (c *Cache) applyHeadAblations(layer int, ctx []float32, nHeads, headDim int) {
	if c == nil || c.Interp == nil || len(c.Interp.Ablate.ZeroHeads) == 0 {
		return
	}
	for _, lh := range c.Interp.Ablate.ZeroHeads {
		if lh[0] == layer && lh[1] >= 0 && lh[1] < nHeads {
			lo, hi := lh[1]*headDim, (lh[1]+1)*headDim
			if hi <= len(ctx) {
				clear(ctx[lo:hi])
			}
		}
	}
}

func (c *Cache) applyNeuronClamps(layer, expert int, acts []float32) {
	if c == nil || c.Interp == nil || len(c.Interp.Ablate.ClampNeurons) == 0 {
		return
	}
	for _, nc := range c.Interp.Ablate.ClampNeurons {
		if nc.Layer == layer && nc.Expert == expert && nc.Index >= 0 && nc.Index < len(acts) {
			acts[nc.Index] = nc.Value
		}
	}
}

func (c *Cache) applyExpertSuppression(layer int, scores []float32) bool {
	if c == nil || c.Interp == nil || len(c.Interp.Ablate.SuppressExperts) == 0 {
		return false
	}
	negInf := float32(math.Inf(-1))
	changed := false
	for _, le := range c.Interp.Ablate.SuppressExperts {
		if le[0] == layer && le[1] >= 0 && le[1] < len(scores) {
			scores[le[1]] = negInf
			changed = true
		}
	}
	return changed
}

// prepareHeadAttn returns a pre-sized per-head destination slice for layer so concurrent
// head workers can write disjoint slots without synchronization.
func (c *Cache) prepareHeadAttn(layer, nHeads int) ([]interp.HeadAttn, int) {
	topM := c.wantAttn(layer)
	if topM <= 0 || nHeads <= 0 || layer < 0 || layer >= len(c.Interp.Trace.Attention) {
		return nil, 0
	}
	dst := make([]interp.HeadAttn, nHeads)
	c.Interp.Trace.Attention[layer] = dst
	return dst, topM
}

func (c *Cache) recordEmbed(h []float32) {
	if !c.wantSublayers() {
		return
	}
	c.Interp.Embed = slices.Clone(h)
}

func (c *Cache) recordNeurons(layer, expert int, acts []float32) {
	k := c.wantNeurons(layer)
	if k <= 0 {
		return
	}
	c.Interp.Trace.Neurons = append(c.Interp.Trace.Neurons, interp.LayerNeurons{
		Layer:  layer,
		Expert: expert,
		Spikes: interp.TopKNeurons(acts, k),
	})
}

func (c *Cache) recordRouter(layer int, scores []float32, idx []int, wts []float32) {
	if !c.wantRouter(layer) {
		return
	}
	c.Interp.Trace.Router = append(c.Interp.Trace.Router, interp.RouterDecision{
		Layer:   layer,
		Experts: slices.Clone(idx),
		Weights: slices.Clone(wts),
		Margin:  interp.RouterBoundaryMargin(scores, idx),
	})
}

func (c *Cache) recordSubCtx(layer int, ctx []float32) {
	if !c.wantSublayers() || layer < 0 || layer >= len(c.Interp.Trace.Sublayers) {
		return
	}
	c.Interp.Trace.Sublayers[layer].Ctx = slices.Clone(ctx)
}

func addOrCloneSub(dst *[]float32, src []float32, scale float32) {
	if len(*dst) == 0 {
		out := slices.Clone(src)
		if scale != 0 && scale != 1 {
			for i := range out {
				out[i] *= scale
			}
		}
		*dst = out
		return
	}
	if scale != 0 && scale != 1 {
		AddScaled(*dst, src, scale)
		return
	}
	AddResidual(*dst, src)
}

func (c *Cache) recordSubAttn(layer int, attn []float32, scale float32) {
	if !c.wantSublayers() || layer < 0 || layer >= len(c.Interp.Trace.Sublayers) {
		return
	}
	addOrCloneSub(&c.Interp.Trace.Sublayers[layer].Attn, attn, scale)
}

func (c *Cache) recordSubMLP(layer int, mlp []float32, scale float32) {
	if !c.wantSublayers() || layer < 0 || layer >= len(c.Interp.Trace.Sublayers) {
		return
	}
	addOrCloneSub(&c.Interp.Trace.Sublayers[layer].MLP, mlp, scale)
}

func (c *Cache) recordSubPLE(layer int, ple []float32) {
	if !c.wantSublayers() || layer < 0 || layer >= len(c.Interp.Trace.Sublayers) {
		return
	}
	addOrCloneSub(&c.Interp.Trace.Sublayers[layer].PLE, ple, 1)
}

func (c *Cache) recordSubOut(layer int, scalar float32, out []float32) {
	if !c.wantSublayers() || layer < 0 || layer >= len(c.Interp.Trace.Sublayers) {
		return
	}
	sub := &c.Interp.Trace.Sublayers[layer]
	sub.Scalar = scalar
	sub.Out = slices.Clone(out)
}
