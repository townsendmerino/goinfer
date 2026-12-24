package cpuengine

import (
	"context"
	"math"
	"slices"

	"github.com/townsendmerino/goinfer/internal/runtime/hybridattn"
	"github.com/townsendmerino/goinfer/internal/runtime/normact"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

// AttnLayerCounts returns the count of full/sliding softmax attention layers and the total
// transformer layer count in m's program.
func (m *Engine) AttnLayerCounts() (fullAttn, total int) {
	return len(m.FullAttnLayers()), m.W.Arch.NumLayers
}

// PlanSalienceTaps selects up to maxAttnLayers evenly-spaced full-attention layers (l >= 1)
// and returns them alongside the sorted unique predecessor/residual tap layers needed to
// evaluate both last-query attention salience and resLayers in a single forward pass.
func (m *Engine) PlanSalienceTaps(maxAttnLayers int, resLayers []int) (chosenAttn, taps []int, attnTotal int) {
	fullAttn := m.FullAttnLayers()
	attnTotal = len(fullAttn)
	var eligible []int
	for _, l := range fullAttn {
		if l >= 1 {
			eligible = append(eligible, l)
		}
	}
	if maxAttnLayers > 0 && len(eligible) > 0 {
		if len(eligible) <= maxAttnLayers {
			chosenAttn = eligible
		} else {
			chosenAttn = make([]int, maxAttnLayers)
			for i := range maxAttnLayers {
				idx := max(((i+1)*len(eligible)/maxAttnLayers)-1, 0)
				chosenAttn[i] = eligible[idx]
			}
		}
	}
	taps = make([]int, 0, len(chosenAttn)+len(resLayers))
	for _, l := range chosenAttn {
		taps = append(taps, l-1)
	}
	taps = append(taps, resLayers...)
	slices.Sort(taps)
	taps = slices.Compact(taps)
	return chosenAttn, taps, attnTotal
}

// ComputeSalienceAndResiduals reduces captured per-tap activation rows [nTok * HiddenDim]
// (filling allRows on the CPU walker when residentOk is false) into head- and layer-averaged
// causal attention salience alpha[0..nTok-1] and final-position residuals for resLayers.
func (m *Engine) ComputeSalienceAndResiduals(ctx context.Context, prompt []int, cache *Cache, chosenAttn, taps, resLayers []int, allRows [][]float32, residentOk bool) (salience []float32, residuals [][]float32, sampled int, err error) {
	nTok := len(prompt)
	hidden := m.W.Arch.HiddenDim
	if !residentOk && len(taps) > 0 {
		allRows = make([][]float32, len(taps))
		for i := range taps {
			allRows[i] = make([]float32, 0, nTok*hidden)
		}
		for _, id := range prompt {
			if err := ctx.Err(); err != nil {
				return nil, nil, 0, err
			}
			_, capTok, ferr := m.ForwardCapture(id, cache, taps)
			if ferr != nil {
				return nil, nil, 0, ferr
			}
			for i := range taps {
				allRows[i] = append(allRows[i], capTok[i]...)
			}
		}
	}
	salience = make([]float32, nTok)
	for _, l := range chosenAttn {
		idx, _ := slices.BinarySearch(taps, l-1)
		probs, okL := m.LayerLastQueryAttention(l, allRows[idx], nTok)
		if !okL {
			continue
		}
		sampled++
		for p := range nTok {
			salience[p] += probs[p]
		}
	}
	if sampled > 0 {
		inv := 1.0 / float32(sampled)
		for p := range nTok {
			salience[p] *= inv
		}
	}
	if len(resLayers) > 0 {
		lastOff := (nTok - 1) * hidden
		residuals = make([][]float32, len(resLayers))
		for i, l := range resLayers {
			idx, _ := slices.BinarySearch(taps, l)
			residuals[i] = slices.Clone(allRows[idx][lastOff : lastOff+hidden])
		}
	}
	return salience, residuals, sampled, nil
}

// FullAttnLayers returns the 0-based layer indices that execute full causal or sliding-window
// softmax attention (OpAttention or OpGatedAttn), excluding recurrent DeltaNet/Mamba/ShortConv/KDA layers.
func (m *Engine) FullAttnLayers() []int {
	prog := m.Program()
	var out []int
	for l := range prog.Layers {
		for i := range prog.Layers[l] {
			k := prog.Layers[l][i].Kind
			if k == program.OpAttention || k == program.OpGatedAttn {
				out = append(out, l)
				break
			}
		}
	}
	return out
}

// LayerLastQueryAttention computes the head-averaged causal attention distribution
// alpha[0..nRows-1] (summing to 1.0) at query position pos = nRows - 1 for full-attention
// layer l, given layer l's pre-norm input residual stream inRows ([nRows * HiddenDim]).
// Returns (nil, false) when layer l is not a standard or gated softmax attention layer.
func (m *Engine) LayerLastQueryAttention(layer int, inRows []float32, nRows int) ([]float32, bool) {
	arch := m.W.Arch
	hidden := arch.HiddenDim
	if nRows <= 0 || len(inRows) < nRows*hidden {
		return nil, false
	}
	prog := m.Program()
	if layer < 0 || layer >= len(prog.Layers) {
		return nil, false
	}
	ops := prog.Layers[layer]
	lw := &m.W.Layers[layer]

	var (
		hasInNorm bool
		inNorm    program.NormParams
		hasProj   bool
		projP     program.ProjParams
		hasQKNorm bool
		qkNormP   program.QKNormParams
		hasRope   bool
		ropeP     program.RopeParams
		hasAttn   bool
		attnP     program.AttentionParams
		hasGated  bool
		gatedP    program.GatedAttnParams
	)
	for i := range ops {
		o := &ops[i]
		switch o.Kind {
		case program.OpNorm:
			if o.Norm.Slot == program.SlotPreAttn && !hasInNorm {
				hasInNorm, inNorm = true, o.Norm
			}
		case program.OpProjQKV:
			hasProj, projP = true, o.Proj
		case program.OpQKNorm:
			hasQKNorm, qkNormP = true, o.QKNorm
		case program.OpRope:
			hasRope, ropeP = true, o.Rope
		case program.OpAttention:
			hasAttn, attnP = true, o.Attn
		case program.OpGatedAttn:
			hasGated, gatedP = true, o.Gated
		}
	}
	if !hasInNorm || (!hasAttn && !hasGated) {
		return nil, false
	}

	normed := make([]float32, nRows*hidden)
	nw, nb := lw.NormWeights(inNorm)
	for r := range nRows {
		src := inRows[r*hidden : (r+1)*hidden]
		dst := normed[r*hidden : (r+1)*hidden]
		ApplyNorm(inNorm, dst, src, nw, nb, hidden)
	}

	nH, nKV, hd := arch.HeadsAt(layer), arch.NumKVHeads, arch.HeadDim
	if nH <= 0 || nKV <= 0 || hd <= 0 || nH%nKV != 0 {
		return nil, false
	}
	kvDim := nKV * hd
	qLast := make([]float32, nH*hd)
	kAll := make([]float32, nRows*kvDim)
	lastNormed := normed[(nRows-1)*hidden : nRows*hidden]

	if hasGated {
		qa := lw.QAttn
		if qa == nil {
			return nil, false
		}
		qg := make([]float32, 2*nH*hd)
		Matmul(m.Be, &qa.QProj, lastNormed, qg, 1)
		gate := make([]float32, nH*hd)
		hybridattn.SplitQGate(qg, qLast, gate, nH, hd)
		Matmul(m.Be, &qa.KProj, normed, kAll, nRows)
		normSingleQK(gatedP.QKNorm, qLast, qa.QNorm, nH, hd)
		for r := range nRows {
			kr := kAll[r*kvDim : (r+1)*kvDim]
			normSingleQK(gatedP.QKNorm, kr, qa.KNorm, nKV, hd)
			applyRope(&gatedP.Rope, nil, kr, 0, nKV, hd, r, nil, 0)
		}
		applyRope(&gatedP.Rope, qLast, nil, nH, 0, hd, nRows-1, nil, 0)
		attnP = gatedP.Attn
	} else {
		if !hasProj {
			return nil, false
		}
		Matmul(m.Be, &lw.QProj, lastNormed, qLast, 1)
		Matmul(m.Be, &lw.KProj, normed, kAll, nRows)
		if projP.Bias {
			AddBias(qLast, lw.QBias)
			for r := range nRows {
				AddBias(kAll[r*kvDim:(r+1)*kvDim], lw.KBias)
			}
		}
		if hasQKNorm {
			normSingleQK(qkNormP, qLast, lw.QNorm, nH, hd)
			for r := range nRows {
				normSingleQK(qkNormP, kAll[r*kvDim:(r+1)*kvDim], lw.KNorm, nKV, hd)
			}
		}
		if hasRope {
			for r := range nRows {
				applyRope(&ropeP, nil, kAll[r*kvDim:(r+1)*kvDim], 0, nKV, hd, r, nil, 0)
			}
			applyRope(&ropeP, qLast, nil, nH, 0, hd, nRows-1, nil, 0)
		}
	}

	scale := attnP.Scale
	if scale == 0 {
		scale = arch.AttnScale
	}
	if scale == 0 {
		scale = 1.0 / math.Sqrt(float64(hd))
	}
	softcap := attnP.Softcap
	start := 0
	if attnP.Window > 0 && nRows > attnP.Window {
		start = nRows - attnP.Window
	}

	meanProbs := make([]float32, nRows)
	scores := make([]float64, nRows)
	gqa := nH / nKV
	invH := 1.0 / float64(nH)
	for h := range nH {
		qh := qLast[h*hd : (h+1)*hd]
		kvH := h / gqa
		maxS := math.Inf(-1)
		for r := start; r < nRows; r++ {
			kh := kAll[r*kvDim+kvH*hd : r*kvDim+(kvH+1)*hd]
			var dot float64
			for d := range hd {
				dot += float64(qh[d]) * float64(kh[d])
			}
			sc := dot * scale
			if softcap > 0 {
				sc = softcap * math.Tanh(sc/softcap)
			}
			scores[r] = sc
			if sc > maxS {
				maxS = sc
			}
		}
		var sumExp float64
		for r := start; r < nRows; r++ {
			e := math.Exp(scores[r] - maxS)
			scores[r] = e
			sumExp += e
		}
		if sumExp > 0 {
			invSum := invH / sumExp
			for r := start; r < nRows; r++ {
				meanProbs[r] += float32(scores[r] * invSum)
			}
		}
	}
	return meanProbs, true
}

func normSingleQK(p qkNormParams, vec, weight []float32, heads, hd int) {
	if heads <= 0 || len(vec) == 0 {
		return
	}
	if p.Form == qkL2 {
		l2NormHeads(vec, heads, hd, p.Eps)
		return
	}
	if len(weight) == 0 {
		return
	}
	if p.Whole {
		normact.RMS(vec, weight, 1, heads*hd, p.Eps, p.AddOne)
		return
	}
	normact.RMS(vec, weight, heads, hd, p.Eps, p.AddOne)
}
