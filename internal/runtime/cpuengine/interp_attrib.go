package cpuengine

import (
	"fmt"
	"slices"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/decoder/interp"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

// OutputEmbeddingRow writes the LM head's raw row for token id into dst (or Embed when tied).
func (m *Engine) OutputEmbeddingRow(id int, dst []float32) error {
	a := m.W.Arch
	if id < 0 || id >= a.VocabSize {
		return fmt.Errorf("decoder.OutputEmbeddingRow: token id %d outside the vocabulary [0, %d)", id, a.VocabSize)
	}
	if len(dst) != a.HiddenDim {
		return fmt.Errorf("decoder.OutputEmbeddingRow: dst is %d wide, want %d", len(dst), a.HiddenDim)
	}
	w := &m.W.LMHead
	if a.TiedLMHead || w.Rows() == 0 {
		w = &m.W.Embed
	}
	w.Row(id, dst)
	return nil
}

// AttributeStep runs one token forward while decomposing the pre-softcap logit contrast
// logit[winner] - logit[runnerUp] into exact first-order linear contributions across
// embedding and every layer's sublayers (plus optional per-head scores and Logit Lens).
func (m *Engine) AttributeStep(id int, cache *Cache, winner, runnerUp int, opts interp.AttributeOptions) ([]float32, interp.AttributionResult, interp.StepTrace, error) {
	a := m.W.Arch
	if winner < 0 || winner >= a.VocabSize || runnerUp < 0 || runnerUp >= a.VocabSize {
		return nil, interp.AttributionResult{}, interp.StepTrace{}, fmt.Errorf("decoder.AttributeStep: candidate ids (%d, %d) outside vocabulary [0, %d)", winner, runnerUp, a.VocabSize)
	}
	spec := interp.TraceSpec{
		TopNeurons: opts.TopNeurons,
		TopAttn:    opts.TopAttn,
		Router:     true,
		Sublayers:  true,
	}
	lg, tr, emb, err := m.ForwardAblate(id, cache, interp.AblationSpec{}, spec)
	if err != nil {
		return nil, interp.AttributionResult{}, interp.StepTrace{}, err
	}
	logits := slices.Clone(lg)
	hidden := a.HiddenDim
	uWin, uAlt := make([]float32, hidden), make([]float32, hidden)
	if err := m.OutputEmbeddingRow(winner, uWin); err != nil {
		return nil, interp.AttributionResult{}, interp.StepTrace{}, err
	}
	if err := m.OutputEmbeddingRow(runnerUp, uAlt); err != nil {
		return nil, interp.AttributionResult{}, interp.StepTrace{}, err
	}
	uDiff := make([]float32, hidden)
	for i := range hidden {
		uDiff[i] = uWin[i] - uAlt[i]
	}

	prog := m.Program()
	hp := &prog.Head
	nL := len(tr.Sublayers)
	finalH := emb
	if nL > 0 && len(tr.Sublayers[nL-1].Out) == hidden {
		finalH = tr.Sublayers[nL-1].Out
	}
	var normBias []float32
	if hp.Norm.Bias {
		normBias = m.W.FinalNormBias
	}
	wHat, biasDelta := interp.LinearizedFinalNormDirection(
		finalH, m.W.FinalNorm, normBias, uDiff, a.Norm == darch.NormLayer, a.RMSAddOne, a.NormEps, hp.LogitScale,
	)
	pi := interp.LayerDownstreamScales(tr.Sublayers)
	comps, sum := scoreSublayerComponents(emb, tr.Sublayers, wHat, pi, biasDelta, hidden)

	var heads []interp.ComponentScore
	if opts.DecomposeHeads {
		heads = m.decomposeAttnHeads(prog, &tr, wHat, pi)
	}
	var lens []interp.LayerLensPoint
	if opts.IncludeLens {
		rows, layers := make([][]float32, nL), make([]int, nL)
		for l := range nL {
			rows[l], layers[l] = tr.Sublayers[l].Out, l
		}
		lens = m.projectLensRowsWithU(layers, rows, [][]float32{uWin, uAlt}, []int{winner, runnerUp}, winner, runnerUp)
	}
	return logits, interp.AttributionResult{
		Pos:               tr.Pos,
		Winner:            winner,
		RunnerUp:          runnerUp,
		PreSoftcapMargin:  interp.DotF32(finalH, wHat) + biasDelta,
		PostSoftcapMargin: logits[winner] - logits[runnerUp],
		ComponentSum:      float32(sum),
		AttnLayersCovered: tr.AttnLayersCovered,
		TotalLayers:       tr.TotalLayers,
		Components:        comps,
		Heads:             heads,
		Lens:              lens,
	}, tr, nil
}

func scoreSublayerComponents(emb []float32, sublayers []interp.LayerSublayers, wHat, pi []float32, biasDelta float32, hidden int) ([]interp.ComponentScore, float64) {
	pi0 := float32(1)
	if len(pi) > 0 {
		pi0 = pi[0]
	}
	var comps []interp.ComponentScore
	var sum float64
	if len(emb) == hidden {
		d := pi0 * interp.DotF32(emb, wHat)
		comps = append(comps, interp.ComponentScore{Layer: -1, Kind: "embed", Delta: d})
		sum += float64(d)
	}
	for l, sub := range sublayers {
		scaleL := float32(1)
		if l < len(pi) {
			scaleL = pi[l]
		}
		for _, kv := range []struct {
			kind string
			vec  []float32
		}{
			{"attn", sub.Attn},
			{"mlp", sub.MLP},
			{"ple", sub.PLE},
		} {
			if len(kv.vec) == hidden {
				d := scaleL * interp.DotF32(kv.vec, wHat)
				comps = append(comps, interp.ComponentScore{Layer: l, Kind: kv.kind, Delta: d})
				sum += float64(d)
			}
		}
	}
	if biasDelta != 0 {
		comps = append(comps, interp.ComponentScore{Layer: -1, Kind: "bias", Delta: biasDelta})
		sum += float64(biasDelta)
	}
	return comps, sum
}

func (m *Engine) decomposeAttnHeads(prog *program.Program, tr *interp.StepTrace, wHat, pi []float32) []interp.ComponentScore {
	a := m.W.Arch
	hidden := a.HiddenDim
	var out []interp.ComponentScore
	for l := range tr.Sublayers {
		sub := &tr.Sublayers[l]
		if len(sub.Ctx) == 0 {
			continue
		}
		lw := &m.W.Layers[l]
		oProj := &lw.OProj
		if oProj.Rows() == 0 && lw.QAttn != nil {
			oProj = &lw.QAttn.OProj
		}
		qDim := len(sub.Ctx)
		nH := a.HeadsAt(l)
		if oProj.Rows() != hidden || oProj.Cols() != qDim || nH <= 0 || qDim%nH != 0 {
			continue
		}
		hd := qDim / nH
		scaleL := float32(1)
		if l < len(pi) {
			scaleL = pi[l]
		}
		resScale := attnResidualScale(prog, l)
		wDown := make([]float32, hidden)
		for i := range hidden {
			wDown[i] = wHat[i] * scaleL * resScale
		}
		wPreO := wDown
		if !a.SubNorm && len(lw.PostAttnNorm) == hidden { // a sub-norm is already in sub.Ctx, o_proj's input
			z := make([]float32, hidden)
			row := make([]float32, qDim)
			for r := range hidden {
				oProj.Row(r, row)
				z[r] = interp.DotF32(row, sub.Ctx)
				if len(lw.OBias) > r {
					z[r] += lw.OBias[r]
				}
			}
			eps := postAttnNormEps(a, prog, l)
			wPreO = interp.LinearizedRMSDirection(z, lw.PostAttnNorm, wDown, a.RMSAddOne, eps)
		}
		g := pullBackOProj(oProj, wPreO, hidden, qDim)
		var layerHeads []interp.HeadAttn
		if l < len(tr.Attention) {
			layerHeads = tr.Attention[l]
		}
		for h := range nH {
			lo, hi := h*hd, (h+1)*hd
			var top []interp.AttnWeight
			if h < len(layerHeads) {
				top = layerHeads[h].Top
			}
			out = append(out, interp.ComponentScore{
				Layer:   l,
				Kind:    "head",
				Head:    h,
				Delta:   interp.DotF32(sub.Ctx[lo:hi], g[lo:hi]),
				TopAttn: top,
			})
		}
	}
	return out
}

func postAttnNormEps(a *darch.Architecture, prog *program.Program, l int) float64 {
	eps := a.NormEps
	if a.Gemma4 != nil && l >= 0 && l < len(prog.Layers) {
		for i := range prog.Layers[l] {
			if prog.Layers[l][i].Kind == program.OpNorm && prog.Layers[l][i].Norm.Slot == program.SlotPostAttn {
				return prog.Layers[l][i].Norm.Eps
			}
		}
	}
	return eps
}

func pullBackOProj(oProj interface {
	Row(int, []float32)
}, wPreO []float32, hidden, qDim int) []float32 {
	gAcc := make([]float64, qDim)
	row := make([]float32, qDim)
	for r := range hidden {
		wr := float64(wPreO[r])
		if wr == 0 {
			continue
		}
		oProj.Row(r, row)
		for c := range qDim {
			gAcc[c] += wr * float64(row[c])
		}
	}
	g := make([]float32, qDim)
	for c := range qDim {
		g[c] = float32(gAcc[c])
	}
	return g
}

func attnResidualScale(prog *program.Program, layer int) float32 {
	if layer < 0 || layer >= len(prog.Layers) {
		return 1
	}
	seenFFN := false
	for i := range prog.Layers[layer] {
		o := &prog.Layers[layer][i]
		switch o.Kind {
		case program.OpFFN:
			seenFFN = true
		case program.OpResidual:
			if !seenFFN {
				if o.Res.Scale != 0 {
					return float32(o.Res.Scale)
				}
				return 1
			}
		}
	}
	return 1
}

// ProjectLensRows projects post-layer pre-norm residuals through final norm, LM head
// rows for candidates, logit scale, and final softcap.
func (m *Engine) ProjectLensRows(layers []int, rows [][]float32, candidates []int, winner, runnerUp int) ([]interp.LayerLensPoint, error) {
	if len(candidates) == 0 {
		return nil, fmt.Errorf("decoder.PromptLogitLens: empty candidates")
	}
	hidden := m.W.Arch.HiddenDim
	uRows := make([][]float32, len(candidates))
	for i, id := range candidates {
		uRows[i] = make([]float32, hidden)
		if err := m.OutputEmbeddingRow(id, uRows[i]); err != nil {
			return nil, err
		}
	}
	return m.projectLensRowsWithU(layers, rows, uRows, candidates, winner, runnerUp), nil
}

func (m *Engine) projectLensRowsWithU(layers []int, rows, uRows [][]float32, candidates []int, winner, runnerUp int) []interp.LayerLensPoint {
	hp := &m.Program().Head
	invScale := float32(1)
	if hp.LogitScale != 0 && hp.LogitScale != 1 {
		invScale = float32(1 / hp.LogitScale)
	}
	pts := make([]interp.LayerLensPoint, len(rows))
	for i, row := range rows {
		normed := slices.Clone(row)
		m.FinalNorm(normed)
		lg := make(map[int]float32, len(candidates))
		for j, id := range candidates {
			v := interp.DotF32(normed, uRows[j]) * invScale
			lg[id] = interp.ApplySoftcap(v, hp.Softcap)
		}
		var margin float32
		if wv, okW := lg[winner]; okW {
			if rv, okR := lg[runnerUp]; okR {
				margin = wv - rv
			}
		}
		pts[i] = interp.LayerLensPoint{Layer: layers[i], Logits: lg, Margin: margin}
	}
	return pts
}
