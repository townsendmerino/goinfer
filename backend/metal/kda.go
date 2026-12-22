//go:build darwin

package metal

import (
	"fmt"
	"math"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// kdaState holds the resident's Kimi Delta Attention (Ling 3.0 / bailing_hybrid) parameters,
// pipelines, per-token scratch, and geometry uniforms. kda nil means no KDA layers.
type kdaState struct {
	kda                                      *kdaParams
	pKdaDecay, pKdaRule, pKdaGNorm           Pipeline
	kdaQ, kdaK, kdaV, kdaConv                Buffer
	kdaQn, kdaKn, kdaF, kdaDecay, kdaBt      Buffer
	kdaG, kdaCore, kdaGated, kdaGq, kdaGSc   Buffer
	uKdaDim, uKdaK, uKdaH, uKdaD, uKdaQScale Buffer
	uKdaLowerBound, uKdaVBase                Buffer
}

// kdaParams carries the model-level KDA geometry shared across all linear layers.
type kdaParams struct {
	nH, d, dim, convK, stateElems int
	qScale, lowerBound            float32
}

// kdaLayer holds one KDA layer's device weights and persistent streaming state.
type kdaLayer struct {
	qW, qS, kW, kS, vW, vS  Buffer
	fW, fS, gW, gS          Buffer
	outW, outS              Buffer
	bW, bS                  Buffer
	qConvW, kConvW, vConvW  Buffer
	dtBias, expA, normW     Buffer
	winQ, winK, winV, state Buffer
	slotWinQ, slotWinK      []Buffer
	slotWinV, slotState     []Buffer
}

func buildKDA(m residentModel) (*kdaParams, error) {
	kp := m.Weights().Arch.KDA
	if kp == nil {
		return nil, nil
	}
	if recurrentInt8Load(m) {
		return nil, fmt.Errorf("metal: a KDA model runs resident at int4 only; its int8 projections would be re-quantized to int4 here, so it runs on the CPU")
	}
	dim := kp.NumHeads * kp.HeadDim
	return &kdaParams{
		nH: kp.NumHeads, d: kp.HeadDim, dim: dim, convK: kp.ConvKernel,
		stateElems: kp.NumHeads * kp.HeadDim * kp.HeadDim,
		qScale:     float32(1 / math.Sqrt(float64(kp.HeadDim))),
		lowerBound: float32(kp.LowerBound),
	}, nil
}

func (r *resident) initKDA(m residentModel, pipe func(string) Pipeline) error {
	kp, err := buildKDA(m)
	if err != nil {
		return err
	}
	if kp != nil {
		r.kda = kp
		r.buildKDAPipes(pipe)
	}
	return nil
}

func (r *resident) buildKDAPipes(pipe func(string) Pipeline) {
	r.pDnConv = pipe("delta_conv")
	r.pDnNorm = pipe("delta_norm")
	r.pKdaDecay = pipe("kda_decay")
	r.pKdaRule = pipe("kda_rule")
	r.pKdaGNorm = pipe("kda_gnorm")
}

func kdaStateBuffersOn(d *Device, m residentModel, l int) (winQ, winK, winV, state Buffer, err error) {
	specs := stateSpecsOf(m, l)
	if len(specs) != 4 || specs[0].Name != "window-q" || specs[1].Name != "window-k" || specs[2].Name != "window-v" || specs[3].Name != "state" {
		return Buffer{}, Buffer{}, Buffer{}, Buffer{}, fmt.Errorf("metal: layer %d's KDA state is %v, want window-q/k/v and state", l, specs)
	}
	return NewBufferFloatsOn(mem.LineState, d, make([]float32, specs[0].Floats)),
		NewBufferFloatsOn(mem.LineState, d, make([]float32, specs[1].Floats)),
		NewBufferFloatsOn(mem.LineState, d, make([]float32, specs[2].Floats)),
		NewBufferFloatsOn(mem.LineState, d, make([]float32, specs[3].Floats)), nil
}

func buildKDALayer(d *Device, m residentModel, l int, p *kdaParams, mk func(*linalg.WeightMat) (Buffer, Buffer)) (*kdaLayer, error) {
	kw := m.Weights().Layers[l].KDA
	if kw == nil {
		return nil, fmt.Errorf("metal: layer %d has no KDA weights", l)
	}
	L := &kdaLayer{}
	L.qW, L.qS = mk(&kw.QProj)
	L.kW, L.kS = mk(&kw.KProj)
	L.vW, L.vS = mk(&kw.VProj)
	L.fW, L.fS = mk(&kw.FProj)
	L.gW, L.gS = mk(&kw.GProj)
	L.outW, L.outS = mk(&kw.OProj)
	bWM := linalg.QuantizeInt8(kw.BProj, p.nH, len(kw.BProj)/p.nH, false)
	var err error
	if L.bW, L.bS, err = int8BufOn(mem.LineDense, d, &bWM); err != nil {
		return nil, err
	}
	L.qConvW = NewBufferFloatsOn(mem.LineDense, d, kw.QConvW)
	L.kConvW = NewBufferFloatsOn(mem.LineDense, d, kw.KConvW)
	L.vConvW = NewBufferFloatsOn(mem.LineDense, d, kw.VConvW)
	L.dtBias = NewBufferFloatsOn(mem.LineDense, d, kw.DtBias)
	expA := make([]float32, len(kw.ALog))
	for i, a := range kw.ALog {
		expA[i] = float32(math.Exp(float64(a)))
	}
	L.expA = NewBufferFloatsOn(mem.LineDense, d, expA)
	L.normW = NewBufferFloatsOn(mem.LineDense, d, kw.ONormW)
	if L.winQ, L.winK, L.winV, L.state, err = kdaStateBuffersOn(d, m, l); err != nil {
		return nil, err
	}
	return L, nil
}

func (r *resident) allocKDASlots(m residentModel, n int) error {
	if r.kda == nil || n < 2 {
		return nil
	}
	for i := range r.layers {
		K := r.layers[i].kda
		if K == nil {
			continue
		}
		K.slotWinQ, K.slotWinK, K.slotWinV, K.slotState = []Buffer{K.winQ}, []Buffer{K.winK}, []Buffer{K.winV}, []Buffer{K.state}
		for range n - 1 {
			wq, wk, wv, st, err := kdaStateBuffersOn(r.d, m, i)
			if err != nil {
				return err
			}
			K.slotWinQ = append(K.slotWinQ, wq)
			K.slotWinK = append(K.slotWinK, wk)
			K.slotWinV = append(K.slotWinV, wv)
			K.slotState = append(K.slotState, st)
		}
	}
	return nil
}

func (r *resident) resetKDA() {
	if r.kda == nil {
		return
	}
	for i := range r.layers {
		if K := r.layers[i].kda; K != nil {
			clear(K.winQ.Floats())
			clear(K.winK.Floats())
			clear(K.winV.Floats())
			clear(K.state.Floats())
		}
	}
}

func (r *resident) resetKDASlot(s int) {
	if r.kda == nil {
		return
	}
	for i := range r.layers {
		K := r.layers[i].kda
		if K == nil {
			continue
		}
		wq, wk, wv, st := K.winQ, K.winK, K.winV, K.state
		if s < len(K.slotWinQ) {
			wq, wk, wv, st = K.slotWinQ[s], K.slotWinK[s], K.slotWinV[s], K.slotState[s]
		}
		clear(wq.Floats())
		clear(wk.Floats())
		clear(wv.Floats())
		clear(st.Floats())
	}
}

func (r *resident) encodeKDACoreOn(e *Encoder, L *residLayer, x Buffer) {
	kp := r.kda
	K := L.kda
	dimBytes := kp.dim * 4
	r.gemvExt(e, gemvExtKCoal, kp.dim, r.H, K.qW, K.qS, r.aq, r.aSc, r.kdaQ, r.uH)
	r.gemvExt(e, gemvExtKCoal, kp.dim, r.H, K.kW, K.kS, r.aq, r.aSc, r.kdaK, r.uH)
	r.gemvExt(e, gemvExtKCoal, kp.dim, r.H, K.vW, K.vS, r.aq, r.aSc, r.kdaV, r.uH)
	r.gemvExt(e, gemvExtKCoal, kp.dim, r.H, K.fW, K.fS, r.aq, r.aSc, r.kdaF, r.uH)
	r.gemvExt(e, gemvExtKCoal, kp.dim, r.H, K.gW, K.gS, r.aq, r.aSc, r.kdaG, r.uH)
	e.Dispatch(r.pGemvW8, kp.nH*32, 32, r.aq, r.aSc, K.bW, K.bS, r.kdaBt, r.uH)
	e.Dispatch(r.pDnConv, kp.dim, 256, r.kdaQ, K.qConvW, K.winQ, r.kdaConv.At(0), r.uKdaDim, r.uKdaK)
	e.Dispatch(r.pDnConv, kp.dim, 256, r.kdaK, K.kConvW, K.winK, r.kdaConv.At(dimBytes), r.uKdaDim, r.uKdaK)
	e.Dispatch(r.pDnConv, kp.dim, 256, r.kdaV, K.vConvW, K.winV, r.kdaConv.At(2*dimBytes), r.uKdaDim, r.uKdaK)
	e.Dispatch(r.pDnNorm, kp.nH*tgReduceAttn, tgReduceAttn, r.kdaConv, r.kdaQn, r.kdaKn, r.uKdaH, r.uKdaD, r.uKdaDim, r.uKdaQScale)
	e.Dispatch(r.pKdaDecay, kp.dim, 256, r.kdaF, K.dtBias, K.expA, r.kdaDecay, r.uKdaDim, r.uKdaD, r.uKdaLowerBound)
	e.Dispatch(r.pKdaRule, kp.dim, 128, r.kdaQn, r.kdaKn, r.kdaConv, r.kdaDecay, r.kdaBt, K.state, r.kdaCore, r.uKdaH, r.uKdaD, r.uKdaVBase)
	e.Dispatch(r.pKdaGNorm, kp.nH*tgReduceAttn, tgReduceAttn, r.kdaCore, r.kdaG, K.normW, r.kdaGated, r.uKdaH, r.uKdaD, r.uEps)
	e.Dispatch(r.pQv, 256, 256, r.kdaGated, r.kdaGq, r.kdaGSc, r.uKdaDim)
	e.DispatchTG(r.pSAResid, r.H*32, 256, kp.dim*2, K.outW, K.outS, r.kdaGq, r.kdaGSc, x, r.uKdaDim)
}
