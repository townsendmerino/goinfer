//go:build darwin

package metal

import (
	"fmt"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// shortConvState holds the resident's LFM2/LFM3 gated short-convolution parameters, pipeline,
// per-token scratch, and uniforms. sconv is nil for models without OpShortConv layers.
type shortConvState struct {
	sconv        *shortConvParams
	pScStep      Pipeline
	scProj, scY  Buffer // [3*convDim] and [convDim] f32 scratch
	scYq, scYSc  Buffer // int8 quantized scY + scale for out_proj
	uScDim, uScK Buffer // convDim and K uniforms
}

type shortConvParams struct {
	convDim, convK int
}

type shortConvLayer struct {
	inW, inS   Buffer // [3*convDim, H] per-row int8
	outW, outS Buffer // [H, convDim] per-row int8
	convW      Buffer // [convDim, K] f32 depthwise taps
	win        Buffer // rolling conv window of depth convK-1 (oldest first, mem.LineState)
	// slotWin is each KV slot's own window, slot 0's first; win is the bound slot's (useKVSlot). Empty on a one-slot build.
	slotWin []Buffer
}

func buildShortConv(m residentModel) (*shortConvParams, error) {
	g := m.Weights().Arch.LFM2
	if g == nil {
		return nil, nil
	}
	if g.ConvDim <= 0 || g.ConvLCache <= 0 {
		return nil, fmt.Errorf("metal: short-conv invalid geometry dim=%d K=%d", g.ConvDim, g.ConvLCache)
	}
	return &shortConvParams{convDim: g.ConvDim, convK: g.ConvLCache}, nil
}

func quantizeShortConvMat(wm *linalg.WeightMat) (linalg.WeightMat, error) {
	if _, _, _, ok := wm.Int8(); ok {
		return *wm, nil
	}
	rows, cols := wm.Rows(), wm.Cols()
	if rows <= 0 || cols <= 0 {
		return linalg.WeightMat{}, fmt.Errorf("empty short-conv projection %dx%d", rows, cols)
	}
	f32 := make([]float32, rows*cols)
	for r := range rows {
		wm.Row(r, f32[r*cols:(r+1)*cols])
	}
	return linalg.QuantizeInt8(f32, rows, cols, false), nil
}

func buildShortConvLayer(d *Device, m residentModel, alias *weightAlias, l, hidden int, p *shortConvParams) (*shortConvLayer, error) {
	sc := m.Weights().Layers[l].ShortConv
	if sc == nil {
		return nil, fmt.Errorf("metal: layer %d: short-conv weights are nil", l)
	}
	if sc.InProj.Rows() != 3*p.convDim || sc.InProj.Cols() != hidden ||
		sc.OutProj.Rows() != hidden || sc.OutProj.Cols() != p.convDim {
		return nil, fmt.Errorf("metal: layer %d: short-conv projections %dx%d and %dx%d, want %dx%d and %dx%d",
			l, sc.InProj.Rows(), sc.InProj.Cols(), sc.OutProj.Rows(), sc.OutProj.Cols(),
			3*p.convDim, hidden, hidden, p.convDim)
	}
	if len(sc.ConvW) != p.convDim*p.convK {
		return nil, fmt.Errorf("metal: layer %d: short-conv conv_w len %d, want %d", l, len(sc.ConvW), p.convDim*p.convK)
	}
	inWM, err := quantizeShortConvMat(&sc.InProj)
	if err != nil {
		return nil, fmt.Errorf("metal: layer %d in_proj: %w", l, err)
	}
	outWM, err := quantizeShortConvMat(&sc.OutProj)
	if err != nil {
		return nil, fmt.Errorf("metal: layer %d out_proj: %w", l, err)
	}
	inW, inS, err := int8BufAOn(mem.LineDense, d, alias, &inWM)
	if err != nil {
		return nil, fmt.Errorf("metal: layer %d in_proj: %w", l, err)
	}
	outW, outS, err := int8BufAOn(mem.LineDense, d, alias, &outWM)
	if err != nil {
		return nil, fmt.Errorf("metal: layer %d out_proj: %w", l, err)
	}
	win, err := stateWindowOn(d, m, l)
	if err != nil {
		return nil, err
	}
	return &shortConvLayer{
		inW:   inW,
		inS:   inS,
		outW:  outW,
		outS:  outS,
		convW: NewBufferFloatsOn(mem.LineDense, d, sc.ConvW),
		win:   win,
	}, nil
}

// stateWindowOn allocates layer l's zeroed conv window from stateSpecsOf: a short convolution keeps a window and no state.
func stateWindowOn(d *Device, m residentModel, l int) (Buffer, error) {
	specs := stateSpecsOf(m, l)
	if len(specs) != 1 || specs[0].Name != "window" {
		return Buffer{}, fmt.Errorf("metal: layer %d's recurrent state is %v, and the short convolution holds a window", l, specs)
	}
	return NewBufferFloatsOn(mem.LineState, d, make([]float32, max(specs[0].Floats, 1))), nil
}

// allocShortConvSlots is allocRecurrentSlots for the short-conv layers.
func (r *resident) allocShortConvSlots(m residentModel, n int) error {
	if r.sconv == nil || n < 2 {
		return nil
	}
	for i := range r.layers {
		S := r.layers[i].sconv
		if S == nil {
			continue
		}
		S.slotWin = []Buffer{S.win}
		for range n - 1 {
			win, err := stateWindowOn(r.d, m, i)
			if err != nil {
				return err
			}
			S.slotWin = append(S.slotWin, win)
		}
	}
	return nil
}

// encodeShortConvCoreOn runs the LFM2/LFM3 gated short-conv mixer from the pre-normed activation
// in r.aq/r.aSc through out_proj, optional sandwich postAttnNorm, and residual add into x.
func (r *resident) encodeShortConvCoreOn(e *Encoder, L *residLayer, x, win Buffer) {
	p, S := r.sconv, L.sconv
	e.Dispatch(r.pGemvW8, 3*p.convDim*32, 32, r.aq, r.aSc, S.inW, S.inS, r.scProj, r.uH)
	e.Dispatch(r.pScStep, p.convDim, 256, r.scProj, S.convW, win, r.scY, r.uScDim, r.uScK)
	e.Dispatch(r.pQv, 256, 256, r.scY, r.scYq, r.scYSc, r.uScDim)
	e.Dispatch(r.pGemvW8, r.H*32, 32, r.scYq, r.scYSc, S.outW, S.outS, r.oO, r.uScDim)
	if r.sandwich {
		e.Dispatch(r.pRmsF32, tgReduceNorm, tgReduceNorm, r.oO, L.postAttnNorm, r.uH, r.uPostEps, r.uAddOne)
	}
	e.Dispatch(r.pRes, r.H, 256, x, r.oO)
}

// resetShortConv zeroes every short-conv layer's bound conv window, the whole of each buffer as the state list sized it.
func (r *resident) resetShortConv() {
	if r.sconv == nil {
		return
	}
	for i := range r.layers {
		if S := r.layers[i].sconv; S != nil {
			clear(S.win.Floats())
		}
	}
}

// resetShortConvSlot is resetShortConv for KV slot s: the slot's own windows, or the layers' one on a one-slot build.
func (r *resident) resetShortConvSlot(s int) {
	if r.sconv == nil {
		return
	}
	for i := range r.layers {
		S := r.layers[i].sconv
		if S == nil {
			continue
		}
		win := S.win
		if s < len(S.slotWin) {
			win = S.slotWin[s]
		}
		clear(win.Floats())
	}
}
