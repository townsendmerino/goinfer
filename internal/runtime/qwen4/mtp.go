package qwen4

import (
	"math"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// MTPState holds the single QSA layer's KV/indexer cache and scratch buffers for Qwen4-MoE's
// Multi-Token Prediction (MTP) speculative drafting block.
type MTPState struct {
	Pos   int
	layer layerState
	st    State // reuses qsaAttnForward / moeForward / applyGatedResidual scratch buffers

	eNorm []float32 // [hidden]
	hNorm []float32 // [hc_count * hidden]
	eProj []float32 // [hidden]
	hProj []float32 // [hidden]
}

// NewMTPState allocates per-sequence state for Qwen4-MoE's MTP block.
func NewMTPState(a *darch.Architecture) *MTPState {
	q4 := a.Qwen4
	hd := a.HiddenDim
	hcDim := q4.HCCount * hd
	qDim := a.NumHeads * a.HeadDim
	kvDim := a.NumKVHeads * a.HeadDim
	ms := &MTPState{
		layer: layerState{
			idxTail: make([]float32, q4.IndexerCompressRatio*q4.IndexerHeadDim),
		},
		st: State{
			hyper:    make([]float32, hcDim),
			hcNorm:   make([]float32, hcDim),
			hcDown:   make([]float32, q4.HCLowrank),
			hcUp:     make([]float32, hcDim),
			hcInj:    make([]float32, q4.HCCount),
			mixed:    make([]float32, hd),
			subOut:   make([]float32, hd),
			qsaQG:    make([]float32, 2*qDim),
			qsaQ:     make([]float32, qDim),
			qsaGate:  make([]float32, qDim),
			qsaK:     make([]float32, kvDim),
			qsaV:     make([]float32, kvDim),
			qsaIdxQK: make([]float32, (q4.IndexerNHeads+1)*q4.IndexerHeadDim),
			qsaCtx:   make([]float32, qDim),
			qsaCos:   make([]float32, max(a.HeadDim/2, 1)),
			qsaSin:   make([]float32, max(a.HeadDim/2, 1)),
		},
		eNorm: make([]float32, hd),
		hNorm: make([]float32, hcDim),
		eProj: make([]float32, hd),
		hProj: make([]float32, hd),
	}
	if a.MoE != nil {
		ms.st.moeLogits = make([]float32, a.MoE.NumExperts)
		ms.st.moeGate = make([]float32, a.MoE.IntermediateDim)
		ms.st.moeUp = make([]float32, a.MoE.IntermediateDim)
		ms.st.moeOut = make([]float32, hd)
		if a.MoE.SharedIntermediateDim > 0 {
			ms.st.moeSharedGate = make([]float32, a.MoE.SharedIntermediateDim)
			ms.st.moeSharedUp = make([]float32, a.MoE.SharedIntermediateDim)
			ms.st.moeSharedOut = make([]float32, hd)
		}
	}
	return ms
}

// Reset clears the MTP KV/indexer cache back to position 0.
func (ms *MTPState) Reset() {
	ms.Pos = 0
	ms.layer.kCache = ms.layer.kCache[:0]
	ms.layer.vCache = ms.layer.vCache[:0]
	clear(ms.layer.idxTail)
	ms.layer.idxTailLen = 0
	ms.layer.idxCompKeys = ms.layer.idxCompKeys[:0]
	ms.layer.idxCompCount = 0
}

// MTPSnapshot records the MTP KV and QSA indexer positions for speculative rollback.
type MTPSnapshot struct {
	pos          int
	kLen         int
	vLen         int
	idxTail      []float32
	idxTailLen   int
	idxCompLen   int
	idxCompCount int
}

// Snapshot captures ms's current KV and QSA indexer state.
func (ms *MTPState) Snapshot() *MTPSnapshot {
	return &MTPSnapshot{
		pos:          ms.Pos,
		kLen:         len(ms.layer.kCache),
		vLen:         len(ms.layer.vCache),
		idxTail:      append([]float32(nil), ms.layer.idxTail...),
		idxTailLen:   ms.layer.idxTailLen,
		idxCompLen:   len(ms.layer.idxCompKeys),
		idxCompCount: ms.layer.idxCompCount,
	}
}

// Restore rolls ms back to snap.
func (ms *MTPState) Restore(snap *MTPSnapshot) {
	ms.Pos = snap.pos
	ms.layer.kCache = ms.layer.kCache[:snap.kLen]
	ms.layer.vCache = ms.layer.vCache[:snap.vLen]
	copy(ms.layer.idxTail, snap.idxTail)
	ms.layer.idxTailLen = snap.idxTailLen
	ms.layer.idxCompKeys = ms.layer.idxCompKeys[:snap.idxCompLen]
	ms.layer.idxCompCount = snap.idxCompCount
}

func rmsNormAddOneWhole(dst, x, w []float32, eps float64) {
	var ss float64
	for _, v := range x {
		f := float64(v)
		ss += f * f
	}
	inv := float32(1.0 / math.Sqrt(ss/float64(len(x))+eps))
	for i, v := range x {
		dst[i] = v * inv * (1.0 + w[i])
	}
}

// RunMTPStep executes one Qwen4-MoE MTP block step at sequence position pos, combining the
// next token's embedding tokEmbed ([hidden]) with the 4-stream residual trunkHyper ([hc_count*hidden])
// from the trunk (or from a previous chained MTP step). It returns mixedOut ([hidden], ready for the
// target's LM head without an extra final norm) and nextHyper ([hc_count*hidden], the post-block
// 4-stream residual for chaining a subsequent draft step).
func RunMTPStep(tokEmbed, trunkHyper []float32, pos int, a *darch.Architecture, mtp *archparts.Qwen4MTPWeights, ms *MTPState) (mixedOut, nextHyper []float32) {
	q4 := a.Qwen4
	hd := a.HiddenDim
	hc := q4.HCCount
	s := &ms.st

	// 1. Pre-FC zero-centered RMSNorms: h_norm uses ONE RMS over the full hc*hidden vector,
	//    e_norm uses RMS over hidden.
	rmsNormAddOneWhole(ms.hNorm, trunkHyper, mtp.PreFCNormHidden, a.NormEps)
	rmsNormAddOneWhole(ms.eNorm, tokEmbed, mtp.PreFCNormEmbed, a.NormEps)

	// 2. Per-stream fusion: res_hc[st] = fc_embedding @ e_norm + fc_hidden @ h_norm[st].
	mtp.FCEmbed.MatmulBTInto(&s.ws, ms.eNorm, ms.eProj, 1)
	for st := range hc {
		mtp.FCHidden.MatmulBTInto(&s.ws, ms.hNorm[st*hd:(st+1)*hd], ms.hProj, 1)
		off := st * hd
		for j := range hd {
			s.hyper[off+j] = ms.eProj[j] + ms.hProj[j]
		}
	}

	// 3. Single full-attention QSA + MoE layer with 4-stream hyper-connections.
	lw := darch.LayerWeights{
		QAttn:        mtp.QAttn,
		Router:       mtp.Router,
		Experts:      mtp.Experts,
		SharedExpert: mtp.SharedExpert,
		SharedGate:   mtp.SharedGate,
	}
	// Find a global (full_attention) layer index for RoPEInvFreq (all QSA layers share it).
	ropeLayer := 0
	for l := range a.NumLayers {
		if !a.IsLinearLayer(l) {
			ropeLayer = l
			break
		}
	}
	applyGatedResidual(&s.ws, s.mixed, s.hcInj, s.hyper, s.hcNorm, s.hcDown, s.hcUp, &mtp.AttnHC, hc, hd, a.NormEps)
	qsaAttnForward(s, s.subOut, s.mixed, ropeLayer, a, &lw, mtp.Indexer, &ms.layer, pos, nil, 0)
	injectResidual(s.hyper, s.subOut, s.hcInj, hc, hd)

	applyGatedResidual(&s.ws, s.mixed, s.hcInj, s.hyper, s.hcNorm, s.hcDown, s.hcUp, &mtp.MLPHC, hc, hd, a.NormEps)
	moeForward(s, s.subOut, s.mixed, a, &lw)
	injectResidual(s.hyper, s.subOut, s.hcInj, hc, hd)

	nextHyper = append([]float32(nil), s.hyper...)
	mixedOut = make([]float32, hd)
	applyGatedResidual(&s.ws, mixedOut, nil, s.hyper, s.hcNorm, s.hcDown, s.hcUp, &mtp.FinalMixer, hc, hd, a.NormEps)
	ms.Pos = pos + 1
	return mixedOut, nextHyper
}
