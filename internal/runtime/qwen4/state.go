package qwen4

import (
	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// State holds all mutable per-sequence recurrent and KV cache state for a Qwen4-MoE forward pass.
type State struct {
	Pos        int
	eosTokenID int
	Layers     []layerState
	ws         linalg.Workspace

	// Reusable scratch buffers (sized once on allocation).
	hyper    []float32 // [hc_count * hidden]
	hcNorm   []float32 // [hc_count * hidden]
	hcDown   []float32 // [hc_lowrank]
	hcUp     []float32 // [hc_count * hidden]
	hcInj    []float32 // [hc_count]
	mixed    []float32 // [hidden]
	subOut   []float32 // [hidden]
	pleOut   []float32 // [hc_count * hidden]
	pleEmb   []float32 // [ple_embed_dim]
	pleKey   []float32 // [hc_count * hidden]
	pleVal   []float32 // [hidden]
	pleQuery []float32 // [hc_count * hidden]
	pleGated []float32 // [hc_count * hidden]
	pleGNorm []float32 // [hc_count * hidden]

	// Reusable per-layer scratch buffers for GDN, QSA, and MoE (zero per-token allocs).
	gdnQKV        []float32 // [convDim]
	gdnZ          []float32 // [valDim]
	gdnConv       []float32 // [convDim]
	gdnOut        []float32 // [valDim]
	moeLogits     []float32 // [numExperts]
	moeGate       []float32 // [moeInter]
	moeUp         []float32 // [moeInter]
	moeOut        []float32 // [hidden]
	moeSharedGate []float32 // [sharedInter]
	moeSharedUp   []float32 // [sharedInter]
	moeSharedOut  []float32 // [hidden]
	qsaQG         []float32 // [2 * nHeads * headDim]
	qsaQ          []float32 // [nHeads * headDim]
	qsaGate       []float32 // [nHeads * headDim]
	qsaK          []float32 // [nKV * headDim]
	qsaV          []float32 // [nKV * headDim]
	qsaIdxQK      []float32 // [(idxNH + 1) * idxHD]
	qsaCtx        []float32 // [nHeads * headDim]
	qsaCos        []float32 // [headDim / 2]
	qsaSin        []float32 // [headDim / 2]
}

type layerState struct {
	// Gated DeltaNet state (linear_attention layers)
	convBuf []float32 // [(convKernel-1) * convDim]
	ssm     []float32 // [numVHeads * keyHeadDim * valHeadDim]

	// QSA + GQA KV state (full_attention / indexed_attention layers)
	kCache       []float32 // [pos * kvDim]
	vCache       []float32 // [pos * kvDim]
	idxTail      []float32 // raw indexer keys in current incomplete block [tailLen * idxHeadDim]
	idxTailLen   int
	idxCompKeys  []float32 // compressed+normed+RoPE'd group keys [numGroups * idxHeadDim]
	idxCompCount int

	// PLE state (only on layers in ple_layer_ids)
	tokHist    []int     // ring of recent tokens for n-gram lookup
	segPos     int       // tokens seen strictly after the last EOS (excluding current token)
	pleConvBuf []float32 // [(pleConvKernel-1)*ngramSize * hcDim] ring buffer
	pleConvPos int       // number of tokens pushed to pleConvBuf
}

// NewState allocates per-sequence state for a Qwen4-MoE model.
func NewState(a *darch.Architecture) *State {
	q4 := a.Qwen4
	g := a.Qwen35
	hd := a.HiddenDim
	hcDim := q4.HCCount * hd
	s := &State{
		eosTokenID: q4.EOSTokenID,
		Layers:     make([]layerState, a.NumLayers),
		hyper:      make([]float32, hcDim),
		hcNorm:     make([]float32, hcDim),
		hcDown:     make([]float32, q4.HCLowrank),
		hcUp:       make([]float32, hcDim),
		hcInj:      make([]float32, q4.HCCount),
		mixed:      make([]float32, hd),
		subOut:     make([]float32, hd),
		pleOut:     make([]float32, hcDim),
		pleEmb:     make([]float32, q4.PLEEmbedDim),
		pleKey:     make([]float32, hcDim),
		pleVal:     make([]float32, hd),
		pleQuery:   make([]float32, hcDim),
		pleGated:   make([]float32, hcDim),
		pleGNorm:   make([]float32, hcDim),
	}
	keyDim := g.KeyHeadDim * g.NumKeyHeads
	valDim := g.ValueHeadDim * g.NumValueHeads
	convDim := 2*keyDim + valDim
	s.gdnQKV = make([]float32, convDim)
	s.gdnZ = make([]float32, valDim)
	s.gdnConv = make([]float32, convDim)
	s.gdnOut = make([]float32, valDim)
	if a.MoE != nil {
		s.moeLogits = make([]float32, a.MoE.NumExperts)
		s.moeGate = make([]float32, a.MoE.IntermediateDim)
		s.moeUp = make([]float32, a.MoE.IntermediateDim)
		s.moeOut = make([]float32, hd)
		if a.MoE.SharedIntermediateDim > 0 {
			s.moeSharedGate = make([]float32, a.MoE.SharedIntermediateDim)
			s.moeSharedUp = make([]float32, a.MoE.SharedIntermediateDim)
			s.moeSharedOut = make([]float32, hd)
		}
	}
	qDim := a.NumHeads * a.HeadDim
	kvDim := a.NumKVHeads * a.HeadDim
	s.qsaQG = make([]float32, 2*qDim)
	s.qsaQ = make([]float32, qDim)
	s.qsaGate = make([]float32, qDim)
	s.qsaK = make([]float32, kvDim)
	s.qsaV = make([]float32, kvDim)
	s.qsaIdxQK = make([]float32, (q4.IndexerNHeads+1)*q4.IndexerHeadDim)
	s.qsaCtx = make([]float32, qDim)
	s.qsaCos = make([]float32, max(a.HeadDim/2, 1))
	s.qsaSin = make([]float32, max(a.HeadDim/2, 1))
	for l := range a.NumLayers {
		ls := &s.Layers[l]
		if a.IsLinearLayer(l) {
			if g.ConvKernel > 1 {
				ls.convBuf = make([]float32, (g.ConvKernel-1)*convDim)
			}
			ls.ssm = make([]float32, g.NumValueHeads*g.KeyHeadDim*g.ValueHeadDim)
		} else {
			ls.idxTail = make([]float32, q4.IndexerCompressRatio*q4.IndexerHeadDim)
		}
		if q4.PLEIndexOf(l) >= 0 {
			ls.tokHist = make([]int, q4.NgramSize)
			for i := range ls.tokHist {
				ls.tokHist[i] = q4.EOSTokenID
			}
			histLen := (q4.PLEConvKernelSize - 1) * q4.NgramSize
			if histLen > 0 {
				ls.pleConvBuf = make([]float32, histLen*hcDim)
			}
		}
	}
	return s
}

// Reset clears all per-sequence recurrent and KV state back to position 0.
func (s *State) Reset() {
	if s == nil {
		return
	}
	s.Pos = 0
	clear(s.hyper)
	clear(s.hcNorm)
	clear(s.hcDown)
	clear(s.hcUp)
	clear(s.hcInj)
	clear(s.mixed)
	clear(s.subOut)
	clear(s.pleOut)
	clear(s.pleEmb)
	clear(s.pleKey)
	clear(s.pleVal)
	clear(s.pleQuery)
	clear(s.pleGated)
	clear(s.pleGNorm)
	clear(s.gdnQKV)
	clear(s.gdnZ)
	clear(s.gdnConv)
	clear(s.gdnOut)
	clear(s.moeLogits)
	clear(s.moeGate)
	clear(s.moeUp)
	clear(s.moeOut)
	clear(s.moeSharedGate)
	clear(s.moeSharedUp)
	clear(s.moeSharedOut)
	clear(s.qsaQG)
	clear(s.qsaQ)
	clear(s.qsaGate)
	clear(s.qsaK)
	clear(s.qsaV)
	clear(s.qsaIdxQK)
	clear(s.qsaCtx)
	clear(s.qsaCos)
	clear(s.qsaSin)
	for l := range s.Layers {
		ls := &s.Layers[l]
		clear(ls.convBuf)
		clear(ls.ssm)
		ls.kCache = ls.kCache[:0]
		ls.vCache = ls.vCache[:0]
		clear(ls.idxTail)
		ls.idxTailLen = 0
		ls.idxCompKeys = ls.idxCompKeys[:0]
		ls.idxCompCount = 0
		for i := range ls.tokHist {
			ls.tokHist[i] = s.eosTokenID
		}
		ls.segPos = 0
		clear(ls.pleConvBuf)
		ls.pleConvPos = 0
	}
}

// LastHyper returns a copy of the 4-stream hyper-connection residual [hc_count * hidden]
// as it stood at the end of the last decoder layer (before FinalMixer), for MTP drafting.
func (s *State) LastHyper() []float32 {
	out := make([]float32, len(s.hyper))
	copy(out, s.hyper)
	return out
}

// StateSnapshot holds a lossless copy of a Qwen4 State's recurrent and KV cache positions,
// allowing speculative verification to roll back rejected draft tokens with bit-exact fidelity.
type StateSnapshot struct {
	pos    int
	hyper  []float32
	layers []layerSnapshot
}

type layerSnapshot struct {
	convBuf      []float32
	ssm          []float32
	kLen         int
	vLen         int
	idxTail      []float32
	idxTailLen   int
	idxCompLen   int
	idxCompCount int
	tokHist      []int
	segPos       int
	pleConvBuf   []float32
	pleConvPos   int
}

// Snapshot captures every mutable recurrent and KV length in s so Restore can return s
// to this exact position after speculative verification.
func (s *State) Snapshot() *StateSnapshot {
	snap := &StateSnapshot{
		pos:    s.Pos,
		hyper:  append([]float32(nil), s.hyper...),
		layers: make([]layerSnapshot, len(s.Layers)),
	}
	for l := range s.Layers {
		ls := &s.Layers[l]
		snap.layers[l] = layerSnapshot{
			convBuf:      append([]float32(nil), ls.convBuf...),
			ssm:          append([]float32(nil), ls.ssm...),
			kLen:         len(ls.kCache),
			vLen:         len(ls.vCache),
			idxTail:      append([]float32(nil), ls.idxTail...),
			idxTailLen:   ls.idxTailLen,
			idxCompLen:   len(ls.idxCompKeys),
			idxCompCount: ls.idxCompCount,
			tokHist:      append([]int(nil), ls.tokHist...),
			segPos:       ls.segPos,
			pleConvBuf:   append([]float32(nil), ls.pleConvBuf...),
			pleConvPos:   ls.pleConvPos,
		}
	}
	return snap
}

// Restore rolls s back to snap (truncating QSA KV/indexer caches and restoring GDN and PLE state).
func (s *State) Restore(snap *StateSnapshot) {
	s.Pos = snap.pos
	copy(s.hyper, snap.hyper)
	for l := range s.Layers {
		ls := &s.Layers[l]
		sl := &snap.layers[l]
		copy(ls.convBuf, sl.convBuf)
		copy(ls.ssm, sl.ssm)
		ls.kCache = ls.kCache[:sl.kLen]
		ls.vCache = ls.vCache[:sl.vLen]
		copy(ls.idxTail, sl.idxTail)
		ls.idxTailLen = sl.idxTailLen
		ls.idxCompKeys = ls.idxCompKeys[:sl.idxCompLen]
		ls.idxCompCount = sl.idxCompCount
		copy(ls.tokHist, sl.tokHist)
		ls.segPos = sl.segPos
		copy(ls.pleConvBuf, sl.pleConvBuf)
		ls.pleConvPos = sl.pleConvPos
	}
}
