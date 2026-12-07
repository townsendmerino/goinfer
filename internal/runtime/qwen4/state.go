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
