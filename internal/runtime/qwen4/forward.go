package qwen4

import (
	"fmt"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// RunLayer executes decoder layer l of Qwen4-MoE at sequence position pos, updating h ([HiddenDim]) in place.
// On layer 0, h holds the token embedding and is replicated across all hc_count hyper-connection streams;
// on intermediate layers, h receives stream 0 for capture hooks; on the last layer, FinalMixer collapses
// all hc_count streams into h (ready for LMHead without an extra FinalNorm). When mropePos is non-nil,
// QSA attention and indexer RoPE use 3D m-RoPE for prefill positions (< len(mropePos)) and scalar
// pos+mropeDelta for decode positions past the prompt.
func RunLayer(l int, h []float32, id, pos int, mropePos [][3]int, mropeDelta int, w *darch.Weights, s *State) error {
	a := w.Arch
	q4 := a.Qwen4
	head := a.Qwen4Head
	if head == nil || len(head.Layers) != a.NumLayers {
		return fmt.Errorf("qwen4: weights not loaded (head=%v)", head != nil)
	}
	hd := a.HiddenDim
	hcCount := q4.HCCount
	if l == 0 {
		for st := range hcCount {
			copy(s.hyper[st*hd:(st+1)*hd], h)
		}
	}
	ql := head.Layers[l]
	lw := &w.Layers[l]
	ls := &s.Layers[l]
	if ql.PLE != nil {
		if err := pleForward(id, s, ls, ql.PLE, q4, hd, a.NormEps); err != nil {
			return err
		}
	}
	// Attention / GDN sub-block with gated residual.
	applyGatedResidual(&s.ws, s.mixed, s.hcInj, s.hyper, s.hcNorm, s.hcDown, s.hcUp, &ql.AttnHC, hcCount, hd, a.NormEps)
	if a.IsLinearLayer(l) {
		gdnForward(s, s.subOut, s.mixed, a, lw, ls)
	} else {
		qsaAttnForward(s, s.subOut, s.mixed, l, a, lw, ql.Indexer, ls, pos, mropePos, mropeDelta)
	}
	injectResidual(s.hyper, s.subOut, s.hcInj, hcCount, hd)

	// SparseMoE sub-block with gated residual.
	applyGatedResidual(&s.ws, s.mixed, s.hcInj, s.hyper, s.hcNorm, s.hcDown, s.hcUp, &ql.MLPHC, hcCount, hd, a.NormEps)
	moeForward(s, s.subOut, s.mixed, a, lw)
	injectResidual(s.hyper, s.subOut, s.hcInj, hcCount, hd)

	if l == a.NumLayers-1 {
		applyGatedResidual(&s.ws, h, nil, s.hyper, s.hcNorm, s.hcDown, s.hcUp, &head.FinalMixer, hcCount, hd, a.NormEps)
		s.Pos = pos + 1
	} else {
		copy(h, s.hyper[:hd])
	}
	return nil
}
