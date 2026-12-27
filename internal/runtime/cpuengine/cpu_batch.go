package cpuengine

import (
	"fmt"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/internal/runtime/normact"
)

// CPUBatchCacheEligible is decodeMultiStep's per-cache scope: append-forever KV at any precision (no sliding-window ring) with no
// adapter, tree mask or manual position. A token on any other cache runs production's own forward.
func CPUBatchCacheEligible(c *Cache) error {
	if c == nil || c.Scr == nil || c.LocalAny || len(c.LoRALayers) > 0 || c.TreeMask != nil || c.ManualPos {
		return fmt.Errorf("cpu batch: not a plain append-forever cache")
	}
	return nil
}

// CPUBatchFusedW4A8 lets decodeMultiStep run an int4 layer's q‖k‖v, and its gate‖up, each as one batched W4A8 call over
// the B rows instead of one Matmul per projection. The kernel (linalg.MatmulBTBatchInto) is numerically identical to
// calling MatmulBTW4A8Into once per op, so this changes only how many fork/joins a step pays. A package variable, not
// an environment read: the measurement flips it in-process to
// interleave its arms.
var CPUBatchFusedW4A8 = true

// W4A8FusedOps fills ops with one linalg.BatchOp per weight for a fused batched W4A8 call and reports whether the group
// qualifies: fusion on, every weight int4 with canonical or row4 bytes eligible for linalg.MatmulBTBatchInto across any M,
// one weight-group size, one K, and one activation-quant group. It returns that group size and activation-quant group.
// Anything else keeps the per-projection Matmul calls.
func W4A8FusedOps(ops []linalg.BatchOp, ws []*linalg.WeightMat, dsts [][]float32) (group, actGroup int, ok bool) {
	if !CPUBatchFusedW4A8 {
		return 0, 0, false
	}
	repackedRow4Only, quadAligned := false, true
	for i, w := range ws {
		_, _, g, canon := w.Int4F16()
		row4 := w.Int4Layout() == "row4"
		if !IsW4A8(w) || (!canon && !row4) || w.Cols() != ws[0].Cols() || w.ActQuantGroup() != ws[0].ActQuantGroup() {
			return 0, 0, false
		}
		if !canon {
			repackedRow4Only = true
		}
		quadAligned = quadAligned && w.Rows()%4 == 0
		var gi int
		ops[i], gi = WMW4A8Op(w, dsts[i])
		if gi != g || (i > 0 && g != group) {
			return 0, 0, false
		}
		group = g
	}
	if repackedRow4Only && (!quadAligned || group != 32 || ws[0].Cols() < 32 || ws[0].Cols()%32 != 0) {
		return 0, 0, false
	}
	return group, ws[0].ActQuantGroup(), true
}

func w4a8BatchFusedOps(ops []linalg.BatchOp, ws []*linalg.WeightMat, dsts [][]float32) (group, actGroup int, ok bool) {
	if !activeHooks().W4A8BatchEnabled {
		return 0, 0, false
	}
	return W4A8FusedOps(ops, ws, dsts)
}

// DecodeMultiStep is the batched CPU decode's step: one forward carrying B independent sequences, each with its own KV
// cache at its own position, one token each. The projections, o-proj, MLP and LM head run as M = B matmuls through the
// kernels forwardN uses (bit-identical to M = 1 row for row, by forwardN's own contract). Attention runs per sequence
// over its own cache, exactly as attendToken's default (f32 KV, append-forever) case does at decode. Every row's
// logits are bit-identical to that sequence's own m.Forward (TestMC2_decodeMultiStepBitIdentical,
// TestCPUBatch_everyEligibleFixtureBitIdentical).
func (m *Engine) DecodeMultiStep(ids []int, caches []*Cache) ([][]float32, error) {
	for i, c := range caches {
		if err := CPUBatchCacheEligible(c); err != nil {
			return nil, fmt.Errorf("cache %d: %w", i, err)
		}
	}
	prog := m.Program()
	hidden, vocab := m.W.Arch.HiddenDim, m.W.Arch.VocabSize
	h := make([]float32, len(ids)*hidden)
	emb := prog.Embed
	for b, id := range ids {
		hb := h[b*hidden : (b+1)*hidden]
		m.W.Embed.Row(id, hb)
		if emb.PreScaleNormEps != 0 {
			if m.W.Arch.Inkling2Head == nil {
				return nil, fmt.Errorf("decoder: pre-scale embedding norm without Inkling 2 head weights")
			}
			normact.RMS(hb, m.W.Arch.Inkling2Head.EmbedNorm, 1, hidden, emb.PreScaleNormEps, false)
		}
		if s := emb.Scale; s != 0 && s != 1 {
			for j := range hb {
				hb[j] *= float32(s)
			}
		}
		if emb.NormEps != 0 {
			if len(m.W.Arch.EmbedNorm) == 0 {
				return nil, fmt.Errorf("decoder: post-scale embedding norm without EmbedNorm weights")
			}
			normact.RMS(hb, m.W.Arch.EmbedNorm, 1, hidden, emb.NormEps, false)
		}
	}
	h, err := m.WalkMulti(prog, h, caches)
	if err != nil {
		return nil, err
	}
	flat := m.LMHeadN(h, len(ids))
	out := make([][]float32, len(ids))
	for b := range out {
		out[b] = flat[b*vocab : (b+1)*vocab]
	}
	return out, nil
}
