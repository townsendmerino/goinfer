//go:build darwin

package metal

import (
	"fmt"
	"slices"

	"github.com/townsendmerino/goinfer/internal/runtime/program"
)

// Metal's names for internal/program's sublayers: a layer's steps are its sublayers, each one of Metal's fused blocks.
type (
	layerStep = program.Sublayer
	stepSpan  = program.SublayerSpan
)

const (
	stepAttention   = program.SublayerAttention
	stepDeltaNet    = program.SublayerDeltaNet
	stepKDA         = program.SublayerKDA
	stepShortConv   = program.SublayerShortConv
	stepMamba       = program.SublayerMamba
	stepMLA         = program.SublayerMLA
	stepGemma4MoE   = program.SublayerGemma4MoE
	stepMoE         = program.SublayerMoE
	stepNonGatedFFN = program.SublayerNonGatedFFN
	stepDenseFFN    = program.SublayerDenseFFN
	stepPLE         = program.SublayerPLE
	stepLayerScale  = program.SublayerLayerScale
	stepLoopNorm    = program.SublayerLoopNorm
	stepInkling2    = program.SublayerInkling2
	stepQwen4       = program.SublayerQwen4
)

// layerStepsOf and checkStepClaims are program.SublayersOf and program.CheckSublayerClaims, whose declines name Metal.
func layerStepsOf(ops []program.Op) ([]stepSpan, error) { return program.SublayersOf(ops, "Metal") }

func checkStepClaims(ops []program.Op, spans []stepSpan) error {
	return program.CheckSublayerClaims(ops, spans)
}

// buildLayerSteps sets every layer's steps from p, and declines when a layer has an operation or parameter outside Metal's table
// (program.Metal), its operations match no step, a step consumes an operation its block does not emit, the steps differ from
// the blocks the layer's build loaded (its mixer, FFN form, PLE and layer scale), or the q4k lane would run a step its FFN does
// not cover. A layer scale step on a layer whose scalar is 1 or absent stays: its block then emits nothing.
func (r *resident) buildLayerSteps(p *program.Program) error {
	if len(p.Layers) != len(r.layers) {
		return fmt.Errorf("the program has %d layers and the resident %d", len(p.Layers), len(r.layers))
	}
	for l, ops := range p.Layers {
		err := program.Metal.CheckLayer(ops)
		var lw program.LayerWalk
		if err == nil {
			lw, err = program.DecodeLayerWalk(ops, "Metal")
		}
		if err != nil {
			return fmt.Errorf("layer %d: %w", l, err)
		}
		spans := lw.Spans
		L := &r.layers[l]
		steps, stepOps := make([]layerStep, len(spans)), make([][]program.Op, len(spans))
		for i, s := range spans {
			steps[i], stepOps[i] = s.Kind, ops[s.From:s.To]
			if err := r.checkMixerWalk(L, s.Kind, stepOps[i]); err != nil {
				return fmt.Errorf("layer %d: %w", l, err)
			}
			if err := r.checkFFNWalk(L, s, stepOps[i]); err != nil {
				return fmt.Errorf("layer %d: %w", l, err)
			}
			if err := r.checkInkling2Walk(l, L, s.Kind, stepOps[i]); err != nil {
				return fmt.Errorf("layer %d: %w", l, err)
			}
			if err := r.checkQwen4Walk(l, L, s.Kind, stepOps[i]); err != nil {
				return fmt.Errorf("layer %d: %w", l, err)
			}
		}
		if want := r.loadedSteps(L); !slices.Equal(steps, want) {
			return fmt.Errorf("layer %d: the program's steps are %v and the layer's build loaded %v", l, steps, want)
		}
		if r.q4kLane && (!slices.Equal(steps, []layerStep{stepAttention, stepDenseFFN}) || spans[0].Parallel) {
			return fmt.Errorf("layer %d: the q4k lane runs a sequential attention and dense FFN step only, and the layer's steps are %v (a parallel block: %v)",
				l, steps, spans[0].Parallel)
		}
		L.steps, L.stepOps, L.walk = steps, stepOps, lw
	}
	return nil
}

// loadedSteps is the steps layer L's build loaded the weights for, in the order the layer body runs them.
func (r *resident) loadedSteps(L *residLayer) []layerStep {
	if L.ink != nil {
		return []layerStep{stepInkling2}
	}
	if L.q4 != nil {
		return []layerStep{stepQwen4}
	}
	var s []layerStep
	switch {
	case L.delta != nil:
		s = append(s, stepDeltaNet)
	case L.kda != nil:
		s = append(s, stepKDA)
	case L.sconv != nil:
		s = append(s, stepShortConv)
	case L.mamba != nil:
		s = append(s, stepMamba)
	case L.mla != nil:
		s = append(s, stepMLA)
	case L.geom != nil:
		s = append(s, stepAttention)
	}
	if !L.ffn {
		return s
	}
	switch {
	case L.g4moe != nil:
		s = append(s, stepGemma4MoE)
	case L.moe != nil:
		s = append(s, stepMoE)
	case r.nonGatedMLP:
		s = append(s, stepNonGatedFFN)
	default:
		s = append(s, stepDenseFFN)
	}
	if L.pleGW != (Buffer{}) {
		s = append(s, stepPLE)
	}
	if L.layerScaleRead {
		s = append(s, stepLayerScale)
	}
	if L.loopNorm {
		s = append(s, stepLoopNorm)
	}
	return s
}

// prefillBlocks is the steps Metal's batched prefill has a block for (resident.prefillLastImgSrc).
var prefillBlocks = []layerStep{stepAttention, stepDeltaNet, stepMamba, stepMoE, stepDenseFFN, stepNonGatedFFN, stepPLE, stepLayerScale, stepLoopNorm}

// prefillStepsDecline is why the batched prefill cannot run p, or "": a layer whose operations match no step, or a step the
// pass has no block for (MLA's latent attention, Gemma 4's MoE block), named with its layer.
func prefillStepsDecline(p *program.Program) string {
	for l, ops := range p.Layers {
		spans, err := layerStepsOf(ops)
		if err != nil {
			return fmt.Sprintf("layer %d: %v", l, err)
		}
		for _, s := range spans {
			if !slices.Contains(prefillBlocks, s.Kind) {
				return fmt.Sprintf("layer %d: the batched prefill has no block for the %v step", l, s.Kind)
			}
		}
	}
	return ""
}
