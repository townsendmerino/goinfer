//go:build darwin

package metal

import "fmt"

// buildWeights uploads the layer's mixer, FFN and norms. A later visit of a looped decoder's physical layer (darch.Loop) takes
// its first visit's buffers instead, so the device holds one copy of a physical layer's weights, which is what the plan prices
// (memprice counts only the layers WeightLayerOf returns themselves for). Each visit keeps its own KV pool and uniforms.
func (b *residentBuild) buildWeights(lb *layerBuild) error {
	if phys := b.w.Arch.WeightLayerOf(lb.l); b.w.Arch.Loop != nil && phys != lb.l {
		if !lb.isAttn {
			// A recurrent mixer's layer struct also holds its state, which two visits must not share.
			return fmt.Errorf("metal: layer %d revisits layer %d, and a looped decoder's visits share weights for softmax attention only", lb.l, phys)
		}
		lb.L, lb.shared, lb.kEqV = b.r.layers[phys], true, lb.lv.VFromK()
		return nil
	}
	if err := b.buildMixer(lb); err != nil {
		return err
	}
	if err := b.buildFFN(lb); err != nil {
		return err
	}
	return b.buildNorms(lb)
}

// loopNormAfter reports whether a looped decoder runs FinalNorm on the residual after visit l: at the end of every loop but the last.
func (b *residentBuild) loopNormAfter(l int) bool {
	lp := b.w.Arch.Loop
	return lp != nil && !lp.SkipFinalNorm && (l+1)%lp.PhysLayers == 0 && l+1 < b.r.nL
}
