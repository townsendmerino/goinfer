package cpuengine

import "context"

// Qwen35BatchN reports whether the batched walker runs a DeltaNet + gated-attention hybrid program over K embedded rows
// without m-RoPE positions (for PromptHidden and prefix sharing).
func (m *Engine) Qwen35BatchN(K int, cache *Cache) bool {
	return cache.MRopePos == nil && m.Qwen35BatchNAnyPos(K, cache)
}

// Qwen35BatchNAnyPos is Qwen35BatchN without its m-RoPE exclusion, derived from Program.HybridBatchEligible so families
// outside the pre-norm DeltaNet/GatedAttn operation set decline automatically without a family list.
func (m *Engine) Qwen35BatchNAnyPos(K int, cache *Cache) bool {
	return K > 1 && m.LayerPager == nil && cache.CaptureLayers == nil && cache.TreeMask == nil &&
		!cache.LocalAny && m.W.Embed.Rows() != 0 && m.Program().HybridBatchEligible()
}

// WalkBatchExact runs K embedded rows h [K*HiddenDim] through m.Program() on WalkBatch with exact attention, advancing
// cache by K and returning the post-final-norm hidden states [K*HiddenDim].
func (m *Engine) WalkBatchExact(reqCtx context.Context, h []float32, cache *Cache) ([]float32, error) {
	return m.WalkBatch(reqCtx, m.Program(), h, cache, false, len(h)/m.W.Arch.HiddenDim, nil, nil)
}
