package memprice

import (
	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

const (
	// MetalPrefillScratchMax is the most row-sized scratch one pass of a Metal prompt may allocate; a longer prompt runs in blocks.
	MetalPrefillScratchMax = 512 << 20
	// MetalPrefillRowsMin is the shortest block, for a model whose rows are so wide that fewer would fit the budget.
	MetalPrefillRowsMin = 256
)

// MetalPrefillDenseBytes is the scratch one batched Metal pass over rows rows takes for dense layers: the half residual, norm,
// q|k|v, attention-output and feed-forward buffers and the row positions. ffn is the feed-forward floats a row takes. The build
// sizes a pass with it and the fit guard prices one with it.
func MetalPrefillDenseBytes(rows, hidden, qkvDim, qDim, ffn int) int64 {
	mp := int64((rows + 7) / 8 * 8)
	return 2*mp*(2*int64(hidden)+int64(qkvDim)+int64(qDim)+int64(ffn)) + 4*mp
}

// MetalPrefillBlock is the most rows, a multiple of 64 and never under MetalPrefillRowsMin, whose scratch (bytes) fits budget; 0
// when a row takes none. A row's price is not the same at every length, so it is estimated on a long pass and stepped from there.
func MetalPrefillBlock(budget int64, bytes func(rows int) int64) int {
	const probe = 4096
	per := bytes(probe) / probe
	if per <= 0 {
		return 0
	}
	b := max(int(budget/per)/64*64, MetalPrefillRowsMin)
	for bytes(b+64) <= budget {
		b += 64
	}
	for b > MetalPrefillRowsMin && bytes(b) > budget {
		b -= 64
	}
	return b
}

// MetalQ4KPromptBytes is the scratch the longest prompt of a ctx-position context takes on Metal's q4k lane, whose gate|up is never
// fused with SwiGLU: one pass over the context, or over a whole block of a longer one. The build may run shorter blocks when memory
// is short (prefillBlockBudget), so this is never less than it takes.
func MetalQ4KPromptBytes(a *darch.Architecture, ctx int) int64 {
	if ctx <= 0 {
		return 0
	}
	var qkv, q, ffn int
	for l := range a.NumLayers {
		hd := a.HeadDimAt(l)
		q = max(q, a.NumHeads*hd)
		qkv = max(qkv, a.NumHeads*hd+2*a.KVHeadsAt(l)*hd)
		ffn = max(ffn, a.FFNAt(l))
	}
	bytes := func(rows int) int64 { return MetalPrefillDenseBytes(rows, a.HiddenDim, qkv, q, 3*ffn) }
	return bytes(min(ctx, MetalPrefillBlock(MetalPrefillScratchMax, bytes)))
}
