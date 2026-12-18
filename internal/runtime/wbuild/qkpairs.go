package wbuild

import (
	"fmt"
)

// keepQKPairs decides whether this build leaves the q/k projections in the order the file stores them, rotary pairs in
// adjacent rows, so that wrapGGUFRows can slice the mapping instead of copying them. It then sets the model to rotate adjacent
// pairs (Architecture.QKPairs). The two orders compute the same attention scores: the CPU kernels sum a score's products in
// float64, where the order of the terms shows only below what float32 keeps.
//
// Only a CPU load qualifies. The GPU backends sum in float32 and bind their fused kernels to the half-split order; they
// load with needCanonical set. It is all layers or none, since the rotation is the architecture's.
func (b *ggufBuild) keepQKPairs() bool {
	a := b.arch
	if b.quant != QuantQ4K && !b.h.NativeDense || !b.h.AliasGGUF || b.sink != nil || b.needCanonical || !GGUFQKPermuted(a.Name) ||
		a.RoPEInterleave || a.MLA != nil || a.QKNorm || len(a.MRopeSection) > 0 {
		return false
	}
	native56 := q4kNative56(&b.h, b.needCanonical, b.sink)
	for l := range a.NumLayers {
		if n := len(a.RoPEInvFreq(l)); n != 0 && 2*n != b.hd {
			return false // part of the head is not rotated, and the two orders place that part differently
		}
		for _, t := range []string{"attn_q", "attn_k"} {
			if !b.storedKQuant(fmt.Sprintf("blk.%d.%s.weight", l, t), native56) {
				return false
			}
		}
	}
	a.RoPEInterleave, a.QKPairs = true, true
	return true
}

// storedKQuant reports whether nativeDenseMat or q4kMat keeps the tensor name as the file's blocks.
func (b *ggufBuild) storedKQuant(name string, native56 bool) bool {
	if b.scales.has(name) {
		return false
	}
	if b.h.NativeDense {
		if _, _, _, _, ok, err := lowBitRows(b.g, name); err != nil || ok {
			return err == nil
		}
	}
	if b.quant != QuantQ4K {
		return false
	}
	if _, _, ok, err := b.g.Q4KRaw(name); err != nil || ok {
		return err == nil
	}
	if !native56 {
		return false
	}
	if _, _, ok, err := b.g.Q5KRaw(name); err != nil || ok {
		return err == nil
	}
	_, _, ok, err := b.g.Q6KRaw(name)
	return err == nil && ok
}
