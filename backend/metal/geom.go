//go:build darwin

package metal

// attnGeom is one distinct per-layer attention geometry, shared by every layer that has it. Gemma 4's own-forward residency
// interleaves two attention shapes in one model (local: head_dim 256, kv_heads 8, full rotary; global: head_dim 512,
// kv_heads 2, partial rotary, K=V), so geometry cannot live model-level on *resident: it has no hd/nKV fields, so reading
// the wrong source is a compile error. On a uniform family every layer resolves to the same geometry and geomFor dedups by
// value, so the whole model shares one attnGeom. This mirrors the WebGPU bridge's value-keyed dedup (gpu/): one object per
// distinct {hd, nKV, half, kEqV}.
//
// nH (query heads) is deliberately NOT in the key: it is constant across a family's layers (Gemma 4 varies head_dim and
// kv_heads, not the query-head count), so it stays on *resident. A family with PER-LAYER query-head counts must move nH onto
// attnGeom and add it to the key. nHhd = nH*hd does vary with hd, so uNHhd is derived per geometry. kEqV is in the key
// because a K=V layer's V-store differs from a v_proj layer's at identical dims (V = v_norm(raw k), its own cache), so two
// such layers must not share a geom.
// History: docs/code-notes/metal.md#attnGeom.
type attnGeom struct {
	nH, hd, nKV, kvDim, half int  // grid-sizing scalars; kvDim = nKV*hd, half = rotaryDim/2 (rotated pairs/head)
	kEqV                     bool // attention_k_eq_v: V = v_norm(raw pre-RoPE k), no v_proj (Gemma 4 globals; 9c Step 3)

	// Kernel-arg uniform buffers (Metal passes geometry as MTLBuffers, not scalars). uNHhd (= nH*hd) serves both the qk-norm and
	// the o-proj/quant sites.
	uNH, uHd, uKvDim, uNKV, uNHhd, uHalf, uQtotal, uKtotal Buffer
}

// geomFor returns the attnGeom for {nH, hd, nKV, half, kEqV}, cached by value so repeated (uniform) geometries share a single
// object. The cache is caller-owned (a local in BuildResident). Its uniforms are decode's scratch: the decode list allocates them
// once for each distinct geometry (decodeShape.buffers).
func (r *resident) geomFor(cache map[[5]int]*attnGeom, nH, hd, nKV, half int, kEqV bool) *attnGeom {
	key := [5]int{nH, hd, nKV, half, b2i(kEqV)}
	if g := cache[key]; g != nil {
		return g
	}
	g := &attnGeom{nH: nH, hd: hd, nKV: nKV, kvDim: nKV * hd, half: half, kEqV: kEqV}
	cache[key] = g
	return g
}

func b2i(b bool) int {
	if b {
		return 1
	}
	return 0
}
