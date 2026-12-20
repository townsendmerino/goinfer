package cpuengine

import (
	"slices"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// swapKeyOrder rewrites every stored key in the other rotary order (darch.SwapQKOrder): half-split to adjacent pairs when
// toPairs, and back otherwise. Values have no such order. It moves elements inside a head only, so an int8 head's scale
// still holds.
func (c *Cache) swapKeyOrder(toPairs bool) {
	for l := range c.NumLayers {
		if r := c.Rings[l]; r != nil {
			swapKeyRows(r.K, r.Stride, r.Stride, c.HeadDim, toPairs)
			swapKeyRows(r.KH, r.Stride, r.Stride, c.HeadDim, toPairs)
			swapKeyRows(r.KQ, r.Stride, r.Stride, c.HeadDim, toPairs)
			continue
		}
		switch c.Quant {
		case KVQF16:
			swapKeyRows(c.KeysH[l], c.KVDim, c.Stride[l], c.HeadDim, toPairs)
		case KVI8:
			swapKeyRows(c.KeysQ[l], c.KVDim, c.Stride[l], c.HeadDim, toPairs)
		default:
			swapKeyRows(c.KeysBuf[l], c.KVDim, c.Stride[l], c.HeadDim, toPairs)
		}
	}
}

// WithKeyOrder is c, whose stored keys are in adjacent-pair order when from and half-split otherwise, with them in order
// to: c itself when the two agree, else a copy with keys of its own that shares everything else.
func (c *Cache) WithKeyOrder(from, to bool) *Cache {
	if from == to {
		return c
	}
	out := *c
	out.KeysBuf, out.KeysH, out.KeysQ = cloneRows(c.KeysBuf), cloneRows(c.KeysH), cloneRows(c.KeysQ)
	out.Rings = slices.Clone(c.Rings)
	for i, r := range out.Rings {
		if r != nil {
			own := *r
			own.rewind = ringRewind{} // its rows are in c's key order
			own.K, own.KH, own.KQ = slices.Clone(r.K), slices.Clone(r.KH), slices.Clone(r.KQ)
			out.Rings[i] = &own
		}
	}
	out.swapKeyOrder(to)
	return &out
}

func cloneRows[T any](layers [][]T) [][]T {
	out := make([][]T, len(layers))
	for i, l := range layers {
		out[i] = slices.Clone(l)
	}
	return out
}

// swapKeyRows swaps the order of each row of width elements in rows, which start stride apart.
func swapKeyRows[T any](rows []T, width, stride, hd int, toPairs bool) {
	if stride == 0 {
		return
	}
	old := make([]T, width)
	for o := 0; o+width <= len(rows); o += stride {
		copy(old, rows[o:o+width])
		darch.SwapQKOrder(rows[o:o+width], old, 1, hd, toPairs)
	}
}
