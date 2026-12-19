package arch

import (
	"fmt"

	"github.com/townsendmerino/aikit/v2/linalg"
)

// SwapQKOrder copies src, rows of width elements grouped by head (hd rows a head), into dst in the other rotary order:
// from half-split (dims d and d+hd/2 rotate together) to adjacent pairs (dims 2d and 2d+1) when toPairs, and back
// otherwise. dst and src must not overlap.
func SwapQKOrder[T any](dst, src []T, width, hd int, toPairs bool) {
	half := hd / 2
	for r := range len(src) / width {
		h, i := r/hd, r%hd
		split, pair := h*hd+i, h*hd+2*(i%half)+i/half
		if toPairs {
			copy(dst[pair*width:(pair+1)*width], src[split*width:(split+1)*width])
		} else {
			copy(dst[split*width:(split+1)*width], src[pair*width:(pair+1)*width])
		}
	}
}

// HalfSplitQK is w with its q/k projections and biases in half-split order: w itself unless Arch.QKPairs is set, else a copy
// that shares every other tensor. Whatever leaves the process in a load-independent form is written from it.
func (w *Weights) HalfSplitQK() (*Weights, error) {
	if w.Arch == nil || !w.Arch.QKPairs {
		return w, nil
	}
	out, a := *w, *w.Arch
	a.QKPairs, a.RoPEInterleave = false, false
	out.Arch = &a
	out.Layers = append([]LayerWeights(nil), w.Layers...)
	for i := range out.Layers {
		l := &out.Layers[i]
		for _, m := range []*linalg.WeightMat{&l.QProj, &l.KProj} {
			s, err := halfSplitRows(m, a.HeadDim)
			if err != nil {
				return nil, fmt.Errorf("decoder: layer %d q/k: %w", i, err)
			}
			*m = s
		}
		for _, b := range []*[]float32{&l.QBias, &l.KBias} {
			if len(*b) > 0 {
				s := make([]float32, len(*b))
				SwapQKOrder(s, *b, 1, a.HeadDim, false)
				*b = s
			}
		}
	}
	return &out, nil
}

// halfSplitRows is the K-quant, Q8_0 or int8 matrix m with its rows in half-split order.
func halfSplitRows(m *linalg.WeightMat, hd int) (linalg.WeightMat, error) {
	if q8, scales, w8a8, ok := m.Int8(); ok {
		q, s := make([]int8, len(q8)), make([]float32, len(scales))
		SwapQKOrder(q, q8, m.Cols(), hd, false)
		SwapQKOrder(s, scales, 1, hd, false)
		return linalg.WrapInt8(q, s, m.Rows(), m.Cols(), w8a8), nil
	}
	raw, ok := m.Q4K()
	wrap := linalg.WrapQ4K
	if !ok {
		raw, ok = m.Q5K()
		wrap = linalg.WrapQ5K
	}
	if !ok {
		raw, ok = m.Q6K()
		wrap = linalg.WrapQ6K
	}
	if !ok {
		raw, ok = m.Q8_0()
		wrap = linalg.WrapQ8_0
	}
	if !ok {
		return linalg.WeightMat{}, fmt.Errorf("pair-ordered rows of kind %s", m.Kind())
	}
	buf := make([]byte, len(raw))
	SwapQKOrder(buf, raw, len(raw)/m.Rows(), hd, false)
	return wrap(buf, m.Rows(), m.Cols())
}
