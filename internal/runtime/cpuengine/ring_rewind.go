package cpuengine

import "github.com/townsendmerino/goinfer/internal/runtime/kvmgr"

// ringRewind keeps the rows a wrapped ring overwrites that a later turn needs to resume at position floor: positions
// [base(w), floor), at most w-1 of them however long the reply is. Rows are added in position order as the ring
// displaces them, so n rows held are [base(w), base(w)+n), and the memory grows only as a sequence passes its window.
type ringRewind struct {
	floor int // the position a later turn may resume at; 0 keeps nothing
	n     int

	k, v     []float32
	kh, vh   []uint16
	kq, vq   []int8
	ksc, vsc []float32
}

// base is the first position a query at floor attends to.
func (rw *ringRewind) base(w int) int { return kvmgr.WindowNeedStart(rw.floor, w) }

// next is the position of the next displaced row to keep.
func (rw *ringRewind) next(w int) int { return rw.base(w) + rw.n }

// appendKept appends row to dst, growing by a quarter up to maxRows rows, the most this floor can ever keep.
func appendKept[T any](dst, row []T, maxRows int) []T {
	if need := len(dst) + len(row); need > cap(dst) && len(row) > 0 {
		grown := make([]T, len(dst), max(need, min(need+max(need/4, 64*len(row)), maxRows*len(row))))
		copy(grown, dst)
		dst = grown
	}
	return append(dst, row...)
}

// SetRewind makes position floor one the ring can be truncated back to exactly, whatever is written after it; floor <= 0
// keeps nothing and frees what was kept. It reports false, keeping nothing, when a row floor needs is already gone.
func (r *Ring) SetRewind(floor int) bool {
	if floor <= 0 {
		r.rewind = ringRewind{}
		return true
	}
	rw := &r.rewind
	rw.floor, rw.n = floor, 0
	if r.Count-r.W > rw.base(r.W) {
		r.rewind = ringRewind{}
		return false
	}
	rw.k, rw.v, rw.kh, rw.vh = rw.k[:0], rw.v[:0], rw.kh[:0], rw.vh[:0]
	rw.kq, rw.vq, rw.ksc, rw.vsc = rw.kq[:0], rw.vq[:0], rw.ksc[:0], rw.vsc[:0]
	return true
}

// keepDisplaced keeps the rows that moving the ring's end to count displaces, before they are overwritten. newK and newV
// are the incoming f32 rows from position from on, for a batch longer than the window, whose own first rows never reach
// the ring; nil when every displaced row is resident.
func (r *Ring) keepDisplaced(count, from int, newK, newV []float32) {
	rw := &r.rewind
	if rw.floor == 0 {
		return
	}
	maxRows, st := rw.floor-rw.base(r.W), r.Stride
	for p := rw.next(r.W); p < min(rw.floor, count-r.W); p++ {
		slot := p % r.W
		o := slot * st
		switch {
		case r.Quant == KVQF16:
			rw.kh = appendKept(rw.kh, r.KH[o:o+st], maxRows)
			rw.vh = appendKept(rw.vh, r.VH[o:o+st], maxRows)
		case r.Quant == KVI8:
			nKV := st / r.HeadDim
			so := slot * nKV
			rw.kq = appendKept(rw.kq, r.KQ[o:o+st], maxRows)
			rw.vq = appendKept(rw.vq, r.VQ[o:o+st], maxRows)
			rw.ksc = appendKept(rw.ksc, r.KSC[so:so+nKV], maxRows)
			rw.vsc = appendKept(rw.vsc, r.VSC[so:so+nKV], maxRows)
		case newK != nil && p >= from:
			i := (p - from) * st
			rw.k = appendKept(rw.k, newK[i:i+st], maxRows)
			rw.v = appendKept(rw.v, newV[i:i+st], maxRows)
		default:
			rw.k = appendKept(rw.k, r.K[o:o+st], maxRows)
			rw.v = appendKept(rw.v, r.V[o:o+st], maxRows)
		}
		rw.n++
	}
}

// RewindExact reports whether Truncate(p) would be exact: every position of p's window is in the ring or kept.
func (r *Ring) RewindExact(p int) bool {
	if kvmgr.RingTruncateExact(r.Count, r.W, p) {
		return true
	}
	rw := &r.rewind
	return p > 0 && rw.n > 0 && kvmgr.WindowNeedStart(p, r.W) >= rw.base(r.W) && min(p, r.Count-r.W) <= rw.next(r.W)
}

// restoreKept puts the kept rows of p's window back in their slots, for a truncation to p, and drops them from the kept set.
func (r *Ring) restoreKept(p int) {
	rw := &r.rewind
	if rw.n == 0 {
		return
	}
	base, st := rw.base(r.W), r.Stride
	keep := max(0, min(rw.n, p-r.W-base)) // rows p's ring does not hold either
	mirrored := r.Mirrored()
	for i := keep; i < rw.n && base+i < p; i++ {
		slot := (base + i) % r.W
		s, d := i*st, slot*st
		switch r.Quant {
		case KVQF16:
			copy(r.KH[d:d+st], rw.kh[s:s+st])
			copy(r.VH[d:d+st], rw.vh[s:s+st])
		case KVI8:
			nKV := st / r.HeadDim
			ss, sd := i*nKV, slot*nKV
			copy(r.KQ[d:d+st], rw.kq[s:s+st])
			copy(r.VQ[d:d+st], rw.vq[s:s+st])
			copy(r.KSC[sd:sd+nKV], rw.ksc[ss:ss+nKV])
			copy(r.VSC[sd:sd+nKV], rw.vsc[ss:ss+nKV])
		default:
			copy(r.K[d:d+st], rw.k[s:s+st])
			copy(r.V[d:d+st], rw.v[s:s+st])
			if mirrored {
				m := d + r.W*st
				copy(r.K[m:m+st], rw.k[s:s+st])
				copy(r.V[m:m+st], rw.v[s:s+st])
			}
		}
	}
	rw.n = keep
	switch r.Quant {
	case KVQF16:
		rw.kh, rw.vh = rw.kh[:keep*st], rw.vh[:keep*st]
	case KVI8:
		nKV := st / r.HeadDim
		rw.kq, rw.vq, rw.ksc, rw.vsc = rw.kq[:keep*st], rw.vq[:keep*st], rw.ksc[:keep*nKV], rw.vsc[:keep*nKV]
	default:
		rw.k, rw.v = rw.k[:keep*st], rw.v[:keep*st]
	}
}

// RewindBytes is the memory the kept rows occupy.
func (r *Ring) RewindBytes() int64 {
	rw := &r.rewind
	return 4*int64(cap(rw.k)+cap(rw.v)+cap(rw.ksc)+cap(rw.vsc)) + 2*int64(cap(rw.kh)+cap(rw.vh)) + int64(cap(rw.kq)+cap(rw.vq))
}

// SetRewind makes position floor one every ring layer can be truncated back to exactly (Ring.SetRewind); floor <= 0, or a
// floor some layer cannot serve, keeps nothing on any layer. floor is at or past the rows held, before the turn that writes
// past it runs.
func (c *Cache) SetRewind(floor int) {
	ok := true
	for _, r := range c.Rings {
		if r != nil {
			ok = r.SetRewind(floor) && ok
		}
	}
	if !ok {
		c.SetRewind(0)
	}
}

// RewindFloor is the position SetRewind set, or 0.
func (c *Cache) RewindFloor() int {
	for _, r := range c.Rings {
		if r != nil {
			return r.rewind.floor
		}
	}
	return 0
}

// RingsRewindExact reports whether every ring layer can be truncated to p exactly.
func (c *Cache) RingsRewindExact(p int) bool {
	for _, r := range c.Rings {
		if r != nil && !r.RewindExact(p) {
			return false
		}
	}
	return true
}

// RewindBytes is the memory every ring layer's kept rows occupy.
func (c *Cache) RewindBytes() int64 {
	var n int64
	for _, r := range c.Rings {
		if r != nil {
			n += r.RewindBytes()
		}
	}
	return n
}
