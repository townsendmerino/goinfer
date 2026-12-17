//go:build cuda

package cuda

import (
	"os"
	"sync/atomic"
	"unsafe"
)

// giwReads is where the expert-cache fill reads a planned stack's int4 bytes from: the .giw file the model mapped, with
// pread, rather than the mapping. The fill touches each byte once, so a read keeps no mapped page of the bundle that the
// kernel could evict and the fill then refault, a wait Linux counts as memory pressure
// (docs/measurements/pt21-pressure-guard-26b-load-2026-12-16/README.md).
type giwReads struct {
	// readAt reads the bytes of the file behind src, a slice of the model's mapping, into dst (len(dst) == len(src)), and
	// reports whether it did. Nil: the fill reads the mapping.
	readAt func(dst, src []byte) bool
	// readBytes counts the bytes read that way, and mapped the members read from the mapping because readAt declined.
	readBytes, mapped atomic.Int64
}

// openGIWReads points r's expert-cache fill at the .giw file m mapped, when there is one, and returns what closes it once
// the build is done.
func (r *cudaResident) openGIWReads(m residentModel) (closeFn func()) {
	path := m.GiwPath()
	if path == "" || !r.cacheExperts {
		return func() {}
	}
	f, err := os.Open(path)
	if err != nil {
		return func() {}
	}
	r.giw.readAt = func(dst, src []byte) bool {
		off, in := m.MmapByteOffset(src)
		if !in {
			return false
		}
		n, err := f.ReadAt(dst, off)
		return err == nil && n == len(dst)
	}
	return func() {
		r.giw.readAt = nil
		_ = f.Close()
	}
}

// packScratch is one fill worker's staging buffers for a member read from the file.
type packScratch struct {
	q4  []byte
	s16 []uint16
}

// stage returns q4 and s16, a member's nibbles and scales as its weight holds them, read from the file into sc when readAt
// can, or as they are.
func (g *giwReads) stage(sc *packScratch, q4 []byte, s16 []uint16) ([]byte, []uint16) {
	if g.readAt == nil {
		return q4, s16
	}
	if cap(sc.q4) < len(q4) {
		sc.q4 = make([]byte, len(q4))
	}
	if cap(sc.s16) < len(s16) {
		sc.s16 = make([]uint16, len(s16))
	}
	dq, ds := sc.q4[:len(q4)], sc.s16[:len(s16)]
	if !g.readAt(dq, q4) || (len(s16) > 0 && !g.readAt(unsafe.Slice((*byte)(unsafe.Pointer(&ds[0])), 2*len(ds)), u16bytes(s16))) {
		g.mapped.Add(1)
		return q4, s16
	}
	g.readBytes.Add(int64(len(q4) + 2*len(s16)))
	return dq, ds
}
