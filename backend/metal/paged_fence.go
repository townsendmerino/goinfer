//go:build darwin

package metal

import (
	"sync/atomic"
	"time"
)

// pagedFenceOn: a paged MoE layer's phase 1 ends with paged_fence and the host spins on its word instead of sleeping in
// waitUntilCompleted (docs/audit-metal-2026-09-30.md). OFF: aikit's probe saw the spin wake sooner on a one-word
// payload, but on Gemma 4 26B the fenced token measured slower than the sleep on both a busy spin and a 10 us nap. The likely cost
// is the system-scope fence publishing a whole decode layer's writes, which the probe's one word never priced; re-measure on
// Gemma 4 26B before turning it on (docs/code-notes/metal.md#pagedFenceOn). Kept, gated
// bit-exact and not stale (TestPagedFence_bitExactAndNotStale).
var pagedFenceOn = false

// pagedFenceCheckForTest makes every fenced boundary also wait for its command buffer and compare the mirrored ids with
// the router's own buffer, counting mismatches (pagedFence.stale): the stale-payload check a test asserts is zero.
var pagedFenceCheckForTest = false

// pagedFenceNap is how long the host sleeps between looks at the fence word (0: a busy spin).
var pagedFenceNap = 10 * time.Microsecond

// pagedFenceDefaultTimeout is how long wait spins before falling back to waitUntilCompleted.
const pagedFenceDefaultTimeout = 50 * time.Millisecond

// msl3_2 is MTLLanguageVersion3_2, the first MSL with the coherent(system) address qualifier.
const msl3_2 uint = (3 << 16) | 2

// pagedFence is one resident's fence: its pipeline, the id mirror (2k words: the route, and lever 3's guess), the word
// the host spins on, one sequence uniform per layer (rewritten only after that layer's previous fence was seen), and
// counters.
type pagedFence struct {
	p                    Pipeline
	mirror, word, uK     Buffer
	seq, has             []Buffer
	n                    uint32
	timeout              time.Duration // zero uses pagedFenceDefaultTimeout
	waits, fallbacks     int
	stale                int // pagedFenceCheckForTest: boundaries whose mirrored ids differed from the router's buffer
	spinNanos, waitNanos int64
}

// newPagedFence compiles paged_fence and declares its buffers into sc, which the decode list allocates; nil when the fence is off or
// this machine's compiler rejects MSL 3.2.
func newPagedFence(d *Device, nL, k int, sc *scratchList) *pagedFence {
	if !pagedFenceOn {
		return nil
	}
	lib, err := d.CompileLibrary(pagedFenceSrc, msl3_2)
	if err != nil {
		return nil
	}
	arch := d.OpenLibraryArchive(pagedFenceSrc, msl3_2, false)
	defer arch.Close()
	p, err := d.NewComputePipelineCached(lib, "paged_fence", arch)
	if err != nil {
		return nil
	}
	_ = arch.Flush()
	f := &pagedFence{p: p, seq: make([]Buffer, nL), has: make([]Buffer, 2), timeout: pagedFenceDefaultTimeout}
	sc.u32s(&f.mirror, make([]uint32, 2*k))
	sc.u32s(&f.word, make([]uint32, 1))
	sc.u32(&f.uK, uint32(k))
	for l := range f.seq {
		sc.u32(&f.seq[l], 0)
	}
	sc.u32(&f.has[0], 0)
	sc.u32(&f.has[1], 1)
	return f
}

// encode appends the fence for layer l's phase 1: the route idx and, when idx2 is set, lever 3's guess, mirrored; it
// returns the sequence number the host waits for.
func (f *pagedFence) encode(e *Encoder, l int, idx, idx2 Buffer) uint32 {
	f.n++
	f.seq[l].SetU32(f.n)
	has := f.has[1]
	if idx2 == (Buffer{}) {
		idx2, has = idx, f.has[0]
	}
	e.Dispatch(f.p, 1, 1, idx, idx2, f.mirror, f.word, f.uK, f.seq[l], has)
	return f.n
}

// wait spins until the fence word reads seq. If it has not after f.timeout (or pagedFenceDefaultTimeout when zero), it
// waits for the command buffer instead (a fallback, counted) and reports that the buffer is complete.
func (f *pagedFence) wait(e *Encoder, seq uint32) (completed bool) {
	w := f.word.U32s()
	limit := f.timeout
	if limit <= 0 {
		limit = pagedFenceDefaultTimeout
	}
	st := time.Now()
	for spins := 0; atomic.LoadUint32(&w[0]) != seq; spins++ {
		if pagedFenceNap > 0 {
			time.Sleep(pagedFenceNap)
		}
		if (pagedFenceNap > 0 || spins&1023 == 1023) && time.Since(st) > limit {
			f.fallbacks++
			e.WaitDone()
			f.waitNanos += time.Since(st).Nanoseconds()
			return true
		}
	}
	f.waits++
	f.spinNanos += time.Since(st).Nanoseconds()
	return false
}

// ids reads k mirrored ids, the route (second false) or the guess (true).
func (f *pagedFence) ids(k int, second bool) []int {
	m := f.mirror.U32s()
	off := 0
	if second {
		off = k
	}
	out := make([]int, k)
	for j := range out {
		out[j] = int(atomic.LoadUint32(&m[off+j]))
	}
	return out
}

func u32sToInts(u []uint32) []int {
	out := make([]int, len(u))
	for i, v := range u {
		out[i] = int(v)
	}
	return out
}
