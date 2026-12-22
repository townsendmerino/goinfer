package paging

import (
	"github.com/townsendmerino/aikit/v2/gguf"
	"github.com/townsendmerino/aikit/v2/mmap"
)

// DropGGUFTensorPages drops this process's resident pages of every tensor in g stored in a block format g's raw accessors
// return (Q4_K, Q5_K, Q6_K, Q8_0 and the low-bit kinds), the page-aligned interior of each, and returns the bytes advised.
// A GPU resident build calls it once the device holds the weights that alias g, so the host keeps no faulted-in copy of
// what it uploaded. Nil-safe.
//
// The mapping stays open and valid: a later read of a dropped page re-faults the same bytes. It advises MADV_DONTNEED only,
// never POSIX_FADV_DONTNEED (unlike GGUFFile.ReleaseTensors), so the page cache stays warm for that read and for a reload of
// the file. The raw accessors return slices of the mapping, never a heap copy, so the advice cannot reach anonymous memory;
// other tensors (f32 norms, f16) were converted and released by the weight build. A no-op off Linux (mmap.Advise), and on
// the heap-read file of a platform without mmap.
func DropGGUFTensorPages(g *gguf.GGUFFile) int64 {
	if g == nil {
		return 0
	}
	var n int64
	for _, name := range g.Names() {
		if span := mmap.PageAlignedInterior(GGUFTensorRaw(g, name)); len(span) > 0 {
			_ = mmap.Advise(span, false) //nolint:errcheck // advisory: a failed madvise leaves the pages resident, nothing worse
			n += int64(len(span))
		}
	}
	return n
}

// GGUFTensorRaw is name's stored blocks as a slice of g's mapping when its type has a raw accessor, else nil.
func GGUFTensorRaw(g *gguf.GGUFFile, name string) []byte {
	for _, get := range []func(string) ([]int, []byte, bool, error){g.Q4KRaw, g.Q5KRaw, g.Q6KRaw, g.Q8_0Raw} {
		if _, raw, ok, err := get(name); err == nil && ok {
			return raw
		}
	}
	if _, _, raw, ok, err := g.LowBitRaw(name); err == nil && ok {
		return raw
	}
	return nil
}
