package arch

import (
	"fmt"
	"os"
	"syscall"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
)

// vmInheritNone is mach/vm_inherit.h's VM_INHERIT_NONE: the region is absent from a fork()ed child.
const vmInheritNone = 2

// MapEmbed moves an int8 embedding table into an anonymous mapping of its own and returns the mapping, whole pages with the codes
// at its start, so Metal can bind the table the host reads instead of holding a second one. The values are unchanged. ok is false,
// and w as it was, for a table of another kind or when the mapping cannot be made.
//
// Only for a build that has w to itself: it replaces w.Embed. The codes are valid until UnmapEmbed, which must come after every
// buffer over them is released. It is not Go heap because a fork copies, whole, a private region Metal has wired a page of, and
// the heap's region is the whole heap; a child leaves this mapping out (docs/measurements/m26-alias-fork-collapse-2026-09-24.md).
func (w *Weights) MapEmbed() (pages []byte, ok bool, err error) {
	if w.embedMap != nil {
		return w.embedMap, true, nil
	}
	q8, scales, w8a8, ok := w.Embed.Int8()
	if !ok || len(q8) == 0 {
		return nil, false, nil
	}
	page := os.Getpagesize()
	pages, err = syscall.Mmap(-1, 0, (len(q8)+page-1)&^(page-1), syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		return nil, false, fmt.Errorf("mapping the embedding table: %w", err)
	}
	if _, _, e := syscall.Syscall(syscall.SYS_MINHERIT, uintptr(unsafe.Pointer(&pages[0])), uintptr(len(pages)), vmInheritNone); e != 0 {
		_ = syscall.Munmap(pages)
		return nil, false, fmt.Errorf("leaving the embedding table out of a fork: %w", e)
	}
	codes := unsafe.Slice((*int8)(unsafe.Pointer(&pages[0])), len(q8))
	copy(codes, q8)
	w.Embed = linalg.WrapInt8(codes, scales, w.Embed.Rows(), w.Embed.Cols(), w8a8)
	w.embedMap = pages
	return pages, true, nil
}

func unmapPages(b []byte) { _ = syscall.Munmap(b) }
