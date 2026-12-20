//go:build darwin

package metal

import (
	"fmt"
	"os"
	"slices"
	"syscall"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
)

// vmInheritNone is mach/vm_inherit.h's VM_INHERIT_NONE: the region is absent from a fork()ed child.
const vmInheritNone = 2

// mapInt8 moves w's int8 codes into an anonymous mapping of their own and returns it: whole pages with the codes at the start,
// which a no-copy buffer can bind, so the device and the host read one table. The values are unchanged. nil, with w as it was,
// for a matrix of another kind. unmapInt8 undoes it, after every buffer over the pages is released.
//
// It is not Go heap because a fork copies, whole, a private region Metal has wired a page of, and the heap's region is the whole
// heap; a child leaves this mapping out (docs/measurements/m26-alias-fork-collapse-2026-09-24.md).
func mapInt8(w *linalg.WeightMat) ([]byte, error) {
	q8, scales, w8a8, ok := w.Int8()
	if !ok || len(q8) == 0 {
		return nil, nil
	}
	page := os.Getpagesize()
	pages, err := syscall.Mmap(-1, 0, (len(q8)+page-1)&^(page-1), syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		return nil, fmt.Errorf("mapping an int8 table: %w", err)
	}
	if _, _, e := syscall.Syscall(syscall.SYS_MINHERIT, uintptr(unsafe.Pointer(&pages[0])), uintptr(len(pages)), vmInheritNone); e != 0 {
		_ = syscall.Munmap(pages)
		return nil, fmt.Errorf("leaving an int8 table out of a fork: %w", e)
	}
	codes := unsafe.Slice((*int8)(unsafe.Pointer(&pages[0])), len(q8))
	copy(codes, q8)
	*w = linalg.WrapInt8(codes, scales, w.Rows(), w.Cols(), w8a8)
	return pages, nil
}

// unmapInt8 puts w's codes back on the heap and releases mapInt8's pages, so w outlives the resident that shared it: a model whose
// resident closes may go on on the CPU. Nothing may be reading w: a resident closes only inside Load, before the model is handed
// out, or in Model.Close, once every call in flight has ended. The heap copy follows the release of the resident's own buffers;
// if even that cannot be had, the Go runtime ends the process, as for any other allocation.
func unmapInt8(w *linalg.WeightMat, pages []byte) {
	q8, scales, w8a8, _ := w.Int8()
	*w = linalg.WrapInt8(slices.Clone(q8), scales, w.Rows(), w.Cols(), w8a8)
	_ = syscall.Munmap(pages)
}
