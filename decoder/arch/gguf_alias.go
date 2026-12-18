package arch

import "unsafe"

// HasSharedGGUFMap reports whether Backing holds a darwin MAP_SHARED single-file .gguf mapping (distinct from a .giw
// bundle's serialized-weights sub-slice, where GGUFPath is empty).
func (w *Weights) HasSharedGGUFMap() bool {
	return w != nil && w.GGUFPath != "" && len(w.Backing) > 0
}

// GGUFByteOffset returns the byte offset of slice b within w's shared .gguf mapping (Backing), or ok=false when w has
// no shared GGUF mapping or b does not alias it. Pure pointer arithmetic; touches no page.
func (w *Weights) GGUFByteOffset(b []byte) (int64, bool) {
	if !w.HasSharedGGUFMap() || len(b) == 0 {
		return 0, false
	}
	base := uintptr(unsafe.Pointer(&w.Backing[0]))
	p := uintptr(unsafe.Pointer(&b[0]))
	if p < base || p+uintptr(len(b)) > base+uintptr(len(w.Backing)) {
		return 0, false
	}
	return int64(p - base), true
}

// GGUFAliasWindow returns the page-aligned window of w's shared .gguf mapping enclosing b for zero-copy Metal buffer
// binding (newBufferWithBytesNoCopy): base is the window's start pointer, n its page-multiple byte length, and off b's
// byte offset inside the window. ok=false when b does not alias w's shared GGUF mapping or pageSize is not a power of two.
func (w *Weights) GGUFAliasWindow(b []byte, pageSize int) (base unsafe.Pointer, n, off int, ok bool) {
	if pageSize <= 0 || pageSize&(pageSize-1) != 0 {
		return nil, 0, 0, false
	}
	o, in := w.GGUFByteOffset(b)
	if !in {
		return nil, 0, 0, false
	}
	mapBase := uintptr(unsafe.Pointer(&w.Backing[0]))
	if mapBase&uintptr(pageSize-1) != 0 {
		return nil, 0, 0, false
	}
	ps := int64(pageSize)
	lo := o &^ (ps - 1)
	hi := (o + int64(len(b)) + ps - 1) &^ (ps - 1)
	if limit := (int64(len(w.Backing)) + ps - 1) &^ (ps - 1); hi > limit {
		return nil, 0, 0, false
	}
	return unsafe.Add(unsafe.Pointer(&w.Backing[0]), lo), int(hi - lo), int(o - lo), true
}
