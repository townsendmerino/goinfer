//go:build cuda && linux

package gpudev

import (
	"sync"

	"github.com/ebitengine/purego"
)

var (
	mallocTrimOnce sync.Once
	mallocTrimFn   func(uintptr) int32
)

// trimHostAllocator returns freed C heap pages across every glibc per-thread malloc arena
// to the kernel after a CUDA context closes: libcuda's PTX JIT allocates tens of MiB on the
// context's pinned OS thread, and glibc retains those freed pages per thread arena unless trimmed.
// On non-glibc Linux (where malloc_trim is absent) Dlsym fails cleanly and this is a no-op.
func trimHostAllocator() {
	mallocTrimOnce.Do(func() {
		lib, err := purego.Dlopen("libc.so.6", purego.RTLD_NOW|purego.RTLD_LOCAL)
		if err != nil || lib == 0 {
			return
		}
		sym, err := purego.Dlsym(lib, "malloc_trim")
		if err != nil || sym == 0 {
			return
		}
		purego.RegisterFunc(&mallocTrimFn, sym)
	})
	if mallocTrimFn != nil {
		mallocTrimFn(0)
	}
}
