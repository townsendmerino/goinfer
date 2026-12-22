//go:build darwin && arm64

package cpuengine

import (
	"sync"

	"golang.org/x/sys/unix"
)

// decodeMatmulWorkers returns the physical performance-core count (perflevel0) on heterogeneous Apple Silicon so
// single-token decode matmuls avoid scheduling column shards onto slower efficiency cores. Returns 0 when unavailable.
var decodeMatmulWorkers = sync.OnceValue(func() int {
	n, err := unix.SysctlUint32("hw.perflevel0.physicalcpu")
	if err != nil || n == 0 {
		return 0
	}
	return int(n)
})
