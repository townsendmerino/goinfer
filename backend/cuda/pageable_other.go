//go:build cuda && !linux

package cuda

import (
	"errors"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
)

// pageableStackSources is the Linux file mapping that holds packed experts outside RAM. Elsewhere it is always an error, which the load reports.
func pageableStackSources(string, int, int) (*gpu.MappedHostBuffer, *gpu.MappedHostBuffer, error) {
	return nil, nil, errors.New("a file mapping for the packed experts is supported on Linux only")
}

// sealPageable has nothing to seal: pageableStackSources makes no mapping here.
func sealPageable(...[]byte) {}
