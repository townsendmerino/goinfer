//go:build cuda

package gpudev

import "testing"

func TestTrimHostAllocator_idempotent(t *testing.T) {
	trimHostAllocator()
	trimHostAllocator()
}
