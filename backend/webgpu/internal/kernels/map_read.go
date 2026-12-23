//go:build gpu

package kernels

import (
	"fmt"
	"time"

	"github.com/oliverbestmann/webgpu/wgpu"
)

// mapRead is one requested read mapping of a staging buffer. Its callback runs on whichever goroutine's Poll collects the finished map, and a
// Context is polled by more than one: the generation on the resident, and the staged matmuls of one that lost the claim. So the caller's own
// Poll can return with the map collected elsewhere and the callback still to run; only wait says the mapping has settled.
type mapRead struct{ done chan wgpu.MapAsyncStatus }

// mapCallbackLimit bounds wait after the GPU's work is done, so a driver that drops a callback is an error and not a hang.
const mapCallbackLimit = 30 * time.Second

// requestMap asks to map the first size bytes of buf for reading. Poll the device (Context.wait) and then call wait before GetMappedRange.
func requestMap(buf *wgpu.Buffer, size uint64) (mapRead, error) {
	m := mapRead{done: make(chan wgpu.MapAsyncStatus, 1)} // buffered: the callback must not block the goroutine whose Poll runs it
	err := buf.TryMapAsync(wgpu.MapModeRead, 0, size, func(s wgpu.MapAsyncStatus) { m.done <- s })
	return m, err
}

// wait blocks until the callback has run and returns nil when the buffer is mapped. Call it once, after a blocking Poll that follows requestMap.
func (m mapRead) wait() error {
	var s wgpu.MapAsyncStatus
	select {
	case s = <-m.done:
	default:
		t := time.NewTimer(mapCallbackLimit)
		defer t.Stop()
		select {
		case s = <-m.done:
		case <-t.C:
			return fmt.Errorf("the map callback did not run within %v of the GPU's work ending", mapCallbackLimit)
		}
	}
	if s != wgpu.MapAsyncStatusSuccess {
		return fmt.Errorf("status %v", s)
	}
	return nil
}
