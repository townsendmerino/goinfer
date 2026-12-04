//go:build goinfer_testhooks

package cpuengine

// SetAttnWorkerCapForTest sets the head-parallel fan-out cap for the rest of the process. The process-wide attention pool is
// sized by the cap at its first use, so a caller sets it before any attention runs, and a sweep over caps runs one process
// per cap.
func SetAttnWorkerCapForTest(n int) {
	if n < 1 {
		n = 1
	}
	attnWorkerCap = n
	decodeAttnCapOverride.Store(int32(n))
	prefillAttnCapOverride.Store(int32(n))
}

// SetDecodeAttnWorkersForTest sets the decode head fan-out cap (decodeAttnWorkerCap) for the rest of the process, or restores the
// default with 0. It is read on every decode call, so one process can interleave settings between generations.
func SetDecodeAttnWorkersForTest(n int) { decodeAttnCapOverride.Store(int32(max(n, 0))) }
