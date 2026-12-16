//go:build darwin

package probe

import (
	"os"

	"golang.org/x/sys/unix"
)

func readPressure() (PressureSample, bool) {
	var s PressureSample
	var anyOK bool
	if lvl, err := unix.SysctlUint32("kern.memorystatus_vm_pressure_level"); err == nil {
		s.Level = darwinPressureLevel(lvl)
		if s.Level != PressureUnknown {
			anyOK = true
		}
	}
	if inB, outB, ok := swapIOBytes(); ok {
		s.SwapInBytes, s.SwapOutBytes, s.SwapIOKnown = inB, outB, true
		anyOK = true
	}
	if used, ok := SwapUsed(); ok {
		s.SwapUsedBytes, s.SwapKnown = used, true
		anyOK = true
	}
	return s, anyOK
}

// swapIOBytes reads XNU's pressure-driven disk swap-in and swap-out page counters via direct un-rate-limited sysctls,
// falling back to host_statistics64's swapins/swapouts on older macOS kernels where those sysctls are absent.
func swapIOBytes() (inBytes, outBytes int64, ok bool) {
	ps := int64(os.Getpagesize())
	if ps <= 0 {
		ps = 16384
	}
	inP, err1 := unix.SysctlUint64("vm.compressor.swapper.swapins_pressure")
	outP, err2 := unix.SysctlUint64("vm.compressor.swapper.swapouts_pressure")
	if err1 == nil && err2 == nil {
		return int64(inP) * ps, int64(outP) * ps, true
	}
	return swapIOTotalBytes()
}

// swapIOTotalBytes reads host_statistics64's swapins and swapouts: all disk swap I/O.
func swapIOTotalBytes() (inBytes, outBytes int64, ok bool) {
	ps := int64(os.Getpagesize())
	buf, vOK := machOnce().vmStats()
	if !vOK {
		return 0, 0, false
	}
	st, dOK := decodeVMStats64(buf[:])
	if !dOK {
		return 0, 0, false
	}
	return int64(st.swapins) * ps, int64(st.swapouts) * ps, true
}
