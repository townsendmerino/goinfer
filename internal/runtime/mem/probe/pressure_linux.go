//go:build linux

package probe

import (
	"os"
	"path/filepath"
)

func readPressure() (PressureSample, bool) {
	var s PressureSample
	var anyOK bool

	if raw, err := os.ReadFile("/proc/pressure/memory"); err == nil {
		if sa, fa, st, ft, ok := parseLinuxPSI(string(raw)); ok {
			s.PSISomeAvg10, s.PSIFullAvg10 = sa, fa
			s.PSISomeTotalUS, s.PSIFullTotalUS = st, ft
			s.PSIKnown = true
			anyOK = true
		}
	}
	if cg, err := os.ReadFile("/proc/self/cgroup"); err == nil {
		if mergeCgroupPSI(&s, string(cg), func(rel string) (string, error) {
			raw, err := os.ReadFile(filepath.Join("/sys/fs/cgroup", rel))
			return string(raw), err
		}) {
			anyOK = true
		}
	}
	if inB, outB, ok := swapIOBytes(); ok {
		s.SwapInBytes, s.SwapOutBytes, s.SwapIOKnown = inB, outB, true
		anyOK = true
	}
	if used, ok := SwapUsed(); ok {
		s.SwapUsedBytes, s.SwapKnown = used, true
		if tot, tok := SwapTotal(); tok {
			s.SwapTotalBytes = tot
		}
		anyOK = true
	}
	if raw, err := os.ReadFile("/proc/swaps"); err == nil {
		if devs, ok := parseLinuxSwaps(string(raw)); ok {
			s.ZramOnly = linuxZramOnly(devs)
			s.DiskSwapUsedBytes, s.DiskSwapUsedKnown = linuxDiskSwapUsed(devs), true
			if inB, outB, source, ok := linuxDiskSwapIO(devs, func(p string) (string, error) {
				raw, err := os.ReadFile(p)
				return string(raw), err
			}); ok {
				s.SwapInBytes, s.SwapOutBytes, s.SwapIOSource, s.SwapIOKnown = inB, outB, source, true
			}
		}
	}
	s.Level = classifyLinuxPressure(s.PSISomeAvg10, s.PSIFullAvg10, s.PSIKnown, s.SwapKnown)
	return s, anyOK
}

func swapIOBytes() (inBytes, outBytes int64, ok bool) {
	raw, err := os.ReadFile("/proc/vmstat")
	if err != nil {
		return 0, 0, false
	}
	return parseLinuxVMStatSwapIO(string(raw), int64(os.Getpagesize()))
}

func swapIOTotalBytes() (inBytes, outBytes int64, ok bool) { return swapIOBytes() }
