//go:build linux

package probe

import (
	"os"
	"path/filepath"
	"strings"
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
	// Merge cgroup v2 memory.pressure when higher than system-wide PSI (e.g. a capped user-*.slice or container).
	if cg, err := os.ReadFile("/proc/self/cgroup"); err == nil {
		if cgPath, ok := parseCgroupPath(string(cg)); ok && cgPath != "/" {
			rel := strings.TrimPrefix(cgPath, "/")
			if raw, err := os.ReadFile(filepath.Join("/sys/fs/cgroup", rel, "memory.pressure")); err == nil {
				if sa, fa, st, ft, ok := parseLinuxPSI(string(raw)); ok {
					if !s.PSIKnown || sa > s.PSISomeAvg10 {
						s.PSISomeAvg10 = sa
					}
					if !s.PSIKnown || fa > s.PSIFullAvg10 {
						s.PSIFullAvg10 = fa
					}
					if !s.PSIKnown {
						s.PSISomeTotalUS, s.PSIFullTotalUS = st, ft
					}
					s.PSIKnown = true
					anyOK = true
				}
			}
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
		s.ZramOnly, _ = parseLinuxSwapsZramOnly(string(raw))
	}
	s.Level = classifyLinuxPressure(s.PSISomeAvg10, s.PSIFullAvg10, s.PSIKnown, s.SwapUsedBytes, s.SwapTotalBytes, s.SwapKnown)
	return s, anyOK
}

func swapIOBytes() (inBytes, outBytes int64, ok bool) {
	raw, err := os.ReadFile("/proc/vmstat")
	if err != nil {
		return 0, 0, false
	}
	return parseLinuxVMStatSwapIO(string(raw), int64(os.Getpagesize()))
}
