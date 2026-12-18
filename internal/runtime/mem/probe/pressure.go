package probe

import (
	"path"
	"strconv"
	"strings"
)

// PressureLevel is the OS's coarse active memory-pressure state.
type PressureLevel uint8

const (
	PressureUnknown  PressureLevel = iota
	PressureNormal                 // healthy headroom
	PressureWarn                   // elevated reclaim/compression; monitor swap I/O
	PressureCritical               // severe shortage; shed load immediately
)

func (l PressureLevel) String() string {
	switch l {
	case PressureNormal:
		return "normal"
	case PressureWarn:
		return "warn"
	case PressureCritical:
		return "critical"
	default:
		return "unknown"
	}
}

// PressureSample is one point-in-time reading of active memory pressure and OS disk swap I/O counters.
// Unlike cumulative per-process compressed or VmSwap stock, these readings distinguish active thrashing
// from cold pages held in an in-RAM compressor or zram, and return to normal once pressure clears.
type PressureSample struct {
	Level PressureLevel

	// SwapInBytes and SwapOutBytes are monotonic cumulative OS swap-in and swap-out byte counts. On Linux with zram beside
	// swap partitions they cover the partitions alone, and SwapIOSource names them: zram is RAM. Counts from different
	// sources are not comparable.
	SwapInBytes, SwapOutBytes int64
	SwapIOSource              string
	SwapIOKnown               bool

	// SwapUsedBytes and SwapTotalBytes are system swap usage and configured capacity (SwapTotalBytes is 0
	// on macOS, where swap grows on demand, or on a swapless Linux host). ZramOnly is true on Linux when at
	// least one swap device is active and every active swap device is zram.
	SwapUsedBytes, SwapTotalBytes int64
	SwapKnown                     bool
	ZramOnly                      bool
	// DiskSwapUsedBytes is the swap in use on devices other than zram (Linux; not known elsewhere).
	DiskSwapUsedBytes int64
	DiskSwapUsedKnown bool

	// SelfSwapBytes is the swap this process and its descendants hold. ReadPressure does not fill it; a caller that trips on
	// it does, from SelfSwapReader.
	SelfSwapBytes int64
	SelfSwapKnown bool

	// Linux PSI (/proc/pressure/memory, merged with any constrained cgroup v2 memory.pressure).
	PSISomeAvg10, PSIFullAvg10     float64
	PSISomeTotalUS, PSIFullTotalUS uint64
	PSIKnown                       bool
	// CgroupPSISomeTotalUS and CgroupPSIFullTotalUS are the stall totals of this process's own cgroup. They are separate
	// from the system-wide totals because a stall confined to one cgroup need not move the system-wide counters.
	CgroupPSISomeTotalUS, CgroupPSIFullTotalUS uint64
	CgroupPSIKnown                             bool
}

// ReadPressure samples active memory pressure and swap I/O counters. ok is false where the platform
// exposes no pressure or swap-IO reading.
func ReadPressure() (PressureSample, bool) { return readPressure() }

// SwapIOBytes returns the OS's cumulative count of all disk swap-in and swap-out, in bytes, without forking. It is what
// voids a timed run; ReadPressure's counters are narrower on macOS (pressure-attributed swap I/O only).
func SwapIOBytes() (inBytes, outBytes int64, ok bool) { return swapIOTotalBytes() }

// darwinPressureLevel maps XNU kern.memorystatus_vm_pressure_level (1=normal, 2=warn, 4=critical) to PressureLevel.
func darwinPressureLevel(v uint32) PressureLevel {
	switch {
	case v >= 4:
		return PressureCritical
	case v >= 2:
		return PressureWarn
	case v == 1:
		return PressureNormal
	default:
		return PressureUnknown
	}
}

// parseLinuxPSI parses Linux /proc/pressure/memory or cgroup v2 memory.pressure text.
func parseLinuxPSI(text string) (someAvg10, fullAvg10 float64, someTotalUS, fullTotalUS uint64, ok bool) {
	var haveSome, haveFull bool
	for line := range strings.SplitSeq(text, "\n") {
		f := strings.Fields(line)
		if len(f) < 2 {
			continue
		}
		var avg10 float64
		var total uint64
		var gotAvg, gotTotal bool
		for _, kv := range f[1:] {
			k, v, hasEq := strings.Cut(kv, "=")
			if !hasEq {
				continue
			}
			switch k {
			case "avg10":
				if x, err := strconv.ParseFloat(v, 64); err == nil && x >= 0 {
					avg10, gotAvg = x, true
				}
			case "total":
				if x, err := strconv.ParseUint(v, 10, 64); err == nil {
					total, gotTotal = x, true
				}
			}
		}
		if !gotAvg {
			continue
		}
		switch f[0] {
		case "some":
			someAvg10, haveSome = avg10, true
			if gotTotal {
				someTotalUS = total
			}
		case "full":
			fullAvg10, haveFull = avg10, true
			if gotTotal {
				fullTotalUS = total
			}
		}
	}
	return someAvg10, fullAvg10, someTotalUS, fullTotalUS, haveSome || haveFull
}

// mergeCgroupPSI folds cgroup v2 memory.pressure into s and reports whether it read any. It reads the process's cgroup and
// every ancestor up to the root of the mounted hierarchy (inside a cgroup namespace that root is the container's own
// cgroup), raising s's averages to the highest it finds. The nearest cgroup's stall totals go to
// CgroupPSISomeTotalUS and CgroupPSIFullTotalUS; the system-wide totals are left alone.
func mergeCgroupPSI(s *PressureSample, cgroupText string, readFile func(relPath string) (string, error)) bool {
	cur, ok := parseCgroupPath(cgroupText)
	if !ok {
		return false
	}
	found := false
	for {
		if raw, err := readFile(path.Join(strings.TrimPrefix(cur, "/"), "memory.pressure")); err == nil {
			if sa, fa, st, ft, ok := parseLinuxPSI(raw); ok {
				s.PSISomeAvg10, s.PSIFullAvg10 = max(s.PSISomeAvg10, sa), max(s.PSIFullAvg10, fa)
				s.PSIKnown = true
				if !s.CgroupPSIKnown {
					s.CgroupPSISomeTotalUS, s.CgroupPSIFullTotalUS, s.CgroupPSIKnown = st, ft, true
				}
				found = true
			}
		}
		if cur == "/" {
			return found
		}
		cur = path.Dir(cur)
	}
}

// parseLinuxVMStatSwapIO parses pswpin and pswpout page counts from /proc/vmstat into bytes.
func parseLinuxVMStatSwapIO(text string, pageSize int64) (inBytes, outBytes int64, ok bool) {
	if pageSize <= 0 {
		return 0, 0, false
	}
	var inPages, outPages int64
	var haveIn, haveOut bool
	for line := range strings.SplitSeq(text, "\n") {
		f := strings.Fields(line)
		if len(f) != 2 {
			continue
		}
		switch f[0] {
		case "pswpin":
			if v, err := strconv.ParseInt(f[1], 10, 64); err == nil && v >= 0 {
				inPages, haveIn = v, true
			}
		case "pswpout":
			if v, err := strconv.ParseInt(f[1], 10, 64); err == nil && v >= 0 {
				outPages, haveOut = v, true
			}
		}
	}
	if !haveIn || !haveOut {
		return 0, 0, false
	}
	return inPages * pageSize, outPages * pageSize, true
}

// parseLinuxSwapsZramOnly parses /proc/swaps and reports whether at least one swap device is active and every active
// swap device is a zram device (/dev/zram*).
func parseLinuxSwapsZramOnly(text string) (zramOnly, hasSwap bool) {
	n := 0
	allZram := true
	first := true
	for line := range strings.SplitSeq(text, "\n") {
		if first {
			first = false
			continue // header line: "Filename Type Size Used Priority"
		}
		f := strings.Fields(line)
		if len(f) < 3 {
			continue
		}
		n++
		if !strings.HasPrefix(f[0], "/dev/zram") {
			allZram = false
		}
	}
	return n > 0 && allZram, n > 0
}

// PSICriticalFullPct and PSICriticalSomePct are the shares of time stalled on memory (full: every runnable task; some: at
// least one) at which Linux pressure is critical: classifyLinuxPressure applies them to avg10, the load guard to the stall
// counted since it armed.
const (
	PSICriticalFullPct = 10.0
	PSICriticalSomePct = 25.0
)

// classifyLinuxPressure derives a PressureLevel from Linux PSI avg10 percentages; the thresholds sit well below
// systemd-oomd's 80% PSI kill line. How full swap is does not enter: a full device can be idle. swapOK with no PSI reads as
// normal, so a kernel without PSI still has a level.
func classifyLinuxPressure(someAvg10, fullAvg10 float64, psiOK, swapOK bool) PressureLevel {
	switch {
	case !psiOK && !swapOK:
		return PressureUnknown
	case psiOK && (fullAvg10 >= PSICriticalFullPct || someAvg10 >= PSICriticalSomePct):
		return PressureCritical
	case psiOK && (fullAvg10 >= 2.0 || someAvg10 >= 10.0):
		return PressureWarn
	default:
		return PressureNormal
	}
}
