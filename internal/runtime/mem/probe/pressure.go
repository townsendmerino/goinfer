package probe

import (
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

	// SwapInBytes and SwapOutBytes are monotonic cumulative OS swap-in and swap-out byte counts.
	SwapInBytes, SwapOutBytes int64
	SwapIOKnown               bool

	// SwapUsedBytes and SwapTotalBytes are system swap usage and configured capacity (SwapTotalBytes is 0
	// on macOS, where swap grows on demand, or on a swapless Linux host). ZramOnly is true on Linux when at
	// least one swap device is active and every active swap device is zram.
	SwapUsedBytes, SwapTotalBytes int64
	SwapKnown                     bool
	ZramOnly                      bool

	// Linux PSI (/proc/pressure/memory, merged with any constrained cgroup v2 memory.pressure).
	PSISomeAvg10, PSIFullAvg10     float64
	PSISomeTotalUS, PSIFullTotalUS uint64
	PSIKnown                       bool
}

// ReadPressure samples active memory pressure and swap I/O counters. ok is false where the platform
// exposes no pressure or swap-IO reading.
func ReadPressure() (PressureSample, bool) { return readPressure() }

// SwapIOBytes returns cumulative OS disk swap-in and swap-out byte counters without forking.
func SwapIOBytes() (inBytes, outBytes int64, ok bool) { return swapIOBytes() }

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

// classifyLinuxPressure derives a coarse PressureLevel from Linux PSI avg10 percentages and swap saturation.
// Thresholds sit well below systemd-oomd's kill lines (80% PSI / 90% swap) so the server sheds load before OOM kill.
func classifyLinuxPressure(someAvg10, fullAvg10 float64, psiOK bool, swapUsed, swapTotal int64, swapOK bool) PressureLevel {
	if !psiOK && !swapOK {
		return PressureUnknown
	}
	swapSat := 0.0
	if swapOK && swapTotal > 0 && swapUsed > 0 {
		swapSat = float64(swapUsed) / float64(swapTotal)
	}
	switch {
	case (psiOK && (fullAvg10 >= 10.0 || someAvg10 >= 25.0)) || swapSat >= 0.85:
		return PressureCritical
	case (psiOK && (fullAvg10 >= 2.0 || someAvg10 >= 10.0)) || swapSat >= 0.75:
		return PressureWarn
	default:
		return PressureNormal
	}
}
