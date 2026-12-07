package probe

import (
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// ProcMemFields holds the per-process memory counters (in bytes) from Linux /proc/<pid>/status.
type ProcMemFields struct {
	VmSwap   int64
	VmRSS    int64
	RssAnon  int64
	RssShmem int64
	RssFile  int64
}

// ProcMemFieldNames are the TSV column headers matching ProcMemFields.
var ProcMemFieldNames = []string{"VmSwap", "VmRSS", "RssAnon", "RssShmem", "RssFile"}

// Strings formats the five fields in ProcMemFieldNames order.
func (f ProcMemFields) Strings() []string {
	return []string{
		strconv.FormatInt(f.VmSwap, 10),
		strconv.FormatInt(f.VmRSS, 10),
		strconv.FormatInt(f.RssAnon, 10),
		strconv.FormatInt(f.RssShmem, 10),
		strconv.FormatInt(f.RssFile, 10),
	}
}

// ReadProcMemFields reads VmSwap, VmRSS, RssAnon, RssShmem, and RssFile (in bytes) from <procRoot>/<pid>/status.
func ReadProcMemFields(procRoot string, pid int) ProcMemFields {
	var out ProcMemFields
	raw, err := os.ReadFile(filepath.Join(procRoot, strconv.Itoa(pid), "status"))
	if err != nil {
		return out
	}
	for _, line := range strings.Split(string(raw), "\n") {
		k, v, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		fields := strings.Fields(v)
		if len(fields) == 0 {
			continue
		}
		kb, err := strconv.ParseInt(fields[0], 10, 64)
		if err != nil {
			continue
		}
		bytes := kb * 1024
		switch k {
		case "VmSwap":
			out.VmSwap = bytes
		case "VmRSS":
			out.VmRSS = bytes
		case "RssAnon":
			out.RssAnon = bytes
		case "RssShmem":
			out.RssShmem = bytes
		case "RssFile":
			out.RssFile = bytes
		}
	}
	return out
}

// ReadMeminfoSwapAndAvail reads system swap used and MemAvailable (in bytes) from <procRoot>/meminfo.
func ReadMeminfoSwapAndAvail(procRoot string) (swapUsed, memAvail int64) {
	raw, err := os.ReadFile(filepath.Join(procRoot, "meminfo"))
	if err != nil {
		return 0, 0
	}
	var swapTotal, swapFree int64
	for _, line := range strings.Split(string(raw), "\n") {
		k, v, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		fields := strings.Fields(v)
		if len(fields) == 0 {
			continue
		}
		kb, err := strconv.ParseInt(fields[0], 10, 64)
		if err != nil {
			continue
		}
		switch k {
		case "SwapTotal":
			swapTotal = kb * 1024
		case "SwapFree":
			swapFree = kb * 1024
		case "MemAvailable":
			memAvail = kb * 1024
		}
	}
	return swapTotal - swapFree, memAvail
}
