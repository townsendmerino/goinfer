package main

import (
	"os"
	"os/exec"
	"regexp"
	"runtime"
	"strconv"
	"strings"
)

var vrSysctlLoadRe = regexp.MustCompile(`([0-9]+(?:\.[0-9]+)?)`)

// vrReadLoad1 returns the 1-minute system load average, or (0, false) if unavailable.
func vrReadLoad1() (float64, bool) {
	switch runtime.GOOS {
	case "linux":
		b, err := os.ReadFile("/proc/loadavg")
		if err != nil {
			return 0, false
		}
		fields := strings.Fields(string(b))
		if len(fields) == 0 {
			return 0, false
		}
		v, err := strconv.ParseFloat(fields[0], 64)
		return v, err == nil
	case "darwin":
		out, err := exec.Command("sysctl", "-n", "vm.loadavg").Output()
		if err != nil {
			return 0, false
		}
		m := vrSysctlLoadRe.FindStringSubmatch(string(out))
		if m == nil {
			return 0, false
		}
		v, err := strconv.ParseFloat(m[1], 64)
		return v, err == nil
	default:
		return 0, false
	}
}
