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

// vrReadLoadAvg returns the [1m, 5m, 15m] system load averages, or nil if unavailable.
func vrReadLoadAvg() []float64 {
	switch runtime.GOOS {
	case "linux":
		b, err := os.ReadFile("/proc/loadavg")
		if err != nil {
			return nil
		}
		fields := strings.Fields(string(b))
		if len(fields) < 3 {
			return nil
		}
		out := make([]float64, 3)
		for i := 0; i < 3; i++ {
			v, err := strconv.ParseFloat(fields[i], 64)
			if err != nil {
				return nil
			}
			out[i] = v
		}
		return out
	case "darwin":
		out, err := exec.Command("sysctl", "-n", "vm.loadavg").Output()
		if err != nil {
			return nil
		}
		matches := vrSysctlLoadRe.FindAllString(string(out), 3)
		if len(matches) < 3 {
			return nil
		}
		res := make([]float64, 3)
		for i := 0; i < 3; i++ {
			v, err := strconv.ParseFloat(matches[i], 64)
			if err != nil {
				return nil
			}
			res[i] = v
		}
		return res
	default:
		return nil
	}
}
