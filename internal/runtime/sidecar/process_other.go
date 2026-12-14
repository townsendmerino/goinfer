//go:build !windows

package sidecar

import (
	"errors"
	"os"
	"syscall"
)

// processRunning reports whether pid names a running process in this PID namespace. An error other than "finished" (a
// process of another user) counts as running.
func processRunning(pid int) bool {
	if pid <= 0 {
		return false
	}
	p, err := os.FindProcess(pid)
	if err != nil {
		return false
	}
	defer p.Release()
	return !errors.Is(p.Signal(syscall.Signal(0)), os.ErrProcessDone)
}
