package sidecar

import (
	"errors"
	"syscall"
)

// processRunning reports whether pid names a running process. OpenProcess succeeds on a process that has exited while
// any handle to it stays open anywhere on the host, so a process counts as running only while its handle is unsignaled.
// A process this one may not open (another user's) counts as running.
func processRunning(pid int) bool {
	if pid <= 0 {
		return false
	}
	h, err := syscall.OpenProcess(syscall.SYNCHRONIZE, false, uint32(pid))
	if err != nil {
		return errors.Is(err, syscall.ERROR_ACCESS_DENIED)
	}
	defer syscall.CloseHandle(h)
	ev, err := syscall.WaitForSingleObject(h, 0)
	return err != nil || ev != syscall.WAIT_OBJECT_0
}
