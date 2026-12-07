//go:build windows

package main

import (
	"os/exec"
	"time"
)

func setNewSession(_ *exec.Cmd) {}

func stopProcessGroup(cmd *exec.Cmd, done <-chan error, timeout time.Duration) {
	if cmd == nil || cmd.Process == nil {
		return
	}
	_ = cmd.Process.Kill()
	select {
	case <-done:
	case <-time.After(timeout):
	}
}
