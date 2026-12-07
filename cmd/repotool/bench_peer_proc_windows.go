//go:build windows

package main

import (
	"os"
	"os/exec"
	"syscall"
	"time"
)

func isDarwin() bool {
	return false
}

func bpSetProcGroup(_ *exec.Cmd) {}

func bpGetPGID(pid int) int {
	return pid
}

func bpKillPG(_ int, _ syscall.Signal) {}

func bpStopProc(cmd *exec.Cmd, waitTimeout, settle time.Duration) {
	if cmd == nil || cmd.Process == nil {
		return
	}
	_ = cmd.Process.Kill()
	done := make(chan struct{})
	go func() {
		_ = cmd.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(waitTimeout):
	}
	if settle > 0 {
		time.Sleep(settle)
	}
}

func bpInstallTermSignals(_ func(os.Signal)) func() {
	return func() {}
}
