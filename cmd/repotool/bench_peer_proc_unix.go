//go:build !windows

package main

import (
	"os"
	"os/exec"
	"os/signal"
	"runtime"
	"syscall"
	"time"
)

func isDarwin() bool {
	return runtime.GOOS == "darwin"
}

func bpSetProcGroup(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
}

func bpGetPGID(pid int) int {
	pgid, err := syscall.Getpgid(pid)
	if err != nil {
		return pid
	}
	return pgid
}

func bpKillPG(pgid int, sig syscall.Signal) {
	if pgid > 0 {
		_ = syscall.Kill(-pgid, sig)
	}
}

func bpStopProc(cmd *exec.Cmd, waitTimeout, settle time.Duration) {
	if cmd == nil || cmd.Process == nil {
		return
	}
	pgid := bpGetPGID(cmd.Process.Pid)
	bpKillPG(pgid, syscall.SIGTERM)
	done := make(chan struct{})
	go func() {
		_ = cmd.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(waitTimeout):
		bpKillPG(pgid, syscall.SIGKILL)
		<-done
	}
	if settle > 0 {
		time.Sleep(settle)
	}
}

func bpInstallTermSignals(onTerm func(os.Signal)) func() {
	ch := make(chan os.Signal, 2)
	signal.Notify(ch, syscall.SIGTERM, syscall.SIGINT)
	stop := make(chan struct{})
	go func() {
		select {
		case sig := <-ch:
			signal.Stop(ch)
			onTerm(sig)
		case <-stop:
			signal.Stop(ch)
		}
	}()
	return func() { close(stop) }
}
