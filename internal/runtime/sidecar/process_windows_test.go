package sidecar

import (
	"os"
	"os/exec"
	"syscall"
	"testing"
)

// TestProcessRunning_exitedProcessWithAnOpenHandle: a process that has exited reads as not running while another
// handle to it is still open (Windows keeps the process object, and OpenProcess succeeds on it, until the last handle
// closes), and this process reads as running.
func TestProcessRunning_exitedProcessWithAnOpenHandle(t *testing.T) {
	child := exec.Command(os.Args[0], "-test.run=^$")
	if err := child.Start(); err != nil {
		t.Fatal(err)
	}
	pid := child.Process.Pid
	h, err := syscall.OpenProcess(syscall.SYNCHRONIZE, false, uint32(pid))
	if err != nil {
		_ = child.Wait()
		t.Fatal(err)
	}
	defer syscall.CloseHandle(h)
	if err := child.Wait(); err != nil {
		t.Fatal(err)
	}
	if processRunning(pid) {
		t.Errorf("processRunning(%d) = true for a process that has exited (a handle to it is still open)", pid)
	}
	if !OrphanedTemp(tempGIWPath("m.int4.cpu.v17.giw", pid)) {
		t.Errorf("OrphanedTemp(%q) = false for the temporary of a process that has exited", tempGIWPath("m.int4.cpu.v17.giw", pid))
	}
	if !processRunning(os.Getpid()) {
		t.Errorf("processRunning(%d) = false for this process", os.Getpid())
	}
}
