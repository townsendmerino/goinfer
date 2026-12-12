//go:build darwin || linux

package main

import (
	"os/exec"
	"testing"
	"time"
)

// TestBPHostMemSource_liveTree reads this machine's own per-process peak (peak physical footprint on macOS, VmHWM on
// Linux) for a short-lived shell and its child, through the source a timed cell uses.
func TestBPHostMemSource_liveTree(t *testing.T) {
	cmd := exec.Command("/bin/sh", "-c", "sleep 30 & wait")
	bpSetProcGroup(cmd)
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	defer bpStopProc(cmd, 5*time.Second, 0)
	src := bpHostMemSource("cpu")
	var tree []bpProc
	for range 50 {
		if tree = src.Tree(cmd.Process.Pid); len(tree) >= 2 {
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if len(tree) != 2 || tree[0].PID != cmd.Process.Pid || tree[1].Name != "sleep" {
		t.Fatalf("tree = %v, want the shell and its sleep", tree)
	}
	rec := newBPMemWatch(src, cmd.Process.Pid).Finish()
	procs, _ := rec["host_procs"].([]map[string]any)
	peak, _ := rec["host_peak_mib"].(float64)
	if len(procs) != 2 || peak <= 0 || peak > 200 || rec["host_error"] != nil {
		t.Errorf("mem = %v, want a peak over two processes, above zero and far under 200 MiB", rec)
	}
	for _, p := range procs {
		if mib, _ := p["peak_mib"].(float64); mib <= 0 {
			t.Errorf("process %v has no peak", p)
		}
	}
	if src.Device != nil {
		t.Error("a CPU cell has a device reading")
	}
	if bpHostMemSource("cuda").Device == nil {
		t.Error("a CUDA cell has no device reading")
	}
}
