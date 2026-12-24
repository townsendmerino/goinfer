//go:build darwin || linux

package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// TestBPHostMemSource_liveTree reads this machine's own per-process peak (peak physical footprint on macOS, VmHWM on
// Linux) for a short-lived shell and its child, through the source a timed cell uses. The tree's total must be above
// zero; each process only needs a reading. The read comes as soon as the child's comm says sleep, which is set at exec,
// before the loader has faulted in its pages, so Linux can report a VmHWM of a few kB that rounds to 0.0 MiB
// (TestBPMemWatch_linuxTinyPeakRoundsToZero). The tree's own swap has a reading on both systems, which is what lets the
// server's swap decide a cell: a figure and no error, whatever this machine has swapped.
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
		if tree = src.Tree(cmd.Process.Pid); len(tree) == 2 && tree[1].Name == "sleep" {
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
		if mib, ok := p["peak_mib"].(float64); !ok || mib < 0 {
			t.Errorf("process %v has no peak", p)
		}
	}
	if mib, ok := rec["server_swap_peak_mib"].(float64); !ok || mib < 0 || rec["server_swap_error"] != nil || rec["server_swap_kind"] != src.SwapKind {
		t.Errorf("server swap %v (%v), error %v; want a figure for a live tree", rec["server_swap_peak_mib"], rec["server_swap_kind"], rec["server_swap_error"])
	}
	if why := bpOwnSwapUnreadable(src); why != "" {
		t.Errorf("this process's own swap: %s", why)
	}
	if src.Device != nil {
		t.Error("a CPU cell has a device reading")
	}
	if bpHostMemSource("cuda").Device == nil {
		t.Error("a CUDA cell has no device reading")
	}
}

// TestBPNvidiaDevice runs the device reader against a stand-in nvidia-smi: its list is parsed, and one that does not
// answer is an error within the timeout.
func TestBPNvidiaDevice(t *testing.T) {
	dir := t.TempDir()
	script := func(name, body string) string {
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, []byte("#!/bin/sh\n"+body+"\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		return path
	}
	got, err := bpNvidiaDevice(script("answers", "echo '2109, 22'; echo '1779, 1490'"), 5*time.Second)()
	if err != nil || got[1779] != 1490 || got[2109] != 22 {
		t.Errorf("device list = %v, %v; want the two processes", got, err)
	}
	t0 := time.Now()
	_, err = bpNvidiaDevice(script("hangs", "exec sleep 30"), 200*time.Millisecond)()
	if err == nil || !strings.Contains(err.Error(), "no answer in 200ms") || time.Since(t0) > 5*time.Second {
		t.Errorf("a reader that hangs: %v after %s; want a no-answer error at the timeout", err, time.Since(t0).Round(time.Millisecond))
	}
}
