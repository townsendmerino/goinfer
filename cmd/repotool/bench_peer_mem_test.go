package main

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"
)

// bpFakeProc writes one process of a fake /proc: its stat line (for the parent), its comm and its status.
func bpFakeProc(t *testing.T, root string, pid, ppid int, comm string, hwmKB, swapKB int) {
	t.Helper()
	dir := filepath.Join(root, strconv.Itoa(pid))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	files := map[string]string{
		"stat":   fmt.Sprintf("%d (%s) S %d %d %d 0 -1 4194560 100 0 0 0 1 1 0 0 20 0 1 0 100 1000 100\n", pid, comm, ppid, pid, pid),
		"comm":   comm + "\n",
		"status": fmt.Sprintf("Name:\t%s\nVmPeak:\t 9999999 kB\nVmHWM:\t %d kB\nVmRSS:\t %d kB\nVmSwap:\t %d kB\nThreads:\t4\n", comm, hwmKB, hwmKB/2, swapKB),
	}
	for name, text := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// TestBPMemWatch_linuxSumsVmHWMOverTheTree reads a fake /proc in which the server runs its model in a child, as Ollama
// does: the host figure is the sum of VmHWM over the server, its runner and the runner's child, and no other process.
func TestBPMemWatch_linuxSumsVmHWMOverTheTree(t *testing.T) {
	root := t.TempDir()
	bpFakeProc(t, root, 100, 1, "ollama", 51200, 0)
	bpFakeProc(t, root, 101, 100, "ollama", 2048000, 1024)
	bpFakeProc(t, root, 102, 101, "helper", 10240, 0)
	bpFakeProc(t, root, 200, 1, "kwin_wayland", 999999, 0)
	src := bpMemSource{
		HostKind: bpMemHostLinux,
		Tree:     func(pid int) []bpProc { return bpLinuxTree(root, pid) },
		HostPeak: func(pid int) (int64, int64, bool) { return bpLinuxHostPeak(root, pid) },
		HasSwap:  true,
	}
	if got := bpLinuxTree(root, 100); !reflect.DeepEqual(got, []bpProc{{100, "ollama"}, {101, "ollama"}, {102, "helper"}}) {
		t.Fatalf("tree of 100 = %v, want 100, 101 and 102", got)
	}
	w := newBPMemWatch(src, 100)
	w.Mark()
	rec := w.Finish()
	wantMiB := bpKBToMiB(51200 + 2048000 + 10240)
	if rec["host_peak_mib"] != wantMiB || rec["server_swap_peak_mib"] != 1.0 || rec["host_kind"] != bpMemHostLinux {
		t.Errorf("mem = %v, want host_peak_mib %v and server_swap_peak_mib 1", rec, wantMiB)
	}
	if runs := rec["host_peak_mib_runs"].([]any); len(runs) != 1 || runs[0] != wantMiB {
		t.Errorf("host_peak_mib_runs = %v, want [%v]", runs, wantMiB)
	}
	if procs := rec["host_procs"].([]map[string]any); len(procs) != 3 || procs[1]["peak_mib"] != 2000.0 || procs[1]["name"] != "ollama" {
		t.Errorf("host_procs = %v, want the three processes with the runner at 2000 MiB", procs)
	}
	if rec["device_kind"] != nil || rec["device_peak_mib"] != nil {
		t.Errorf("a cell with no device reading recorded one: %v", rec)
	}
}

// TestBPParseNvidiaApps reads nvidia-smi's per-process list as an RTX 2070 SUPER's driver printed it, and refuses a line
// whose memory the driver could not attribute.
func TestBPParseNvidiaApps(t *testing.T) {
	got, err := bpParseNvidiaApps("2109, 22\n1779, 1490\n")
	if err != nil || !reflect.DeepEqual(got, map[int]int64{2109: 22, 1779: 1490}) {
		t.Errorf("parse = %v, %v; want pid 2109 at 22 MiB and 1779 at 1490 MiB", got, err)
	}
	if got, err := bpParseNvidiaApps(""); err != nil || len(got) != 0 {
		t.Errorf("no compute processes: %v, %v; want an empty map", got, err)
	}
	for _, bad := range []string{"2109, [N/A]\n", "2109, /usr/bin/kwin_wayland, 22 MiB\n", "No running processes found\n"} {
		if got, err := bpParseNvidiaApps(bad); err == nil {
			t.Errorf("%q parsed as %v, want an error", bad, got)
		}
	}
}

// TestBPParsePsTree reads `ps -Ao pid=,ppid=,comm=` text: the server, its child and grandchild, named by base name.
func TestBPParsePsTree(t *testing.T) {
	text := "    1     0 /sbin/launchd\n  500     1 /Applications/Ollama.app/Contents/Resources/ollama\n  501   500 /Applications/Ollama.app/Contents/Resources/ollama\n  502   501 /usr/bin/some helper\n  900     1 /usr/sbin/cfprefsd\n"
	want := []bpProc{{500, "ollama"}, {501, "ollama"}, {502, "some helper"}}
	if got := bpParsePsTree(text, 500); !reflect.DeepEqual(got, want) {
		t.Errorf("tree of 500 = %v, want %v", got, want)
	}
}

// TestBPMemWatch_peaksAndGoneProcesses drives the watch with a scripted source: the device figure is the highest sample
// of the tree's own processes, a run's reading never falls, a child that exits is listed as gone and leaves the sum, and a
// server that is gone at the end is an error, not a zero.
func TestBPMemWatch_peaksAndGoneProcesses(t *testing.T) {
	tree := []bpProc{{10, "srv"}, {11, "runner"}}
	host := map[int]int64{10: 1024, 11: 4096}
	device := map[int]int64{10: 100, 11: 3000, 77: 22}
	var devErr error
	src := bpMemSource{
		HostKind:   "fake",
		Tree:       func(int) []bpProc { return tree },
		HostPeak:   func(pid int) (int64, int64, bool) { kb, ok := host[pid]; return kb, 0, ok },
		DeviceKind: "fake device",
		Device:     func() (map[int]int64, error) { return device, devErr },
	}
	w := newBPMemWatch(src, 10)
	w.Mark()
	device = map[int]int64{10: 100, 11: 2000, 77: 4000}
	host[11] = 2048
	w.Mark()
	tree = tree[:1]
	w.Mark()
	rec := w.Finish()
	if runs := rec["host_peak_mib_runs"].([]any); !reflect.DeepEqual(runs, []any{5.0, 5.0, 1.0}) {
		t.Errorf("host_peak_mib_runs = %v, want [5 5 1]: a process's peak never falls, and a process that is gone leaves the sum", runs)
	}
	if runs := rec["device_peak_mib_runs"].([]any); !reflect.DeepEqual(runs, []any{int64(3100), int64(3100), int64(3100)}) || rec["device_peak_mib"] != int64(3100) {
		t.Errorf("device runs = %v, peak %v; want 3100 throughout: the tree's own processes at their highest sample, another process's memory left out", runs, rec["device_peak_mib"])
	}
	if gone := rec["host_gone"].([]map[string]any); len(gone) != 1 || gone[0]["pid"] != 11 || gone[0]["peak_mib"] != 4.0 {
		t.Errorf("host_gone = %v, want the runner at its 4 MiB peak", gone)
	}
	if rec["host_peak_mib"] != 1.0 {
		t.Errorf("host_peak_mib = %v, want 1 (the server alone)", rec["host_peak_mib"])
	}

	devErr = errors.New("nvidia-smi: no per-process memory in \"10, [N/A]\"")
	w = newBPMemWatch(src, 10)
	w.Mark()
	tree = nil
	rec = w.Finish()
	if e, _ := rec["device_error"].(string); !strings.Contains(e, "[N/A]") || rec["device_peak_mib"] != nil {
		t.Errorf("a device read that failed: error %q, peak %v; want the error and no figure", e, rec["device_peak_mib"])
	}
	if e, _ := rec["host_error"].(string); e == "" || rec["host_peak_mib"] != nil {
		t.Errorf("a server gone before the last read: host_error %q, host_peak_mib %v; want an error and no figure", e, rec["host_peak_mib"])
	}
}
