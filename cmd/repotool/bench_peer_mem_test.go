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
		SwapKind: bpSwapLinux,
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

// TestBPMemWatch_linuxTinyPeakRoundsToZero reads a child just past exec, whose VmHWM is a few kB: it is listed with a
// peak_mib of 0.0 at the record's 0.1 MiB resolution, and its kB still count in the tree's total.
func TestBPMemWatch_linuxTinyPeakRoundsToZero(t *testing.T) {
	root := t.TempDir()
	bpFakeProc(t, root, 100, 1, "sh", 1536, 0)
	bpFakeProc(t, root, 101, 100, "sleep", 8, 0)
	src := bpMemSource{
		HostKind: bpMemHostLinux,
		Tree:     func(pid int) []bpProc { return bpLinuxTree(root, pid) },
		HostPeak: func(pid int) (int64, int64, bool) { return bpLinuxHostPeak(root, pid) },
		SwapKind: bpSwapLinux,
	}
	rec := newBPMemWatch(src, 100).Finish()
	procs, _ := rec["host_procs"].([]map[string]any)
	if len(procs) != 2 || procs[1]["name"] != "sleep" || procs[1]["peak_mib"] != 0.0 {
		t.Errorf("host_procs = %v, want the sleep listed at 0.0 MiB", procs)
	}
	if want := bpKBToMiB(1536 + 8); rec["host_peak_mib"] != want || rec["host_error"] != nil {
		t.Errorf("mem = %v, want host_peak_mib %v", rec, want)
	}
}

// TestBPParseNvidiaApps reads nvidia-smi's per-process list as an RTX 2070 SUPER's driver printed it. A process the
// driver could not attribute reads -1, and a line that is not a pid and a number is refused.
func TestBPParseNvidiaApps(t *testing.T) {
	got, err := bpParseNvidiaApps("2109, 22\n1779, 1490\n")
	if err != nil || !reflect.DeepEqual(got, map[int]int64{2109: 22, 1779: 1490}) {
		t.Errorf("parse = %v, %v; want pid 2109 at 22 MiB and 1779 at 1490 MiB", got, err)
	}
	if got, err := bpParseNvidiaApps(""); err != nil || len(got) != 0 {
		t.Errorf("no compute processes: %v, %v; want an empty map", got, err)
	}
	if got, err := bpParseNvidiaApps("2109, [N/A]\n1779, 1490\n"); err != nil || !reflect.DeepEqual(got, map[int]int64{2109: -1, 1779: 1490}) {
		t.Errorf("an unattributed process: %v, %v; want it at -1 beside the other's figure", got, err)
	}
	for _, bad := range []string{"2109, /usr/bin/kwin_wayland, 22 MiB\n", "No running processes found\n", "2109, -5\n"} {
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

// TestBPMemWatch_serverSwap: the server's own swap is the most its tree held at one sample, unrounded, so one page is above
// the zero bar. It is an error, never a zero, on a platform with no reading, when one process of the tree reported none, and
// when the server was gone at the last read; a runner that exited keeps what it had swapped.
func TestBPMemWatch_serverSwap(t *testing.T) {
	type proc struct{ hostKB, swapKB int64 }
	for _, tc := range []struct {
		name    string
		kind    string
		samples []map[int]proc // the tree at each sample; the last is the final read
		wantMiB any
		wantErr string
	}{
		{"nothing swapped", "test", []map[int]proc{{10: {1024, 0}, 11: {4096, 0}}}, 0.0, ""},
		{"one page", "test", []map[int]proc{{10: {1024, 0}, 11: {4096, 4}}}, 4.0 / 1024, ""},
		{"swapped, then read back", "test", []map[int]proc{{10: {1024, 512}, 11: {4096, 1536}}, {10: {1024, 0}, 11: {4096, 0}}}, 2.0, ""},
		{"a runner that swapped and exited", "test", []map[int]proc{{10: {1024, 0}, 11: {4096, 1024}}, {10: {1024, 0}}}, 1.0, ""},
		{"one process unread", "test", []map[int]proc{{10: {1024, 0}, 11: {4096, -1}}}, nil, "process 11 (runner) reported no swap figure"},
		{"the server gone", "test", []map[int]proc{{10: {1024, 0}}, {}}, nil, "gone before its swap was last read"},
		{"no reading on this platform", "", []map[int]proc{{10: {1024, 0}}}, nil, "no per-process swap reading"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var now map[int]proc
			names := map[int]string{10: "srv", 11: "runner"}
			w := newBPMemWatch(bpMemSource{HostKind: "test", SwapKind: tc.kind,
				Tree: func(int) []bpProc {
					var out []bpProc
					for _, pid := range []int{10, 11} {
						if _, ok := now[pid]; ok {
							out = append(out, bpProc{pid, names[pid]})
						}
					}
					return out
				},
				HostPeak: func(pid int) (int64, int64, bool) { return now[pid].hostKB, now[pid].swapKB, true },
			}, 10)
			w.Measure()
			for _, now = range tc.samples {
				w.sample()
			}
			rec := w.Finish()
			e, _ := rec["server_swap_error"].(string)
			if rec["server_swap_peak_mib"] != tc.wantMiB || !strings.Contains(e, tc.wantErr) || (tc.wantErr == "") != (e == "") {
				t.Errorf("server_swap_peak_mib %v, error %q; want %v and an error naming %q", rec["server_swap_peak_mib"], e, tc.wantMiB, tc.wantErr)
			}
			void := bpServerSwap(rec).Void()
			if wantVoid := tc.wantMiB != 0.0; (void != "") != wantVoid {
				t.Errorf("void %q, want a void: %v", void, wantVoid)
			}
		})
	}
	if why := bpServerSwap(nil).Void(); !strings.Contains(why, "no memory record") {
		t.Errorf("a cell with no memory record: %q, want a void saying so", why)
	}
}

// TestBPStopSwapWatch: a harness that ends its own cell takes the void from the server's swap or from the watch's kill, and
// writes it where bench-peer-grade reads it; system swap growth alone leaves the cell standing.
func TestBPStopSwapWatch(t *testing.T) {
	grew := func(killMB string) *bpSwapWatch {
		reads := 0
		w := newBPSwapWatch(func() *float64 { reads++; v := float64(min(reads-1, 1)) * 500; return &v },
			func() (*float64, *float64) { return nil, nil }, map[string]string{"BENCH_SWAP_KILL_MB": killMB})
		w.pgid, w.killFn = 1, func(int) {}
		return w
	}
	clean, swapped := map[string]any{"server_swap_peak_mib": 0.0}, map[string]any{"server_swap_peak_mib": 3.0}
	for _, tc := range []struct {
		name, killMB string
		mem          map[string]any
		want         string
	}{
		{"system swap grew", "", clean, ""},
		{"server swapped", "", swapped, "the server swapped 3.0 MiB"},
		{"server unread", "", nil, "server swap unreadable"},
		{"watch killed the server", "100", clean, "server killed"},
	} {
		rec, void := bpStopSwapWatch(grew(tc.killMB), tc.mem)
		stamped, _ := rec["swap_void"].(string)
		if void != stamped || (tc.want == "") != (void == "") || !strings.Contains(void, tc.want) || rec["swap_growth_mb"] != 500.0 {
			t.Errorf("%s: void %q, record %v; want a void naming %q and 500 MB of system growth recorded", tc.name, void, rec, tc.want)
		}
	}
}

// bpScriptedMem is a memory source a test moves by hand.
type bpScriptedMem struct {
	tree   []bpProc
	host   map[int]int64
	device map[int]int64
	devErr error
}

func (m *bpScriptedMem) source() bpMemSource {
	return bpMemSource{
		HostKind:   "fake",
		Tree:       func(int) []bpProc { return m.tree },
		HostPeak:   func(pid int) (int64, int64, bool) { kb, ok := m.host[pid]; return kb, 0, ok },
		DeviceKind: "fake device",
		Device:     func() (map[int]int64, error) { return m.device, m.devErr },
	}
}

// TestBPMemWatch_peaks: the host figure is the tree's sum at the last read with each process at its highest reading, the
// device figure is the highest sample of the tree's own processes, and a helper that exited before the first run is
// listed without failing the reading.
func TestBPMemWatch_peaks(t *testing.T) {
	m := &bpScriptedMem{
		tree:   []bpProc{{10, "srv"}, {11, "runner"}, {12, "probe"}},
		host:   map[int]int64{10: 1024, 11: 4096, 12: 512},
		device: map[int]int64{10: 100, 11: 3000, 77: 22},
	}
	w := newBPMemWatch(m.source(), 10)
	w.sample()
	m.tree = m.tree[:2]
	w.Mark()
	m.device = map[int]int64{10: 100, 11: 2000, 77: -1}
	m.host[11] = 2048
	w.Mark()
	rec := w.Finish()
	if rec["host_peak_mib"] != 5.0 || !reflect.DeepEqual(rec["host_peak_mib_runs"], []any{5.0, 5.0}) || rec["host_error"] != nil {
		t.Errorf("host: %v runs %v error %v; want 5 MiB at every read: a process's peak never falls", rec["host_peak_mib"], rec["host_peak_mib_runs"], rec["host_error"])
	}
	if rec["device_peak_mib"] != int64(3100) || !reflect.DeepEqual(rec["device_peak_mib_runs"], []any{int64(3100), int64(3100)}) || rec["device_error"] != nil {
		t.Errorf("device: %v runs %v error %v; want 3100 throughout: the tree's processes at their highest sample, and another process's memory, attributed or not, left out",
			rec["device_peak_mib"], rec["device_peak_mib_runs"], rec["device_error"])
	}
	gone, _ := rec["host_gone"].([]map[string]any)
	if len(gone) != 1 || gone[0]["pid"] != 12 || gone[0]["during_runs"] != false {
		t.Errorf("host_gone = %v, want the helper that exited before the first run, listed as that", gone)
	}
}

// TestBPMemWatch_incompleteReadingsAreErrors: a reading that is not whole gives an error and no figure. The cases are a
// process seen during the runs that exited before the last read (at the end of a run, or between two), a server gone at
// the last read, a tree that never
// appeared in the device's list, a device sample that failed among good ones, and a tree process the driver could not
// attribute.
func TestBPMemWatch_incompleteReadingsAreErrors(t *testing.T) {
	scripted := func() *bpScriptedMem {
		return &bpScriptedMem{
			tree:   []bpProc{{10, "srv"}, {11, "runner"}},
			host:   map[int]int64{10: 1024, 11: 4096},
			device: map[int]int64{10: 100, 11: 3000},
		}
	}

	m := scripted()
	w := newBPMemWatch(m.source(), 10)
	w.Mark()
	m.tree = m.tree[:1]
	w.Mark()
	rec := w.Finish()
	if e, _ := rec["host_error"].(string); !strings.Contains(e, "seen during the runs: 11 runner (4 MiB at its last read)") || rec["host_peak_mib"] != nil ||
		rec["host_lower_bound_mib"] != 5.0 || !reflect.DeepEqual(rec["host_peak_mib_runs"], []any{nil, nil}) {
		t.Errorf("a runner that exited after a run: error %q, figure %v, lower bound %v, runs %v; want the error naming it, no figure, a 5 MiB lower bound and no run readings",
			e, rec["host_peak_mib"], rec["host_lower_bound_mib"], rec["host_peak_mib_runs"])
	}

	m = scripted()
	w = newBPMemWatch(m.source(), 10)
	w.Measure()
	m.tree = append(m.tree, bpProc{12, "runner"})
	m.host[12] = 2048
	w.sample()
	m.tree = m.tree[:2]
	w.Mark()
	rec = w.Finish()
	if e, _ := rec["host_error"].(string); !strings.Contains(e, "12 runner (2 MiB at its last read)") || rec["host_peak_mib"] != nil || rec["host_lower_bound_mib"] != 7.0 {
		t.Errorf("a runner that started and exited between two runs: error %q, figure %v, lower bound %v; want the error naming it, no figure and a 7 MiB lower bound",
			e, rec["host_peak_mib"], rec["host_lower_bound_mib"])
	}

	m = scripted()
	w = newBPMemWatch(m.source(), 10)
	w.Mark()
	m.tree = nil
	rec = w.Finish()
	if e, _ := rec["host_error"].(string); e == "" || rec["host_peak_mib"] != nil {
		t.Errorf("a server gone before the last read: host_error %q, host_peak_mib %v; want an error and no figure", e, rec["host_peak_mib"])
	}

	m = scripted()
	m.device = map[int]int64{77: 22}
	w = newBPMemWatch(m.source(), 10)
	w.Mark()
	rec = w.Finish()
	if e, _ := rec["device_error"].(string); !strings.Contains(e, "did not run on the card") || rec["device_peak_mib"] != nil ||
		!reflect.DeepEqual(rec["device_peak_mib_runs"], []any{nil}) {
		t.Errorf("a tree that never appeared on the card: error %q, figure %v, runs %v; want an error and no figure, never 0", e, rec["device_peak_mib"], rec["device_peak_mib_runs"])
	}

	m = scripted()
	w = newBPMemWatch(m.source(), 10)
	w.Mark()
	m.devErr = errors.New("nvidia-smi: no answer in 5s")
	w.sample()
	m.devErr = nil
	w.Mark()
	rec = w.Finish()
	if e, _ := rec["device_error"].(string); !strings.Contains(e, "1 of 4 samples failed") || !strings.Contains(e, "no answer in 5s") || rec["device_peak_mib"] != nil ||
		rec["device_peak_seen_mib"] != int64(3100) || !reflect.DeepEqual(rec["device_peak_mib_runs"], []any{nil, nil}) {
		t.Errorf("one failed sample among four: error %q, figure %v, seen %v, runs %v; want the error, no figure, and what was seen kept apart",
			e, rec["device_peak_mib"], rec["device_peak_seen_mib"], rec["device_peak_mib_runs"])
	}

	m = scripted()
	m.device = map[int]int64{10: 100, 11: -1}
	w = newBPMemWatch(m.source(), 10)
	w.Mark()
	rec = w.Finish()
	if e, _ := rec["device_error"].(string); !strings.Contains(e, "could not attribute memory to process 11 (runner)") || rec["device_peak_mib"] != nil {
		t.Errorf("a tree process the driver could not attribute: error %q, figure %v; want the error naming it and no figure", e, rec["device_peak_mib"])
	}
}
