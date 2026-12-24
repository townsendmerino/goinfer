package main

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestVoidRule_StartSwapEndAndPeak(t *testing.T) {
	fPtr := func(v float64) *float64 { return &v }
	bPtr := func(v bool) *bool { return &v }

	// Start void rules.
	snap := map[string]any{"ncores": 8, "load1": 2.0, "available_mb": 10000.0, "swap_mb": 100.0}
	if why := vrStartVoid(snap, 8000, nil, false); why != "" {
		t.Fatalf("clean start voided: %s", why)
	}
	if why := vrStartVoid(map[string]any{"ncores": 8, "load1": 4.5, "available_mb": 10000.0}, 8000, nil, false); !strings.Contains(why, "above half of 8 cores") {
		t.Fatalf("high load: %q", why)
	}
	if why := vrStartVoid(map[string]any{"ncores": 8, "load1": 3.5, "available_mb": 10000.0}, 8000, fPtr(3.0), false); !strings.Contains(why, "above the cap 3") {
		t.Fatalf("explicit cap: %q", why)
	}
	if why := vrStartVoid(map[string]any{"ncores": 8, "load1": nil, "available_mb": 10000.0}, 8000, nil, false); why != "load average unreadable" {
		t.Fatalf("unreadable load: %q", why)
	}
	if why := vrStartVoid(map[string]any{"ncores": 8, "load1": 1.0, "available_mb": 5000.0}, 8000, nil, false); !strings.Contains(why, "below the fit need 8000 MB") {
		t.Fatalf("low avail: %q", why)
	}
	if why := vrStartVoid(map[string]any{"ncores": 8, "load1": 1.0, "available_mb": nil}, 8000, nil, false); why != "available memory unreadable" {
		t.Fatalf("unreadable avail: %q", why)
	}
	if why := vrStartVoid(map[string]any{"ncores": 8, "load1": 1.0, "available_mb": nil}, 8000, nil, true); why != "" {
		t.Fatalf("allow_unreadable_memory should pass: %q", why)
	}
	if why := vrStartVoid(map[string]any{"ncores": 8, "load1": 1.0, "available_mb": 10000.0, "pressure_level": "critical"}, 8000, nil, false); !strings.Contains(why, "critical") {
		t.Fatalf("critical pressure start: %q", why)
	}

	// The server's own swap is the verdict: zero stands, any above it voids, and no reading voids.
	zero := vrServerSwap{Kind: "test"}
	if why := zero.Void(); why != "" {
		t.Fatalf("zero swap: %q", why)
	}
	if why := (vrServerSwap{MiB: 0.0039, Kind: "test"}).Void(); why != "the server swapped 0.0039 MiB (test): void" {
		t.Fatalf("a page of swap: %q", why)
	}
	if why := (vrServerSwap{Err: "gone"}).Void(); why != "server swap unreadable (gone): void" {
		t.Fatalf("unreadable swap: %q", why)
	}

	// What the rest of the system did is context: swap growth, a spike freed before the end, swap I/O, memory stalls and
	// critical pressure are all in the record and the line, and none is in the verdict.
	start := map[string]any{"ncores": 8, "need_mb": 4000.0, "swap_mb": 100.0, "swapin_mb": 1.0, "swapout_mb": 2.0,
		"psi_full_total_us": 5000.0, "cgroup_psi_full_total_us": 5000.0, "t_epoch": 1000.0}
	busy := map[string]any{"load1": 1.0, "available_mb": 8000.0, "swap_mb": 100.0, "swapin_mb": 3.5, "swapout_mb": 7.0,
		"psi_full_total_us": 25000.0, "cgroup_psi_full_total_us": 35000.0, "pressure_level": "critical"}
	if why := vrEndVoid(start, busy, zero, map[string]string{}, nil, nil); why != "" {
		t.Fatalf("a busy system voided a cell whose server swapped nothing: %q", why)
	}
	rec, line, moved := vrSystemContext(start, busy, 112.5)
	wantLine := "system swap (recorded, never a void): grew +12.5 MB, swap-ins +2.5 MB, swap-outs +5.0 MB, " +
		"memory stalls +20.0 ms, cgroup memory stalls +30.0 ms, kernel memory pressure critical at the end"
	if !moved || line != wantLine || rec["system_swap_growth_mb"] != 12.5 || rec["system_swapin_mb"] != 2.5 || rec["system_swapout_mb"] != 5.0 {
		t.Fatalf("system context %v moved=%v\n got %q\nwant %q", rec, moved, line, wantLine)
	}
	if _, line, moved := vrSystemContext(start, start, nil); moved || !strings.Contains(line, "grew +0 MB") {
		t.Fatalf("a still system: moved=%v %q", moved, line)
	}
	if rec, line, moved := vrSystemContext(map[string]any{}, busy, nil); !moved || rec["system_swap_growth_mb"] != nil || !strings.Contains(line, "grew unreadable") {
		t.Fatalf("an unreadable system: moved=%v %v %q", moved, rec, line)
	}

	// The bars that used to be set on system swap are named and do nothing.
	for _, k := range []string{"BENCH_SWAP_VOID_MB", "BENCH_SWAPIN_VOID_MB", "BENCH_SWAPOUT_VOID_MB"} {
		t.Setenv(k, "")
	}
	if got := vrIgnoredBars(); got != "" {
		t.Fatalf("no bar set: %q", got)
	}
	t.Setenv("BENCH_SWAPIN_VOID_MB", "1")
	if got := vrIgnoredBars(); !strings.HasPrefix(got, "BENCH_SWAPIN_VOID_MB set and ignored") {
		t.Fatalf("a bar set: %q", got)
	}
	if why := vrEndVoid(start, busy, zero, nil, nil, nil); why != "" {
		t.Fatalf("a system swap-in bar still voids: %q", why)
	}

	// The readings a cell's end still needs.
	if why := vrEndVoid(start, map[string]any{"load1": nil, "available_mb": 8000.0}, zero, map[string]string{}, nil, nil); !strings.Contains(why, "load average unreadable at the cell's end") {
		t.Fatalf("end load unreadable: %q", why)
	}
	if why := vrEndVoid(start, map[string]any{"load1": 1.0, "available_mb": nil}, zero, map[string]string{}, nil, nil); !strings.Contains(why, "available memory unreadable at the cell's end") {
		t.Fatalf("end available memory unreadable: %q", why)
	}
	said := ""
	if why := vrEndVoid(start, map[string]any{"load1": 1.0, "available_mb": nil}, zero, map[string]string{}, bPtr(true), func(m string) { said = m }); why != "" || !strings.Contains(said, "BENCH_ALLOW_NO_FREE_MEM=1") {
		t.Fatalf("end allow unreadable mem: why=%q said=%q", why, said)
	}

	// peak_since & peak_file_is_final.
	samples := []any{[]any{990.0, 500.0}, []any{1000.0, 100.0}, []any{1010.0, 120.0}}
	if pk, ok := vrPeakSince(samples, 1000.0); !ok || pk != 120.0 {
		t.Fatalf("peak_since = (%v, %v), want (120, true)", pk, ok)
	}
	if _, ok := vrPeakSince(samples, 2000.0); ok {
		t.Fatal("peak_since after all samples should be false")
	}
	if !vrPeakFileIsFinal(map[string]any{"unreadable": false, "samples": samples}, 1010.0) {
		t.Fatal("last sample at t0 should be final")
	}
	if vrPeakFileIsFinal(map[string]any{"unreadable": false, "samples": samples}, 1020.0) {
		t.Fatal("last sample before t0 should not be final")
	}
	if !vrPeakFileIsFinal(map[string]any{"unreadable": true, "t_written": 1050.0}, 1020.0) {
		t.Fatal("unreadable file written after t0 should be final")
	}

	// SwapSampler.
	vals := []*float64{fPtr(10.0), fPtr(25.5), fPtr(12.0)}
	idx := 0
	s := newVRSwapSampler(func() *float64 {
		v := vals[idx]
		if idx+1 < len(vals) {
			idx++
		}
		return v
	}, 0.05, nil)
	s.Sample()
	s.Sample()
	res := s.Stop()
	if res["unreadable"] != false || res["peak_mb"] != 25.5 || res["peak_growth_mb"] != 15.5 {
		t.Fatalf("sampler result = %+v", res)
	}
	s.Observe(fPtr(math.NaN()), nil)
	if res2 := s.Result(); res2["unreadable"] != true || res2["peak_mb"] != nil {
		t.Fatalf("NaN observation should mark unreadable: %+v", res2)
	}

	// Atomic write + wait_ready + snapshot CLI.
	p := filepath.Join(t.TempDir(), "ready.json")
	if err := vrWriteJSONAtomic(p, map[string]any{"base_mb": 42.0}); err != nil {
		t.Fatal(err)
	}
	if got := vrWaitReady(p, 1.0, 0.01); got == nil || got["base_mb"] != 42.0 {
		t.Fatalf("wait_ready = %+v", got)
	}
	if got := vrReadJSONRetry(filepath.Join(t.TempDir(), "missing.json"), 2, time.Millisecond, nil); got != nil {
		t.Fatalf("missing file should return nil: %+v", got)
	}
	var out, errOut bytes.Buffer
	if rc := runVoidRuleIO([]string{"snapshot"}, &out, &errOut); rc != 0 {
		t.Fatalf("snapshot rc=%d err=%s", rc, errOut.String())
	}
	var snapOut map[string]any
	if err := json.Unmarshal(out.Bytes(), &snapOut); err != nil || snapOut["ncores"] == nil {
		t.Fatalf("snapshot output invalid: %q", out.String())
	}
}

// TestVRServerWatch follows a runner: the watcher starts with no server, or with the pid file an earlier cell left, then reads
// the server once its pid appears, and keeps what it read when the server is stopped before it is.
func TestVRServerWatch(t *testing.T) {
	pidFile := filepath.Join(t.TempDir(), "server.pid")
	swapKB := map[int]int64{} // the live processes
	w := &vrServerWatch{pidFile: pidFile, src: bpMemSource{SwapKind: "test",
		Tree:     func(root int) []bpProc { return []bpProc{{PID: root, Name: "server"}} },
		HostPeak: func(pid int) (int64, int64, bool) { kb, ok := swapKB[pid]; return 1024, kb, ok },
	}}
	step := func(when, pid, wantErr string, wantMiB float64) {
		t.Helper()
		if pid != "" {
			if err := os.WriteFile(pidFile, []byte(pid+"\n"), 0o644); err != nil {
				t.Fatal(err)
			}
		}
		w.Sample()
		if got := w.Swap(); got.MiB != wantMiB || !strings.Contains(got.Err, wantErr) || (wantErr == "") != (got.Err == "") {
			t.Errorf("%s: %+v, want %v MiB and an error naming %q", when, got, wantMiB, wantErr)
		}
	}
	step("before the runner wrote a pid", "", "no server pid ever appeared in "+pidFile, 0)
	step("an earlier cell's pid", "41", "process 41 was never read", 0)
	swapKB[42] = 0
	step("the server is up", "42", "", 0)
	swapKB[42] = 2048
	step("the server swapped", "", "", 2)
	delete(swapKB, 42)
	step("the server was stopped", "", "", 2)
	if got := (&vrServerWatch{}).Swap(); !strings.Contains(got.Err, "--server-pid-file") {
		t.Errorf("a watcher given no pid file: %+v, want an error naming the flag", got)
	}
}

func TestJobMem_SampleAndSlice(t *testing.T) {
	if got := jmSlice("0::/user.slice/user-1000.slice/session-2.scope"); got != "/user.slice/user-1000.slice" {
		t.Fatalf("jmSlice = %q", got)
	}
	if got := jmSlice("0::/system.slice/foo.service"); got != "/system.slice/foo.service" {
		t.Fatalf("jmSlice non-user = %q", got)
	}

	tmp := t.TempDir()
	proc := filepath.Join(tmp, "proc")
	cg := filepath.Join(tmp, "cgroup")
	writeF := func(p, body string) {
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	// Fake process tree: 100 (job) -> 101 (goinfer-serve) -> 102 (child helper), plus 103 (unrelated).
	writeF(filepath.Join(proc, "100/stat"), "100 (bash) S 1 100\n")
	writeF(filepath.Join(proc, "100/cgroup"), "0::/user.slice/user-1000.slice/session-1.scope\n")
	writeF(filepath.Join(proc, "101/stat"), "101 (goinfer-serve) S 100 100\n")
	writeF(filepath.Join(proc, "101/cmdline"), "/usr/local/bin/goinfer-serve\x00--port\x008080\x00")
	writeF(filepath.Join(proc, "101/status"), "VmSwap:\t10 kB\nVmRSS:\t200 kB\nRssAnon:\t150 kB\nRssShmem:\t10 kB\nRssFile:\t40 kB\n")
	writeF(filepath.Join(proc, "102/stat"), "102 (worker) S 101 100\n")
	writeF(filepath.Join(proc, "102/status"), "VmSwap:\t5 kB\nVmRSS:\t100 kB\n")
	writeF(filepath.Join(proc, "103/stat"), "103 (other) S 100 100\n")
	writeF(filepath.Join(proc, "103/status"), "VmSwap:\t999 kB\nVmRSS:\t999 kB\n")
	writeF(filepath.Join(proc, "meminfo"), "SwapTotal: 1000 kB\nSwapFree: 800 kB\nMemAvailable: 5000 kB\n")
	writeF(filepath.Join(cg, "user.slice/user-1000.slice/memory.current"), "123456\n")
	writeF(filepath.Join(cg, "user.slice/user-1000.slice/memory.events"), "low 0\nhigh 2\nmax 1\noom 0\n")

	row := jmSample(100, proc, cg, "")
	if row["servers"] != "101" || row["VmSwap"] != "15360" || row["VmRSS"] != "307200" ||
		row["sys_swap_used"] != "204800" || row["MemAvailable"] != "5120000" ||
		row["slice"] != "/user.slice/user-1000.slice" || row["slice_current"] != "123456" || row["slice_high"] != "2" {
		t.Fatalf("unexpected row: %+v", row)
	}
}
