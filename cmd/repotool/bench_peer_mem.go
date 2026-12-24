package main

import (
	"cmp"
	"context"
	"fmt"
	"maps"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"
)

// bpProc is one process of an engine's tree.
type bpProc struct {
	PID  int
	Name string
}

// bpMemSource is how a cell reads its engine's memory on this machine. Tree lists the server and its descendants, since
// an engine may run its model in a child process. HostPeak is one process's peak host memory in kB, a high-water mark the
// kernel keeps, with its own swap in kB, -1 where that could not be read. SwapKind says what the swap figure is; empty is a
// platform with none. Device is each process's device memory in MiB, -1 where the driver could not attribute a process's
// memory; it is nil for a cell whose backend has no device reading.
type bpMemSource struct {
	HostKind   string
	Tree       func(root int) []bpProc
	HostPeak   func(pid int) (peakKB, swapKB int64, ok bool)
	SwapKind   string
	DeviceKind string
	Device     func() (map[int]int64, error)
}

// bpNvidiaSmiTimeout bounds one device sample.
const bpNvidiaSmiTimeout = 5 * time.Second

const (
	bpMemHostLinux  = "linux: VmHWM summed over the server's process tree"
	bpMemHostDarwin = "darwin: peak phys_footprint summed over the server's process tree"
	bpSwapLinux     = "linux: VmSwap summed over the server's process tree, sampled every 1 s"
	bpSwapDarwin    = "darwin: memory read back from disk swap (task_vm_info ledger_swapins) summed over the server's process tree; pages swapped out and not read back are not reported"
	bpMemDeviceCUDA = "nvidia-smi --query-compute-apps used_memory, summed over the server's process tree, sampled every 1 s"
)

// bpHostMemSource is the memory source of the machine the harness runs on, for a cell on backend. The peak-memory
// definitions are the peer refresh's (docs/measurements/peer-refresh-v0.27.0-2026-12/README.md, "What is new here").
func bpHostMemSource(backend string) bpMemSource {
	var src bpMemSource
	switch runtime.GOOS {
	case "linux":
		src = bpMemSource{
			HostKind: bpMemHostLinux,
			Tree:     func(root int) []bpProc { return bpLinuxTree("/proc", root) },
			HostPeak: func(pid int) (int64, int64, bool) { return bpLinuxHostPeak("/proc", pid) },
			SwapKind: bpSwapLinux,
		}
	case "darwin":
		src = bpMemSource{
			HostKind: bpMemHostDarwin,
			Tree:     func(root int) []bpProc { return bpParsePsTree(bpSh("ps", "-Ao", "pid=,ppid=,comm="), root) },
			HostPeak: func(pid int) (int64, int64, bool) {
				t, ok := probe.ReadTask(pid)
				swapKB := int64(-1)
				if t.SwapInsKnown {
					swapKB = t.SwapIns >> 10
				}
				return t.PhysFootprintPeak >> 10, swapKB, ok && t.PhysFootprintPeak > 0
			},
			SwapKind: bpSwapDarwin,
		}
	}
	if backend == "cuda" {
		src.DeviceKind = bpMemDeviceCUDA
		src.Device = bpNvidiaDevice("nvidia-smi", bpNvidiaSmiTimeout)
	}
	return src
}

// bpNvidiaDevice reads each compute process's device memory from nvidia-smi. A call that has not answered in timeout
// is an error, so a driver that hangs fails the reading instead of the session.
func bpNvidiaDevice(bin string, timeout time.Duration) func() (map[int]int64, error) {
	return func() (map[int]int64, error) {
		ctx, cancel := context.WithTimeout(context.Background(), timeout)
		defer cancel()
		cmd := exec.CommandContext(ctx, bin, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits")
		cmd.WaitDelay = time.Second
		out, err := cmd.Output()
		if ctx.Err() != nil {
			return nil, fmt.Errorf("nvidia-smi: no answer in %s", timeout)
		}
		if err != nil {
			return nil, fmt.Errorf("nvidia-smi: %w", err)
		}
		return bpParseNvidiaApps(string(out))
	}
}

// bpLinuxTree is root and its descendants under procRoot, by parent pid, each with its comm.
func bpLinuxTree(procRoot string, root int) []bpProc {
	pids := jmTree(root, jmChildren(procRoot))
	slices.Sort(pids)
	out := make([]bpProc, 0, len(pids))
	for _, p := range pids {
		comm, err := os.ReadFile(filepath.Join(procRoot, strconv.Itoa(p), "comm"))
		if err != nil {
			continue
		}
		out = append(out, bpProc{PID: p, Name: strings.TrimSpace(string(comm))})
	}
	return out
}

func bpLinuxHostPeak(procRoot string, pid int) (peakKB, swapKB int64, ok bool) {
	m, ok := probe.ReadProcMemoryAt(procRoot, pid)
	return m.HWMKB, m.SwapKB, ok && m.HWMKB > 0
}

// bpParsePsTree reads `ps -Ao pid=,ppid=,comm=` and returns root and its descendants, each named by its command's base name.
func bpParsePsTree(text string, root int) []bpProc {
	kids := map[int][]int{}
	names := map[int]string{}
	for line := range strings.SplitSeq(text, "\n") {
		f := strings.Fields(line)
		if len(f) < 3 {
			continue
		}
		pid, err1 := strconv.Atoi(f[0])
		ppid, err2 := strconv.Atoi(f[1])
		if err1 != nil || err2 != nil {
			continue
		}
		kids[ppid] = append(kids[ppid], pid)
		names[pid] = filepath.Base(strings.Join(f[2:], " "))
	}
	pids := jmTree(root, kids)
	slices.Sort(pids)
	out := make([]bpProc, 0, len(pids))
	for _, p := range pids {
		if name, ok := names[p]; ok {
			out = append(out, bpProc{PID: p, Name: name})
		}
	}
	return out
}

// bpParseNvidiaApps reads `nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits`: one
// "pid, MiB" line per compute process. A process whose memory the driver could not attribute ([N/A]) reads -1, so the
// caller can tell whether it is one of its own; any other line that is not a pid and a number is an error.
func bpParseNvidiaApps(text string) (map[int]int64, error) {
	out := map[int]int64{}
	for line := range strings.SplitSeq(text, "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		pidStr, memStr, ok := strings.Cut(line, ",")
		pid, err := strconv.Atoi(strings.TrimSpace(pidStr))
		if !ok || err != nil {
			return nil, fmt.Errorf("nvidia-smi: no per-process memory in %q", strings.TrimSpace(line))
		}
		memStr = strings.TrimSpace(memStr)
		mib, err := strconv.ParseInt(memStr, 10, 64)
		switch {
		case memStr == "[N/A]" || memStr == "N/A":
			out[pid] = -1
		case err != nil || mib < 0:
			return nil, fmt.Errorf("nvidia-smi: no per-process memory in %q", strings.TrimSpace(line))
		case out[pid] >= 0:
			out[pid] += mib
		}
	}
	return out, nil
}

// bpMemProcReading is one process of the tree: its highest peak read so far, and whether it was seen during the runs.
type bpMemProcReading struct {
	name   string
	peakKB int64
	inRuns bool
}

// bpMemWatch reads one server's memory over a cell. Start samples the tree once a second while the cell runs: which
// processes it has, their swap, and the device figure, whose peak only sampling can see. Measure says the timed runs
// begin, and Mark records the peaks so far at the end of a run. Finish takes the reading the peer refresh registers, the
// tree's peak host memory, and must be called while the server is still up: a process's high-water mark goes with the
// process. A reading that is not whole is an error with no figure: a process seen during the runs that exited before the
// last read, a device sample that failed, or a tree that never appeared in the device's list.
type bpMemWatch struct {
	src   bpMemSource
	root  int
	every time.Duration

	mu         sync.Mutex
	measuring  bool
	seen       map[int]*bpMemProcReading
	alive      []int
	swapPeakKB int64
	swapErr    string
	devPeak    int64
	devSamples int
	devFailed  int
	devErr     string
	devSeen    bool
	hostRuns   []any
	devRuns    []any

	started  bool
	stopOnce sync.Once
	stopCh   chan struct{}
	doneCh   chan struct{}
}

func newBPMemWatch(src bpMemSource, root int) *bpMemWatch {
	return &bpMemWatch{src: src, root: root, every: time.Second, seen: map[int]*bpMemProcReading{},
		stopCh: make(chan struct{}), doneCh: make(chan struct{})}
}

// sample reads the tree once and returns the sum of its processes' peaks in kB; ok is false when the server itself could
// not be read.
func (w *bpMemWatch) sample() (hostKB int64, ok bool) {
	if w.src.Tree == nil || w.src.HostPeak == nil {
		return 0, false
	}
	tree := w.src.Tree(w.root)
	var apps map[int]int64
	var devErr error
	if w.src.Device != nil {
		apps, devErr = w.src.Device()
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	w.alive = w.alive[:0]
	var swapKB, devMiB int64
	onCard := false
	for _, p := range tree {
		peak, swap, pok := w.src.HostPeak(p.PID)
		if !pok {
			continue
		}
		r := w.seen[p.PID]
		if r == nil {
			r = &bpMemProcReading{name: p.Name}
			w.seen[p.PID] = r
		}
		r.peakKB = max(r.peakKB, peak)
		r.inRuns = r.inRuns || w.measuring
		w.alive = append(w.alive, p.PID)
		hostKB += r.peakKB
		if swap < 0 {
			w.swapErr = fmt.Sprintf("process %d (%s) reported no swap figure", p.PID, p.Name)
		}
		swapKB += max(swap, 0)
		ok = ok || p.PID == w.root
		if mib, listed := apps[p.PID]; listed && mib < 0 && devErr == nil {
			devErr = fmt.Errorf("nvidia-smi could not attribute memory to process %d (%s)", p.PID, p.Name)
		} else if listed {
			onCard = true
			devMiB += mib
		}
	}
	w.swapPeakKB = max(w.swapPeakKB, swapKB)
	switch {
	case w.src.Device == nil:
	case devErr != nil:
		w.devFailed++
		w.devErr = devErr.Error()
	default:
		w.devSamples++
		w.devSeen = w.devSeen || onCard
		w.devPeak = max(w.devPeak, devMiB)
	}
	return hostKB, ok
}

func (w *bpMemWatch) Start() *bpMemWatch {
	w.started = true
	go func() {
		defer close(w.doneCh)
		t := time.NewTicker(w.every)
		defer t.Stop()
		for {
			w.sample()
			select {
			case <-w.stopCh:
				return
			case <-t.C:
			}
		}
	}()
	return w
}

// Stop ends the sampling without a reading, for a cell that failed.
func (w *bpMemWatch) Stop() {
	w.stopOnce.Do(func() { close(w.stopCh) })
	if w.started {
		select {
		case <-w.doneCh:
		case <-time.After(5 * time.Second):
		}
	}
}

func bpKBToMiB(kb int64) float64 { return math.Round(float64(kb)/1024*10) / 10 }

// Measure says the timed runs begin: a process seen from now on is part of them.
func (w *bpMemWatch) Measure() { w.measured() }

func (w *bpMemWatch) measured() (hostKB int64, ok bool) {
	w.mu.Lock()
	w.measuring = true
	w.mu.Unlock()
	return w.sample()
}

// Mark records, as one run's reading, the tree's peak host memory and the device peak up to now.
func (w *bpMemWatch) Mark() {
	hostKB, ok := w.measured()
	w.mu.Lock()
	defer w.mu.Unlock()
	var host, dev any
	if ok {
		host = bpKBToMiB(hostKB)
	}
	if w.devSeen && w.devFailed == 0 {
		dev = w.devPeak
	}
	w.hostRuns = append(w.hostRuns, host)
	w.devRuns = append(w.devRuns, dev)
}

// serverSwap is the most swap the tree held at one sample. It is not rounded: the bar is zero, and one page counts.
func (w *bpMemWatch) serverSwap() vrServerSwap {
	w.mu.Lock()
	defer w.mu.Unlock()
	s := vrServerSwap{Kind: w.src.SwapKind, Err: w.swapErr}
	if s.Kind == "" {
		s.Err = "no per-process swap reading on " + runtime.GOOS
	}
	if s.Err == "" {
		s.MiB = float64(w.swapPeakKB) / 1024
	}
	return s
}

// bpServerSwap is the server's own swap as a cell's memory record carries it.
func bpServerSwap(mem map[string]any) vrServerSwap {
	s := vrServerSwap{}
	s.Kind, _ = mem["server_swap_kind"].(string)
	mib, ok := vrNum(mem["server_swap_peak_mib"])
	if !ok {
		s.Err, _ = mem["server_swap_error"].(string)
		s.Err = cmp.Or(s.Err, "the cell has no memory record")
	}
	s.MiB = mib
	return s
}

// bpOwnSwapUnreadable is why this machine cannot give a process's own swap, tried on this process; empty when it can.
func bpOwnSwapUnreadable(src bpMemSource) string {
	w := newBPMemWatch(src, os.Getpid())
	if _, ok := w.sample(); !ok && src.SwapKind != "" {
		return "this process's own memory could not be read"
	}
	return w.serverSwap().Err
}

// Finish stops the sampling, reads the tree a last time and returns the cell's `mem` record. A process that is gone by
// now is listed under host_gone; one seen during the runs makes the host reading an error, with what was seen kept as
// host_lower_bound_mib.
func (w *bpMemWatch) Finish() map[string]any {
	w.Stop()
	hostKB, ok := w.sample()
	swap := w.serverSwap()
	if !ok && swap.Err == "" {
		swap.Err = "the server was gone before its swap was last read"
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	rec := map[string]any{
		"host_kind": w.src.HostKind, "host_peak_mib": nil, "host_peak_mib_runs": w.hostRuns,
		"server_swap_peak_mib": nil, "server_swap_kind": nil, "device_kind": nil, "device_peak_mib": nil,
	}
	if swap.Kind != "" {
		rec["server_swap_kind"] = swap.Kind
	}
	if swap.Err != "" {
		rec["server_swap_error"] = swap.Err
	} else {
		rec["server_swap_peak_mib"] = swap.MiB
	}
	var procs, gone []map[string]any
	var lostKB int64
	var lost []string
	pids := slices.Sorted(maps.Keys(w.seen))
	for _, pid := range pids {
		r := w.seen[pid]
		e := map[string]any{"pid": pid, "name": r.name, "peak_mib": bpKBToMiB(r.peakKB)}
		if slices.Contains(w.alive, pid) {
			procs = append(procs, e)
			continue
		}
		e["during_runs"] = r.inRuns
		gone = append(gone, e)
		if r.inRuns {
			lostKB += r.peakKB
			lost = append(lost, fmt.Sprintf("%d %s (%v MiB at its last read)", pid, r.name, bpKBToMiB(r.peakKB)))
		}
	}
	rec["host_procs"] = procs
	if len(gone) > 0 {
		rec["host_gone"] = gone
	}
	switch {
	case w.src.HostKind == "":
		rec["host_kind"] = nil
		rec["host_error"] = "no per-process memory reading on " + runtime.GOOS
	case !ok:
		rec["host_error"] = "the server was gone before its memory was read"
	case len(lost) > 0:
		rec["host_error"] = "exited before the last read, after being seen during the runs: " + strings.Join(lost, ", ")
		rec["host_lower_bound_mib"] = bpKBToMiB(hostKB + lostKB)
	default:
		rec["host_peak_mib"] = bpKBToMiB(hostKB)
	}
	if rec["host_peak_mib"] == nil {
		rec["host_peak_mib_runs"] = make([]any, len(w.hostRuns))
	}
	if w.src.Device != nil {
		rec["device_kind"] = w.src.DeviceKind
		rec["device_samples"] = w.devSamples
		rec["device_failed_samples"] = w.devFailed
		rec["device_peak_mib_runs"] = w.devRuns
		switch {
		case w.devFailed > 0:
			rec["device_error"] = fmt.Sprintf("%d of %d samples failed, so the peak may have been missed; the last: %s", w.devFailed, w.devFailed+w.devSamples, w.devErr)
		case !w.devSeen:
			rec["device_error"] = "no process of the server's tree appeared in the device's compute list: the engine did not run on the card"
		default:
			rec["device_peak_mib"] = w.devPeak
		}
		if rec["device_peak_mib"] == nil {
			rec["device_peak_mib_runs"] = make([]any, len(w.devRuns))
			if w.devSeen {
				rec["device_peak_seen_mib"] = w.devPeak
			}
		}
	}
	return rec
}
