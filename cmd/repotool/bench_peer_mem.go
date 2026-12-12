package main

import (
	"fmt"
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
// kernel keeps, with what it has swapped out now where HasSwap says the platform reports that. Device is each process's
// device memory in MiB; it is nil for a cell whose backend has no device reading.
type bpMemSource struct {
	HostKind   string
	Tree       func(root int) []bpProc
	HostPeak   func(pid int) (peakKB, swapKB int64, ok bool)
	HasSwap    bool
	DeviceKind string
	Device     func() (map[int]int64, error)
}

const (
	bpMemHostLinux  = "linux: VmHWM summed over the server's process tree"
	bpMemHostDarwin = "darwin: peak phys_footprint summed over the server's process tree"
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
			HasSwap:  true,
		}
	case "darwin":
		src = bpMemSource{
			HostKind: bpMemHostDarwin,
			Tree:     func(root int) []bpProc { return bpParsePsTree(bpSh("ps", "-Ao", "pid=,ppid=,comm="), root) },
			HostPeak: func(pid int) (int64, int64, bool) {
				t, ok := probe.ReadTask(pid)
				return t.PhysFootprintPeak >> 10, 0, ok && t.PhysFootprintPeak > 0
			},
		}
	}
	if backend == "cuda" {
		src.DeviceKind = bpMemDeviceCUDA
		src.Device = func() (map[int]int64, error) {
			out, err := exec.Command("nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits").Output()
			if err != nil {
				return nil, fmt.Errorf("nvidia-smi: %w", err)
			}
			return bpParseNvidiaApps(string(out))
		}
	}
	return src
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
// "pid, MiB" line per compute process. A line whose memory is not a number (the driver prints [N/A] where it cannot
// attribute memory to a process) is an error, since a sum that skipped it would read low.
func bpParseNvidiaApps(text string) (map[int]int64, error) {
	out := map[int]int64{}
	for line := range strings.SplitSeq(text, "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		pidStr, memStr, ok := strings.Cut(line, ",")
		pid, err1 := strconv.Atoi(strings.TrimSpace(pidStr))
		mib, err2 := strconv.ParseInt(strings.TrimSpace(memStr), 10, 64)
		if !ok || err1 != nil || err2 != nil {
			return nil, fmt.Errorf("nvidia-smi: no per-process memory in %q", strings.TrimSpace(line))
		}
		out[pid] += mib
	}
	return out, nil
}

type bpMemProcReading struct {
	name   string
	peakKB int64
}

// bpMemWatch reads one server's memory over a cell. Start samples once a second while the cell runs: the device figure,
// whose peak only sampling can see, and the tree's swap. Mark records the peaks so far, at the end of a run. Finish takes
// the reading the peer refresh registers, the tree's peak host memory, and must be called while the server is still up:
// a process's high-water mark goes with the process.
type bpMemWatch struct {
	src   bpMemSource
	root  int
	every time.Duration

	mu         sync.Mutex
	seen       map[int]*bpMemProcReading
	alive      []int
	swapPeakKB int64
	devPeak    int64
	devSamples int
	devErr     string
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
		w.alive = append(w.alive, p.PID)
		hostKB += r.peakKB
		swapKB += swap
		devMiB += apps[p.PID]
		ok = ok || p.PID == w.root
	}
	w.swapPeakKB = max(w.swapPeakKB, swapKB)
	switch {
	case w.src.Device == nil:
	case devErr != nil:
		w.devErr = devErr.Error()
	default:
		w.devSamples++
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
			if w.src.Device != nil || w.src.HasSwap {
				w.sample()
			}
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

// Mark records, as one run's reading, the tree's peak host memory and the device peak up to now.
func (w *bpMemWatch) Mark() {
	hostKB, ok := w.sample()
	w.mu.Lock()
	defer w.mu.Unlock()
	var host, dev any
	if ok {
		host = bpKBToMiB(hostKB)
	}
	if w.devSamples > 0 {
		dev = w.devPeak
	}
	w.hostRuns = append(w.hostRuns, host)
	w.devRuns = append(w.devRuns, dev)
}

// Finish stops the sampling, reads the tree a last time and returns the cell's `mem` record. A process seen earlier that
// is gone by now is listed under host_gone and is not in host_peak_mib.
func (w *bpMemWatch) Finish() map[string]any {
	w.Stop()
	hostKB, ok := w.sample()
	w.mu.Lock()
	defer w.mu.Unlock()
	rec := map[string]any{
		"host_kind": w.src.HostKind, "host_peak_mib": nil, "host_peak_mib_runs": w.hostRuns,
		"server_swap_peak_mib": nil, "device_kind": nil, "device_peak_mib": nil,
	}
	if w.src.HostKind == "" {
		rec["host_kind"] = nil
		rec["host_error"] = "no per-process memory reading on " + runtime.GOOS
	} else if !ok {
		rec["host_error"] = "the server was gone before its memory was read"
	} else {
		rec["host_peak_mib"] = bpKBToMiB(hostKB)
		if w.src.HasSwap {
			rec["server_swap_peak_mib"] = bpKBToMiB(w.swapPeakKB)
		}
	}
	var procs, gone []map[string]any
	pids := make([]int, 0, len(w.seen))
	for pid := range w.seen {
		pids = append(pids, pid)
	}
	slices.Sort(pids)
	for _, pid := range pids {
		r := w.seen[pid]
		e := map[string]any{"pid": pid, "name": r.name, "peak_mib": bpKBToMiB(r.peakKB)}
		if slices.Contains(w.alive, pid) {
			procs = append(procs, e)
		} else {
			gone = append(gone, e)
		}
	}
	rec["host_procs"] = procs
	if len(gone) > 0 {
		rec["host_gone"] = gone
	}
	if w.src.Device != nil {
		rec["device_kind"] = w.src.DeviceKind
		rec["device_samples"] = w.devSamples
		rec["device_peak_mib_runs"] = w.devRuns
		if w.devSamples > 0 {
			rec["device_peak_mib"] = w.devPeak
		}
		if w.devErr != "" {
			rec["device_error"] = w.devErr
		}
	}
	return rec
}
