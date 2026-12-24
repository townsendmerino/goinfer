package main

import (
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"os/signal"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"
)

const (
	vrRetryRC    = 75
	vrSwapVoidRC = 76
	vrWaitFailRC = 77
)

func vrSwapUsedMB() *float64 {
	used, ok := probe.SwapUsed()
	if !ok {
		return nil
	}
	v := float64(used) / (1 << 20)
	return &v
}

func vrSwapIOMB() (*float64, *float64) {
	inB, outB, ok := probe.SwapIOBytes()
	if !ok {
		return nil, nil
	}
	inMB := float64(inB) / (1 << 20)
	outMB := float64(outB) / (1 << 20)
	return &inMB, &outMB
}

func vrHostmemMB() (availMB, reclMB *float64) {
	r, ok := probe.Read()
	if !ok {
		return nil, nil
	}
	a := float64(r.Available >> 20)
	rc := float64(r.Reclaimable >> 20)
	return &a, &rc
}

func vrSnapshot() map[string]any {
	swap := vrSwapUsedMB()
	tEpoch := float64(time.Now().UnixNano()) / 1e9
	swapin, swapout := vrSwapIOMB()
	avail, recl := vrHostmemMB()
	var load1 any
	if l, ok := vrReadLoad1(); ok {
		load1 = l
	}
	snap := map[string]any{
		"t":              time.Now().Format("2006-01-02 15:04:05"),
		"t_epoch":        tEpoch,
		"load1":          load1,
		"ncores":         runtime.NumCPU(),
		"available_mb":   vrFloatOrNil(avail),
		"reclaimable_mb": vrFloatOrNil(recl),
		"swap_mb":        vrFloatOrNil(swap),
		"swapin_mb":      vrFloatOrNil(swapin),
		"swapout_mb":     vrFloatOrNil(swapout),
	}
	if p, ok := probe.ReadPressure(); ok {
		if p.Level != probe.PressureUnknown {
			snap["pressure_level"] = p.Level.String()
		}
		if p.PSIKnown {
			snap["psi_some_total_us"] = float64(p.PSISomeTotalUS)
			snap["psi_full_total_us"] = float64(p.PSIFullTotalUS)
		}
		if p.CgroupPSIKnown {
			snap["cgroup_psi_full_total_us"] = float64(p.CgroupPSIFullTotalUS)
		}
	}
	return snap
}

func vrFloatOrNil(p *float64) any {
	if p == nil {
		return nil
	}
	return *p
}

func vrNum(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return 0, false
		}
		return x, true
	case int:
		return float64(x), true
	case int64:
		return float64(x), true
	case json.Number:
		f, err := x.Float64()
		if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
			return 0, false
		}
		return f, true
	default:
		return 0, false
	}
}

func vrWriteJSONAtomic(path string, obj any) error {
	b, err := json.Marshal(obj)
	if err != nil {
		return err
	}
	tmp := fmt.Sprintf("%s.tmp%d", path, os.Getpid())
	f, err := os.OpenFile(tmp, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}
	if _, err := f.Write(b); err != nil {
		_ = f.Close()
		return err
	}
	_ = f.Sync()
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func vrWaitReady(path string, timeoutS, pollS float64) map[string]any {
	if pollS <= 0 {
		pollS = 0.05
	}
	deadline := time.Now().Add(time.Duration(timeoutS * float64(time.Second)))
	for {
		if b, err := os.ReadFile(path); err == nil {
			var obj map[string]any
			if json.Unmarshal(b, &obj) == nil && obj != nil {
				return obj
			}
		}
		if !time.Now().Before(deadline) {
			return nil
		}
		time.Sleep(time.Duration(pollS * float64(time.Second)))
	}
}

func vrStartVoid(snap map[string]any, needMB float64, capPtr *float64, allowUnreadableMem bool) string {
	ncores, hasCores := vrNum(snap["ncores"])
	load1, hasLoad := vrNum(snap["load1"])
	avail, hasAvail := vrNum(snap["available_mb"])

	var capVal float64
	hasCap := false
	if capPtr != nil {
		capVal = *capPtr
		hasCap = true
	} else if hasCores && ncores > 0 {
		capVal = ncores / 2
		hasCap = true
	}
	if hasCap {
		if !hasLoad {
			return "load average unreadable"
		}
		if load1 > capVal {
			if hasCores && ncores > 0 && capVal == ncores/2 {
				return fmt.Sprintf("load %.2f above half of %.0f cores", load1, ncores)
			}
			return fmt.Sprintf("load %.2f above the cap %g", load1, capVal)
		}
	}
	if needMB > 0 {
		if !hasAvail {
			if allowUnreadableMem {
				return ""
			}
			return "available memory unreadable"
		}
		if avail < needMB {
			return fmt.Sprintf("available memory %g MB below the fit need %.0f MB", avail, needMB)
		}
	}
	if lvl, _ := snap["pressure_level"].(string); lvl == "critical" {
		return "kernel memory pressure is critical"
	}
	return ""
}

func vrFmtMB(x float64) string {
	if x >= 1 {
		return fmt.Sprintf("%.1f", x)
	}
	return fmt.Sprintf("%.4g", x)
}

// vrServerSwap is the measured server's own swap over one cell: the only swap reading that voids it
// (docs/measurements/noise-registry.md §8). Kind says what was read, and Err why there is no reading.
type vrServerSwap struct {
	MiB       float64
	Kind, Err string
}

// Void is the verdict: any swap of the server's own voids, and so does a reading that is missing.
func (s vrServerSwap) Void() string {
	switch {
	case s.Err != "":
		return "server swap unreadable (" + s.Err + "): void"
	case s.MiB > 0:
		return fmt.Sprintf("the server swapped %s MiB (%s): void", vrFmtMB(s.MiB), s.Kind)
	}
	return ""
}

func (s vrServerSwap) mibOrNil() any {
	if s.Err != "" {
		return nil
	}
	return s.MiB
}

// vrSystemContext is what the whole system did over a cell: swap growth to the larger of its end and the watcher's peak
// peakVal, swap-ins, swap-outs and memory stalls. It is recorded and printed beside the verdict and is never part of it.
// moved is false when every reading was taken and none rose.
func vrSystemContext(start, end map[string]any, peakVal any) (rec map[string]any, line string, moved bool) {
	delta := func(key string, scale float64) any {
		a, aOK := vrNum(start[key])
		b, bOK := vrNum(end[key])
		if !aOK || !bOK {
			return nil
		}
		return max(b-a, 0) * scale
	}
	growth := delta("swap_mb", 1)
	if g, ok := vrNum(growth); ok {
		if p, pOK := vrNum(peakVal); pOK {
			base, _ := vrNum(start["swap_mb"])
			growth = max(g, p-base)
		}
	}
	rec = map[string]any{"system_swap_growth_mb": growth, "system_swapin_mb": delta("swapin_mb", 1), "system_swapout_mb": delta("swapout_mb", 1)}
	show := func(v any, unit string) string {
		f, ok := vrNum(v)
		moved = moved || !ok || f > 0
		if !ok {
			return "unreadable"
		}
		return "+" + vrFmtMB(f) + unit
	}
	line = fmt.Sprintf("system swap (recorded, never a void): grew %s, swap-ins %s, swap-outs %s",
		show(growth, " MB"), show(rec["system_swapin_mb"], " MB"), show(rec["system_swapout_mb"], " MB"))
	for _, c := range []struct{ key, out, what string }{
		{"psi_full_total_us", "memory_stall_ms", "memory stalls"},
		{"cgroup_psi_full_total_us", "cgroup_memory_stall_ms", "cgroup memory stalls"},
	} {
		if d := delta(c.key, 1e-3); d != nil {
			rec[c.out] = d
			line += ", " + c.what + " " + show(d, " ms")
		}
	}
	if lvl, _ := end["pressure_level"].(string); lvl == "critical" {
		moved = true
		line += ", kernel memory pressure critical at the end"
	}
	return rec, line, moved
}

// vrIgnoredBars names the system-swap bars set in the environment, which no verdict reads; empty when none is set.
func vrIgnoredBars() string {
	var set []string
	for _, k := range []string{"BENCH_SWAP_VOID_MB", "BENCH_SWAPIN_VOID_MB", "BENCH_SWAPOUT_VOID_MB"} {
		if strings.TrimSpace(os.Getenv(k)) != "" {
			set = append(set, k)
		}
	}
	if len(set) == 0 {
		return ""
	}
	return strings.Join(set, ", ") + " set and ignored: system swap never voids a cell, only the measured server's own swap does"
}

// vrEndVoid is why a finished cell is void, or empty: its server's own swap, or a load or available-memory reading that is
// missing at its end.
func vrEndVoid(start, end map[string]any, server vrServerSwap, env map[string]string, allowUnreadableMem *bool, say func(string)) string {
	if why := server.Void(); why != "" {
		return why
	}
	if nc, ok := vrNum(start["ncores"]); ok && nc > 0 {
		if _, hasLoad := vrNum(end["load1"]); !hasLoad {
			return "load average unreadable at the cell's end"
		}
	}
	if need, ok := vrNum(start["need_mb"]); ok && need > 0 {
		if _, hasAvail := vrNum(end["available_mb"]); !hasAvail {
			allow := false
			if allowUnreadableMem != nil {
				allow = *allowUnreadableMem
			} else if env != nil {
				allow = env["BENCH_ALLOW_NO_FREE_MEM"] == "1"
			} else {
				allow = os.Getenv("BENCH_ALLOW_NO_FREE_MEM") == "1"
			}
			if !allow {
				return "available memory unreadable at the cell's end"
			}
			if say != nil {
				say("BENCH_ALLOW_NO_FREE_MEM=1: no available-memory reading at the cell's end, so the memory term is skipped for this cell")
			}
		}
	}
	return ""
}

func vrPeakSince(samples any, t0 any) (float64, bool) {
	t0f, ok := vrNum(t0)
	if !ok {
		return 0, false
	}
	list, ok := samples.([]any)
	if !ok {
		return 0, false
	}
	have := false
	peak := 0.0
	for _, item := range list {
		pair, ok := item.([]any)
		if !ok || len(pair) < 2 {
			return 0, false
		}
		t, tOK := vrNum(pair[0])
		v, vOK := vrNum(pair[1])
		if !tOK || !vOK {
			return 0, false
		}
		if t >= t0f {
			if !have || v > peak {
				peak = v
				have = true
			}
		}
	}
	return peak, have
}

func vrPeakFileIsFinal(obj map[string]any, t0 any) bool {
	t0f, ok := vrNum(t0)
	if !ok {
		return true
	}
	if unr, _ := obj["unreadable"].(bool); unr {
		t, tOK := vrNum(obj["t_written"])
		return tOK && t >= t0f
	}
	list, ok := obj["samples"].([]any)
	if !ok || len(list) == 0 {
		return false
	}
	last, ok := list[len(list)-1].([]any)
	if !ok || len(last) < 1 {
		return false
	}
	t, tOK := vrNum(last[0])
	return tOK && t >= t0f
}

func vrReadJSONRetry(path string, tries int, delay time.Duration, okFn func(map[string]any) bool) map[string]any {
	if tries <= 0 {
		tries = 20
	}
	var last map[string]any
	for i := 0; i < tries; i++ {
		if b, err := os.ReadFile(path); err == nil {
			var obj map[string]any
			if json.Unmarshal(b, &obj) == nil && obj != nil {
				last = obj
				if okFn == nil || okFn(obj) {
					return obj
				}
			}
		}
		if i+1 < tries && delay > 0 {
			time.Sleep(delay)
		}
	}
	return last
}

type vrSwapSampler struct {
	read       func() *float64
	poll       time.Duration
	mu         sync.Mutex
	base       *float64
	peak       *float64
	unreadable bool
	n          int
	samples    [][]float64
	tStop      *float64
	stopCh     chan struct{}
	doneCh     chan struct{}
	started    bool
	also       func() // runs beside every sample the thread takes
}

func newVRSwapSampler(read func() *float64, pollS float64, base *float64) *vrSwapSampler {
	if read == nil {
		read = vrSwapUsedMB
	}
	if pollS <= 0 {
		pollS = 1.0
	}
	var baseCopy, peakCopy *float64
	if base != nil {
		b := *base
		p := *base
		baseCopy, peakCopy = &b, &p
	}
	return &vrSwapSampler{
		read:   read,
		poll:   time.Duration(pollS * float64(time.Second)),
		base:   baseCopy,
		peak:   peakCopy,
		stopCh: make(chan struct{}),
		doneCh: make(chan struct{}),
	}
}

func (s *vrSwapSampler) Sample() {
	t := float64(time.Now().UnixNano()) / 1e9
	v := s.read()
	s.Observe(v, &t)
}

func (s *vrSwapSampler) Observe(v *float64, t *float64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if v == nil || math.IsNaN(*v) || math.IsInf(*v, 0) {
		s.unreadable = true
		return
	}
	ts := float64(time.Now().UnixNano()) / 1e9
	if t != nil {
		ts = *t
	}
	s.n++
	s.samples = append(s.samples, []float64{ts, *v})
	if s.base == nil {
		b, p := *v, *v
		s.base, s.peak = &b, &p
	} else if *v > *s.peak {
		p := *v
		s.peak = &p
	}
}

func (s *vrSwapSampler) StartThread() {
	s.started = true
	go func() {
		defer close(s.doneCh)
		ticker := time.NewTicker(s.poll)
		defer ticker.Stop()
		for {
			select {
			case <-s.stopCh:
				return
			case <-ticker.C:
				s.Sample()
				if s.also != nil {
					s.also()
				}
			}
		}
	}()
}

func (s *vrSwapSampler) Stop() map[string]any {
	select {
	case <-s.stopCh:
	default:
		close(s.stopCh)
	}
	if s.started {
		select {
		case <-s.doneCh:
		case <-time.After(5 * time.Second):
		}
	}
	ts := float64(time.Now().UnixNano()) / 1e9
	s.mu.Lock()
	s.tStop = &ts
	s.mu.Unlock()
	s.Sample()
	return s.Result()
}

func (s *vrSwapSampler) Result() map[string]any {
	s.mu.Lock()
	defer s.mu.Unlock()
	tWritten := float64(time.Now().UnixNano()) / 1e9
	if s.tStop != nil {
		tWritten = *s.tStop
	}
	samplesAny := make([]any, len(s.samples))
	for i, pair := range s.samples {
		samplesAny[i] = []any{pair[0], pair[1]}
	}
	if s.base == nil || s.n == 0 || s.unreadable {
		return map[string]any{
			"base_mb":        vrFloatOrNil(s.base),
			"peak_mb":        nil,
			"peak_growth_mb": nil,
			"unreadable":     true,
			"samples":        samplesAny,
			"t_written":      tWritten,
		}
	}
	growth := math.Round((*s.peak-*s.base)*1000) / 1000
	return map[string]any{
		"base_mb":        *s.base,
		"peak_mb":        *s.peak,
		"peak_growth_mb": growth,
		"unreadable":     false,
		"samples":        samplesAny,
		"t_written":      tWritten,
	}
}

// vrServerWatch reads the measured server's own swap for `void-rule watch`. The watcher starts before the server does, so
// the pid comes from a file the runner writes once it has started the server. The file is read again at every sample, and a
// new pid replaces the old one: a file left by an earlier cell names a process that is gone.
type vrServerWatch struct {
	pidFile string
	src     bpMemSource

	mu    sync.Mutex
	pid   int
	tree  *bpMemWatch
	reads int
}

func (s *vrServerWatch) Sample() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.pidFile == "" {
		return
	}
	if b, err := os.ReadFile(s.pidFile); err == nil {
		if pid, err := strconv.Atoi(strings.TrimSpace(string(b))); err == nil && pid > 0 && pid != s.pid {
			s.pid, s.tree, s.reads = pid, newBPMemWatch(s.src, pid), 0
		}
	}
	if s.tree != nil {
		if _, ok := s.tree.sample(); ok {
			s.reads++
		}
	}
}

// Swap is the reading so far. A server that has exited since its last sample keeps it: a runner stops its server before
// its watcher.
func (s *vrServerWatch) Swap() vrServerSwap {
	s.mu.Lock()
	defer s.mu.Unlock()
	switch {
	case s.pidFile == "":
		return vrServerSwap{Err: vrNoServerGiven}
	case s.tree == nil:
		return vrServerSwap{Err: "no server pid ever appeared in " + s.pidFile}
	case s.reads == 0:
		return vrServerSwap{Err: fmt.Sprintf("process %d was never read", s.pid)}
	}
	return s.tree.serverSwap()
}

const vrNoServerGiven = "the watcher was given no server: start `void-rule watch` with --server-pid-file"

// vrWatchedServerSwap is the server's swap in a watcher's peak file, for a cell that started at t0.
func vrWatchedServerSwap(peak map[string]any, t0 any) vrServerSwap {
	server, given := peak["server"].(map[string]any)
	switch {
	case peak == nil:
		return vrServerSwap{Err: "the watcher's peak file never parsed"}
	case !vrPeakFileIsFinal(peak, t0):
		return vrServerSwap{Err: "the watcher's peak file has no sample at or after the start, so it is an earlier attempt's"}
	case !given:
		return vrServerSwap{Err: vrNoServerGiven}
	}
	s := vrServerSwap{}
	s.Kind, _ = server["kind"].(string)
	s.Err, _ = server["error"].(string)
	mib, ok := vrNum(server["swap_peak_mib"])
	if !ok && s.Err == "" {
		s.Err = "the watcher's peak file has no server figure"
	}
	s.MiB = mib
	return s
}

func runVoidRule(args []string) int {
	return runVoidRuleIO(args, os.Stdout, os.Stderr)
}

func runVoidRuleIO(args []string, out, errOut io.Writer) int {
	if len(args) == 0 {
		fmt.Fprintln(errOut, "usage: repotool void-rule <start|end|watch|wait|snapshot> [args...]")
		return 2
	}
	sub := args[0]
	rest := args[1:]
	switch sub {
	case "snapshot":
		b, _ := json.Marshal(vrSnapshot())
		fmt.Fprintln(out, string(b))
		return 0
	case "wait":
		readyFile := ""
		timeoutS := 10.0
		for i := 0; i < len(rest); i++ {
			switch rest[i] {
			case "--ready-file":
				if i+1 < len(rest) {
					i++
					readyFile = rest[i]
				}
			case "--timeout-s":
				if i+1 < len(rest) {
					i++
					timeoutS, _ = strconv.ParseFloat(rest[i], 64)
				}
			}
		}
		got := vrWaitReady(readyFile, timeoutS, 0.05)
		if got == nil {
			fmt.Fprintf(errOut, "void: the watcher never wrote %s\n", readyFile)
			return vrWaitFailRC
		}
		b, _ := json.Marshal(got)
		fmt.Fprintln(out, string(b))
		return 0
	case "watch":
		jsonOut, readyFile := "", ""
		server := &vrServerWatch{src: bpHostMemSource("")}
		pollS := 1.0
		for i := 0; i < len(rest); i++ {
			switch rest[i] {
			case "--json-out":
				if i+1 < len(rest) {
					i++
					jsonOut = rest[i]
				}
			case "--ready-file":
				if i+1 < len(rest) {
					i++
					readyFile = rest[i]
				}
			case "--server-pid-file":
				if i+1 < len(rest) {
					i++
					server.pidFile = rest[i]
				}
			case "--poll-s":
				if i+1 < len(rest) {
					i++
					pollS, _ = strconv.ParseFloat(rest[i], 64)
				}
			}
		}
		sigCh := make(chan os.Signal, 2)
		signal.Notify(sigCh, syscall.SIGTERM, syscall.SIGINT)
		sampler := newVRSwapSampler(nil, pollS, nil)
		sampler.Sample()
		if readyFile != "" {
			_ = vrWriteJSONAtomic(readyFile, map[string]any{"base_mb": vrFloatOrNil(sampler.base)})
		}
		sampler.also = server.Sample
		sampler.StartThread()
		<-sigCh
		signal.Stop(sigCh)
		res := sampler.Stop()
		server.Sample()
		swap := server.Swap()
		rec := map[string]any{"swap_peak_mib": swap.mibOrNil(), "kind": swap.Kind, "error": nil}
		if swap.Err != "" {
			rec["error"] = swap.Err
		}
		res["server"] = rec
		_ = vrWriteJSONAtomic(jsonOut, res)
		return 0
	case "start":
		return vrCmdStart(rest, out, errOut)
	case "end":
		return vrCmdEnd(rest, out, errOut)
	default:
		fmt.Fprintf(errOut, "void-rule: unknown subcommand %q\n", sub)
		return 2
	}
}

func vrCmdStart(args []string, out, errOut io.Writer) int {
	needMB := 0.0
	var loadCapPtr *float64
	needSource, jsonOut := "", ""
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "--need-mb":
			if i+1 < len(args) {
				i++
				needMB, _ = strconv.ParseFloat(args[i], 64)
			}
		case "--load-cap":
			if i+1 < len(args) {
				i++
				if v, err := strconv.ParseFloat(args[i], 64); err == nil {
					loadCapPtr = &v
				}
			}
		case "--need-source":
			if i+1 < len(args) {
				i++
				needSource = args[i]
			}
		case "--json-out":
			if i+1 < len(args) {
				i++
				jsonOut = args[i]
			}
		}
	}
	snap := vrSnapshot()
	allow := os.Getenv("BENCH_ALLOW_NO_FREE_MEM") == "1"
	if allow && needMB > 0 && snap["available_mb"] == nil {
		fmt.Fprintln(errOut, "BENCH_ALLOW_NO_FREE_MEM=1: no available-memory reading, so the memory term is skipped for this cell")
	}
	why := vrStartVoid(snap, needMB, loadCapPtr, allow)
	snap["need_mb"] = needMB
	if why == "" {
		snap["void"] = nil
	} else {
		snap["void"] = why
	}
	if needSource == "" {
		snap["need_source"] = nil
	} else {
		snap["need_source"] = needSource
	}
	snap["need_is_lower_bound"] = needSource == "file size"
	if jsonOut != "" {
		_ = vrWriteJSONAtomic(jsonOut, snap)
	}
	b, _ := json.Marshal(snap)
	fmt.Fprintln(out, string(b))
	if why != "" {
		fmt.Fprintln(errOut, "void: "+why)
		return vrRetryRC
	}
	return 0
}

func vrCmdEnd(args []string, out, errOut io.Writer) int {
	startJSON, peakJSON, jsonOut := "", "", ""
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "--start-json":
			if i+1 < len(args) {
				i++
				startJSON = args[i]
			}
		case "--peak-json":
			if i+1 < len(args) {
				i++
				peakJSON = args[i]
			}
		case "--json-out":
			if i+1 < len(args) {
				i++
				jsonOut = args[i]
			}
		}
	}
	snap := vrSnapshot()
	start := vrReadJSONRetry(startJSON, 20, 100*time.Millisecond, nil)
	why := ""
	if start == nil {
		start = map[string]any{}
		why = "the start file never parsed: void"
	}
	server := vrServerSwap{Err: "no --peak-json from a `void-rule watch` that was given --server-pid-file"}
	var peak any
	if peakJSON != "" {
		pk := vrReadJSONRetry(peakJSON, 20, 100*time.Millisecond, func(o map[string]any) bool {
			return vrPeakFileIsFinal(o, start["t_epoch"])
		})
		server = vrWatchedServerSwap(pk, start["t_epoch"])
		if p, ok := vrPeakSince(pk["samples"], start["t_epoch"]); ok {
			peak = p
		}
	}
	if why == "" {
		why = vrEndVoid(start, snap, server, nil, nil, func(m string) { fmt.Fprintln(errOut, m) })
	}
	system, line, _ := vrSystemContext(start, snap, peak)
	maps.Copy(snap, system)
	snap["server_swap_mib"], snap["server_swap_kind"], snap["server_swap_error"] = server.mibOrNil(), server.Kind, server.Err
	if why == "" {
		snap["void"] = nil
	} else {
		snap["void"] = why
	}
	if jsonOut != "" {
		_ = vrWriteJSONAtomic(jsonOut, snap)
	}
	b, _ := json.Marshal(snap)
	fmt.Fprintln(out, string(b))
	if why != "" {
		fmt.Fprintln(errOut, "void: "+why)
	}
	fmt.Fprintln(errOut, line)
	if bars := vrIgnoredBars(); bars != "" {
		fmt.Fprintln(errOut, bars)
	}
	if why != "" {
		return vrSwapVoidRC
	}
	return 0
}
