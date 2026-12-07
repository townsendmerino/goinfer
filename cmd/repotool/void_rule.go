package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"os/signal"
	"regexp"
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

var (
	vrVMStatPageRe    = regexp.MustCompile(`page size of (\d+) bytes`)
	vrVMStatSwapinRe  = regexp.MustCompile(`(?m)^Swapins:\s+(\d+)\.`)
	vrVMStatSwapoutRe = regexp.MustCompile(`(?m)^Swapouts:\s+(\d+)\.`)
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
	switch runtime.GOOS {
	case "darwin":
		out, err := exec.Command("vm_stat").Output()
		if err != nil {
			return nil, nil
		}
		text := string(out)
		pm := vrVMStatPageRe.FindStringSubmatch(text)
		if pm == nil {
			return nil, nil
		}
		pageBytes, err := strconv.ParseFloat(pm[1], 64)
		if err != nil {
			return nil, nil
		}
		readField := func(re *regexp.Regexp) *float64 {
			m := re.FindStringSubmatch(text)
			if m == nil {
				return nil
			}
			n, err := strconv.ParseFloat(m[1], 64)
			if err != nil {
				return nil
			}
			v := n * pageBytes / (1 << 20)
			return &v
		}
		return readField(vrVMStatSwapinRe), readField(vrVMStatSwapoutRe)
	case "linux":
		raw, err := os.ReadFile("/proc/vmstat")
		if err != nil {
			return nil, nil
		}
		counts := map[string]float64{}
		for _, line := range strings.Split(string(raw), "\n") {
			f := strings.Fields(line)
			if len(f) == 2 {
				if n, err := strconv.ParseFloat(f[1], 64); err == nil {
					counts[f[0]] = n * 4096 / (1 << 20)
				}
			}
		}
		var inP, outP *float64
		if v, ok := counts["pswpin"]; ok {
			inP = &v
		}
		if v, ok := counts["pswpout"]; ok {
			outP = &v
		}
		return inP, outP
	default:
		return nil, nil
	}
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
	return map[string]any{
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
	return ""
}

func vrFmtMB(x float64) string {
	if x >= 1 {
		return fmt.Sprintf("%.1f", x)
	}
	return fmt.Sprintf("%.4g", x)
}

func vrSwapVerdict(growthMB *float64, swapinMB, swapoutMB *float64, env map[string]string) string {
	getEnv := func(k string) string {
		if env != nil {
			return strings.TrimSpace(env[k])
		}
		return strings.TrimSpace(os.Getenv(k))
	}
	lim := getEnv("BENCH_SWAP_VOID_MB")
	inlim := getEnv("BENCH_SWAPIN_VOID_MB")
	outlim := getEnv("BENCH_SWAPOUT_VOID_MB")
	if growthMB == nil {
		return "swap unreadable: void"
	}
	if lim == "" && inlim == "" && outlim == "" {
		lim = "0"
	}
	if lim != "" {
		if v, err := strconv.ParseFloat(lim, 64); err == nil && *growthMB > v {
			return fmt.Sprintf("swap grew +%s MB during the cell (> %.0f MB): void", vrFmtMB(*growthMB), v)
		}
	}
	if inlim != "" {
		if swapinMB == nil {
			return "swap-in count unreadable: void"
		}
		if v, err := strconv.ParseFloat(inlim, 64); err == nil && *swapinMB > v {
			return fmt.Sprintf("swap-ins of %.2f MB during the cell (> %.0f MB): void", *swapinMB, v)
		}
	}
	if outlim != "" {
		if swapoutMB == nil {
			return "swap-out count unreadable: void"
		}
		if v, err := strconv.ParseFloat(outlim, 64); err == nil && *swapoutMB > v {
			return fmt.Sprintf("swap-outs of %.2f MB during the cell (> %.0f MB): void", *swapoutMB, v)
		}
	}
	return ""
}

func vrSwapVoid(start, end map[string]any, peakVal any, env map[string]string, peakRequired bool) string {
	given := peakVal != nil
	s, sOK := vrNum(start["swap_mb"])
	e, eOK := vrNum(end["swap_mb"])
	p, pOK := vrNum(peakVal)

	var growth *float64
	if sOK && eOK && !((peakRequired || given) && !pOK) {
		g := math.Max(e-s, 0.0)
		if pOK && p-s > g {
			g = p - s
		}
		growth = &g
	}
	delta := func(k string) *float64 {
		a, aOK := vrNum(start[k])
		b, bOK := vrNum(end[k])
		if !aOK || !bOK {
			return nil
		}
		d := b - a
		return &d
	}
	return vrSwapVerdict(growth, delta("swapin_mb"), delta("swapout_mb"), env)
}

func vrEndVoid(start, end map[string]any, peakVal any, peakRequired bool, env map[string]string, allowUnreadableMem *bool, say func(string)) string {
	if why := vrSwapVoid(start, end, peakVal, env, peakRequired); why != "" {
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
		sampler.StartThread()
		<-sigCh
		signal.Stop(sigCh)
		_ = vrWriteJSONAtomic(jsonOut, sampler.Stop())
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
	var peak any
	peakWhy := ""
	if start == nil {
		start = map[string]any{}
		peakWhy = "the start file never parsed"
	} else if peakJSON != "" {
		pk := vrReadJSONRetry(peakJSON, 20, 100*time.Millisecond, func(o map[string]any) bool {
			return vrPeakFileIsFinal(o, start["t_epoch"])
		})
		if pk == nil {
			peakWhy = "the watcher's peak file never parsed"
		} else if unr, _ := pk["unreadable"].(bool); unr {
			tw, twOK := vrNum(pk["t_written"])
			t0, t0OK := vrNum(start["t_epoch"])
			if twOK && t0OK && tw < t0 {
				peakWhy = "the watcher's peak file is an earlier attempt's (it lost a swap reading)"
			} else {
				peakWhy = "the watcher lost a swap reading"
			}
		} else if p, ok := vrPeakSince(pk["samples"], start["t_epoch"]); ok {
			peak = p
		} else {
			peakWhy = "the watcher's swap samples unusable (none at or after the start, or not numbers, or no start time)"
		}
	}
	why := vrEndVoid(start, snap, peak, peakJSON != "", nil, nil, func(m string) { fmt.Fprintln(errOut, m) })
	if why != "" && peakWhy != "" && strings.Contains(why, "swap unreadable") {
		why = fmt.Sprintf("%s (%s)", why, peakWhy)
	}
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
		return vrSwapVoidRC
	}
	return 0
}
