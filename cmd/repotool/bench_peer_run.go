package main

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// ---- Machine state & void checks --------------------------------------------------------------

type bpCellResult struct {
	Rates  []float64
	Err    string
	Counts map[string]any
}

type bpStartCleanResult struct {
	Cell       bpCellResult
	Machine    map[string]any
	VoidStarts []map[string]any
}

func bpMachineState() map[string]any {
	avail, recl := vrHostmemMB()
	swapin, swapout := vrSwapIOMB()
	var laAny any
	if la := vrReadLoadAvg(); la != nil {
		laAny = la
	}
	m := map[string]any{
		"loadavg":        laAny,
		"available_mb":   vrFloatOrNil(avail),
		"ncores":         runtime.NumCPU(),
		"gpu":            bpGPUState(),
		"reclaimable_mb": vrFloatOrNil(recl),
		"swap_mb":        vrFloatOrNil(vrSwapUsedMB()),
		"swapin_mb":      vrFloatOrNil(swapin),
		"swapout_mb":     vrFloatOrNil(swapout),
	}
	if th := bpThermalState(); th != "" {
		m["therm"] = th
	}
	return m
}

func bpEndState() map[string]any {
	avail, recl := vrHostmemMB()
	swapin, swapout := vrSwapIOMB()
	var laAny any
	if la := vrReadLoadAvg(); la != nil {
		laAny = la
	}
	return map[string]any{
		"loadavg":        laAny,
		"available_mb":   vrFloatOrNil(avail),
		"reclaimable_mb": vrFloatOrNil(recl),
		"swap_mb":        vrFloatOrNil(vrSwapUsedMB()),
		"swapin_mb":      vrFloatOrNil(swapin),
		"swapout_mb":     vrFloatOrNil(swapout),
	}
}

func bpExtractLoad1(state map[string]any) any {
	switch v := state["loadavg"].(type) {
	case []float64:
		if len(v) > 0 {
			return v[0]
		}
	case []any:
		if len(v) > 0 {
			return v[0]
		}
	}
	return nil
}

func bpHeavyVoid(cfg *bpConfig, state map[string]any, needMB float64, out io.Writer) string {
	ncores, hasCores := vrNum(state["ncores"])
	if (!hasCores || ncores <= 0) && !cfg.LoadSkipSaid {
		cfg.LoadSkipSaid = true
		fmt.Fprintln(out, "# core count unreadable: the heavy-load void's load term is skipped for this run")
	}
	snap := map[string]any{
		"load1":        bpExtractLoad1(state),
		"ncores":       state["ncores"],
		"available_mb": state["available_mb"],
	}
	allow := cfg.FreeMemOverrideUsed && state["available_mb"] == nil
	if allow && needMB > 0 && !cfg.MemSkipSaid {
		cfg.MemSkipSaid = true
		fmt.Fprintln(out, "# BENCH_ALLOW_NO_FREE_MEM=1: no available-memory reading, so the heavy-load void's memory term is skipped for this run")
	}
	return vrStartVoid(snap, needMB, nil, allow)
}

func bpStartClean(
	cfg *bpConfig,
	sample func() map[string]any,
	needMB float64,
	run func() bpCellResult,
	wait func(time.Duration),
	limitS float64,
	stepS float64,
	out io.Writer,
) (bpStartCleanResult, error) {
	if wait == nil {
		wait = time.Sleep
	}
	var voids []map[string]any
	waited := 0.0
	for {
		state := sample()
		why := bpHeavyVoid(cfg, state, needMB, out)
		if why == "" {
			return bpStartCleanResult{Cell: run(), Machine: state, VoidStarts: voids}, nil
		}
		rec := make(map[string]any, len(state)+1)
		for k, v := range state {
			rec[k] = v
		}
		rec["void"] = why
		voids = append(voids, rec)
		fmt.Fprintf(out, "# cell VOID at start: %s; re-running in place (%.0f/%.0fs)\n", why, waited, limitS)
		if waited >= limitS {
			return bpStartCleanResult{}, fmt.Errorf("REFUSED mid-sweep: every start for %.0fs was void (%s); NOT measuring anyway", waited, why)
		}
		wait(time.Duration(stepS * float64(time.Second)))
		waited += stepS
	}
}

func bpCellEndVoid(cfg *bpConfig, start, end map[string]any, needMB float64, peakMB any, env map[string]string, out io.Writer) string {
	s := map[string]any{
		"swap_mb":    start["swap_mb"],
		"swapin_mb":  start["swapin_mb"],
		"swapout_mb": start["swapout_mb"],
		"ncores":     start["ncores"],
		"need_mb":    needMB,
	}
	e := map[string]any{
		"swap_mb":      end["swap_mb"],
		"swapin_mb":    end["swapin_mb"],
		"swapout_mb":   end["swapout_mb"],
		"load1":        bpExtractLoad1(end),
		"available_mb": end["available_mb"],
	}
	say := func(msg string) {
		if !cfg.EndMemSkipSaid {
			cfg.EndMemSkipSaid = true
			fmt.Fprintln(out, "# "+msg)
		}
	}
	return vrEndVoid(s, e, peakMB, false, env, nil, say)
}

func bpApplyCellEndCheck(cfg *bpConfig, res bpStartCleanResult, needMB float64, endFn func() map[string]any, env map[string]string, out io.Writer) bpStartCleanResult {
	if endFn == nil {
		endFn = bpEndState
	}
	end := endFn()
	res.Machine["end"] = end
	var peak any
	if sw, ok := res.Cell.Counts["swap"].(map[string]any); ok {
		peak = sw["swap_peak_mb"]
	}
	why := bpCellEndVoid(cfg, res.Machine, end, needMB, peak, env, out)
	if why != "" {
		if res.Cell.Counts == nil {
			res.Cell.Counts = map[string]any{}
		}
		sw, _ := res.Cell.Counts["swap"].(map[string]any)
		swCopy := map[string]any{}
		for k, v := range sw {
			swCopy[k] = v
		}
		if cur, _ := swCopy["swap_void"].(string); cur == "" {
			swCopy["swap_void"] = why
		}
		res.Cell.Counts["swap"] = swCopy
	}
	return res
}

func bpRunWithSwapVoids(stopLimit int, run func() (bpStartCleanResult, error), out io.Writer) (bpStartCleanResult, []string, error) {
	var voids []string
	for {
		res, err := run()
		if err != nil {
			return bpStartCleanResult{}, voids, err
		}
		var why string
		if sw, ok := res.Cell.Counts["swap"].(map[string]any); ok {
			why, _ = sw["swap_void"].(string)
		}
		if stopLimit <= 0 || why == "" {
			return res, voids, nil
		}
		voids = append(voids, why)
		fmt.Fprintf(out, "# cell VOID: %s; %d in a row\n", why, len(voids))
		if len(voids) >= stopLimit {
			return bpStartCleanResult{}, voids, fmt.Errorf("STOPPED: %d swap voids in a row (BENCH_SWAP_VOID_STOP=%d); the last: %s", len(voids), stopLimit, why)
		}
	}
}

// ---- Preflight, idle gate, provenance ---------------------------------------------------------

func bpCheckFreeMem(cfg *bpConfig, readAvail func() *float64, allowEnv string, out io.Writer) (bool, error) {
	cfg.FreeMemOverrideUsed = false
	if readAvail() != nil {
		return false, nil
	}
	if allowEnv == "1" {
		cfg.FreeMemOverrideUsed = true
		fmt.Fprintln(out, "# WARNING: no free-memory reading; BENCH_ALLOW_NO_FREE_MEM=1, so the heavy-load void's memory term is off for this run")
		return true, nil
	}
	return false, fmt.Errorf("REFUSED: no free-memory reading, so the heavy-load void's memory term cannot apply; set BENCH_ALLOW_NO_FREE_MEM=1 to run without it (recorded)")
}

func bpPreflight(
	cfg *bpConfig,
	selectedPaths []string,
	sampleInstant func() (*float64, []bpActiveWorkload),
	readLoad func() []float64,
	readAvail func() *float64,
	gpuApps func() []string,
	sleepFn func(time.Duration),
	out io.Writer,
) error {
	if sampleInstant == nil {
		sampleInstant = func() (*float64, []bpActiveWorkload) { return bpInstantIdleSample(cfg.BusyWindowS) }
	}
	if readLoad == nil {
		readLoad = vrReadLoadAvg
	}
	if readAvail == nil {
		readAvail = func() *float64 { a, _ := vrHostmemMB(); return a }
	}
	if gpuApps == nil {
		gpuApps = bpGPUComputeApps
	}
	if sleepFn == nil {
		sleepFn = time.Sleep
	}
	capLoad := bpEnvFloat("BENCH_MAX_LOADAVG", 1.0)
	la := readLoad()
	if cfg.IdleGate == "instant" {
		limit := float64(bpEnvInt("BENCH_IDLE_WAIT", 600))
		tStart := time.Now()
		for {
			busy, active := sampleInstant()
			if busy == nil {
				return fmt.Errorf("REFUSED: BENCH_IDLE_GATE=instant cannot measure CPU busy on this platform; use the load gate")
			}
			if *busy <= cfg.BusyCap && len(active) == 0 {
				break
			}
			waited := time.Since(tStart).Seconds()
			if waited >= limit {
				actStr := ""
				if len(active) > 0 {
					actStr = fmt.Sprintf(", timed workloads active: %v", active)
				}
				return fmt.Errorf("REFUSED: %.1f%% of all CPUs busy over %g s (cap %g%%)%s after waiting %.0fs: the box is not idle",
					*busy, cfg.BusyWindowS, cfg.BusyCap, actStr, waited)
			}
			fmt.Fprintf(out, "# preflight (instant): busy %.1f%% (cap %g%%), waiting (%.0f/%.0fs)\n", *busy, cfg.BusyCap, waited, limit)
			sleepFn(2 * time.Second)
		}
	} else if len(la) > 0 && la[0] > capLoad {
		return fmt.Errorf("REFUSED: 1-min load average %.2f exceeds %.2f; the box is not idle — wait, or raise BENCH_MAX_LOADAVG deliberately", la[0], capLoad)
	}
	if err := bpCheckBenchDisk(selectedPaths); err != nil {
		return err
	}
	apps := gpuApps()
	if len(apps) > 1 {
		return fmt.Errorf("REFUSED: %d compute processes already hold the GPU (1 = the compositor, expected):\n  %s", len(apps), strings.Join(apps, "\n  "))
	}
	if _, err := bpCheckFreeMem(cfg, readAvail, os.Getenv("BENCH_ALLOW_NO_FREE_MEM"), out); err != nil {
		return err
	}
	fmt.Fprintf(out, "# preflight OK: gate %s · loadavg %v · gpu %v · compute apps %v\n", cfg.IdleGate, la, bpGPUState(), apps)
	return nil
}

func bpGateCellIdle(cfg *bpConfig, out io.Writer) (map[string]any, error) {
	limit := float64(bpEnvInt("BENCH_IDLE_WAIT", 600))
	if cfg.IdleGate == "instant" {
		tStart := time.Now()
		for {
			busy, active := bpInstantIdleSample(cfg.BusyWindowS)
			waited := time.Since(tStart).Seconds()
			if busy != nil && *busy <= cfg.BusyCap && len(active) == 0 {
				return map[string]any{"kind": "instant", "wait_s": math.Round(waited*10) / 10, "busy_pct": *busy}, nil
			}
			if waited >= limit {
				actStr := ""
				if len(active) > 0 {
					actStr = fmt.Sprintf(", timed workloads active: %v", active)
				}
				return nil, fmt.Errorf("REFUSED mid-sweep: %v%% of all CPUs busy (cap %g%%)%s after waiting %.0fs; another job is on the box — NOT measuring anyway",
					busy, cfg.BusyCap, actStr, waited)
			}
			fmt.Fprintf(out, "# cell gate (instant): busy %v%% (cap %g%%), waiting (%.0f/%.0fs)\n", busy, cfg.BusyCap, waited, limit)
			time.Sleep(2 * time.Second)
		}
	}
	capLoad := bpEnvFloat("BENCH_MAX_LOADAVG", 1.0)
	waited := 0.0
	for {
		la := vrReadLoadAvg()
		if len(la) == 0 || la[0] <= capLoad {
			var la0 any
			if len(la) > 0 {
				la0 = la[0]
			}
			return map[string]any{"kind": "load", "wait_s": waited, "loadavg": la0}, nil
		}
		if waited >= limit {
			return nil, fmt.Errorf("REFUSED mid-sweep: 1-min load average %.2f still exceeds %.2f after waiting %.0fs; another job is on the box — NOT measuring anyway", la[0], capLoad, waited)
		}
		fmt.Fprintf(out, "# cell gate: loadavg %.2f > %.2f, waiting (%.0f/%.0fs)\n", la[0], capLoad, waited, limit)
		time.Sleep(20 * time.Second)
		waited += 20
	}
}

func bpProvenance(cfg *bpConfig, repo string) map[string]any {
	host, _ := os.Hostname()
	serveInfo := func(m map[string]string, skipEmpty bool) map[string]any {
		out := map[string]any{}
		for k, v := range m {
			if skipEmpty && v == "" {
				continue
			}
			var mtime any
			if st, err := os.Stat(v); err == nil {
				mtime = st.ModTime().UTC().Format("2006-01-02T15:04:05Z")
			}
			out[k] = map[string]any{"path": v, "mtime": mtime}
		}
		return out
	}
	return map[string]any{
		"kind":                      "provenance",
		"utc":                       time.Now().UTC().Format("2006-01-02T15:04:05Z"),
		"fit_need":                  "goinfer's fit: banner when one has been read, else BENCH_FIT_NEED_GB, else the checkpoint's file size, which is a lower bound (no KV or scratch) and is flagged per cell (machine.fit_need_lower_bound); the start check has no margin",
		"free_mem_override":         cfg.FreeMemOverrideUsed,
		"host":                      host,
		"uname":                     bpSh("uname", "-srm"),
		"distro":                    bpSh("sh", "-c", `. /etc/os-release 2>/dev/null && echo "$NAME $VERSION_ID"`),
		"goinfer_commit":            bpSh("git", "-C", repo, "rev-parse", "--short", "HEAD"),
		"goinfer_tree_dirty":        bpSh("git", "-C", repo, "status", "--porcelain") != "",
		"peer":                      map[string]any{"ollama_bin": cfg.Ollama, "version": bpOllamaVersion(cfg.Ollama)},
		"peer_llamacpp":             map[string]any{"bin": cfg.Llamacpp, "version": bpLlamaCppVersion(cfg.Llamacpp)},
		"serve_binaries":            serveInfo(cfg.Serve, false),
		"serve_binaries_old":        serveInfo(cfg.ServeOld, true),
		"gpu":                       bpGPUState(),
		"cpu_count":                 runtime.NumCPU(),
		"loadavg_at_start":          vrReadLoadAvg(),
		"gpu_compute_apps_at_start": bpGPUComputeApps(),
		"sampling":                  "sent explicitly per cell; see each record's `sent`",
		"deep_ctx":                  cfg.DeepCtx,
		"ctx_pin":                   cfg.CtxPin,
	}
}

// ---- Cell execution ---------------------------------------------------------------------------

type bpActiveProc struct {
	mu  sync.Mutex
	cmd *exec.Cmd
}

func (a *bpActiveProc) Set(cmd *exec.Cmd) {
	a.mu.Lock()
	a.cmd = cmd
	a.mu.Unlock()
}

func (a *bpActiveProc) StopNow() {
	a.mu.Lock()
	cmd := a.cmd
	a.cmd = nil
	a.mu.Unlock()
	bpStopProc(cmd, 30*time.Second, 0)
}

func bpMean(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	s := 0.0
	for _, x := range xs {
		s += x
	}
	return s / float64(len(xs))
}

func bpMinMax(xs []float64) (float64, float64) {
	lo, hi := xs[0], xs[0]
	for _, x := range xs[1:] {
		if x < lo {
			lo = x
		}
		if x > hi {
			hi = x
		}
	}
	return lo, hi
}

type bpCellServer struct {
	cmd          *exec.Cmd
	port         int
	url          string
	parse        func(string) *bpStreamEvent
	mkPayload    func() map[string]any
	serveLogPath string
	logOffset    int64
}

func bpStartCellServer(cfg *bpConfig, engine, modelKey string, depth int, cfgName, backend, path, tag string, scfg bpSamplingCfg, ngen, ctx int, promptNext func() string) (*bpCellServer, string) {
	switch engine {
	case "goinfer", "goinfer_old":
		gpath, hasOwnBundle := cfg.GoinferMoePath[modelKey]
		if !hasOwnBundle {
			gpath = path
		}
		q := cfg.QuantOverride[modelKey]
		if q == "" {
			q = "int4"
		}
		var extra []string
		if !hasOwnBundle && q != "default" {
			extra = append(extra, "-quant", q)
		}
		if bpMoeModels[modelKey] && (backend == "cuda" || backend == "metal") {
			extra = append(extra, "-moe-cache-experts")
		}
		if cfg.StreamWeightsModels[modelKey] {
			extra = append(extra, "-stream-weights")
		}
		if backend != "cpu" && os.Getenv("BENCH_REQUIRE_BACKEND") == "1" {
			extra = append(extra, "-require-backend")
		}
		extra = append(extra, cfg.ExtraGoinferArgs...)
		if engine == "goinfer_old" {
			extra = append(extra, cfg.ExtraGoinferOldArgs...)
		}
		serveMap := cfg.Serve
		if engine == "goinfer_old" {
			serveMap = cfg.ServeOld
		}
		_ = os.MkdirAll(cfg.ServeLogDir, 0o755)
		serveLogPath := filepath.Join(cfg.ServeLogDir, fmt.Sprintf("%s-%s-%s-%d-%s.log", engine, backend, modelKey, depth, cfgName))
		var logOffset int64
		if st, err := os.Stat(serveLogPath); err == nil {
			logOffset = st.Size()
		}
		logFile, err := os.OpenFile(serveLogPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			return nil, err.Error()
		}
		argv := bpGoinferCmd(serveMap[backend], gpath, backend, ctx, extra)
		cmd := exec.Command(argv[0], argv[1:]...)
		cmd.Stderr = logFile
		bpSetProcGroup(cmd)
		err = cmd.Start()
		_ = logFile.Close()
		if err != nil {
			return nil, err.Error()
		}
		return &bpCellServer{
			cmd: cmd, port: bpGPort, url: fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", bpGPort),
			parse: bpParseOpenAI, serveLogPath: serveLogPath, logOffset: logOffset,
			mkPayload: func() map[string]any { return bpGoinferPayload(promptNext(), scfg, ngen) },
		}, ""

	case "ollama":
		env := append(os.Environ(), "OLLAMA_MODELS="+cfg.OllamaModels, fmt.Sprintf("OLLAMA_HOST=127.0.0.1:%d", bpOPort))
		if cfg.DeepCtx != 0 {
			env = append(env, "OLLAMA_FLASH_ATTENTION=false")
		}
		_ = os.MkdirAll(cfg.ServeLogDir, 0o755)
		ologPath := filepath.Join(cfg.ServeLogDir, fmt.Sprintf("ollama-%s-%s-%d-%s.log", backend, modelKey, depth, cfgName))
		olog, err := os.OpenFile(ologPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			return nil, err.Error()
		}
		cmd := exec.Command(cfg.Ollama, "serve")
		cmd.Env = env
		cmd.Stdout, cmd.Stderr = olog, olog
		bpSetProcGroup(cmd)
		err = cmd.Start()
		_ = olog.Close()
		if err != nil {
			return nil, err.Error()
		}
		return &bpCellServer{
			cmd: cmd, port: bpOPort, url: fmt.Sprintf("http://127.0.0.1:%d/api/chat", bpOPort),
			parse:     bpParseOllama,
			mkPayload: func() map[string]any { return bpOllamaPayload(tag, promptNext(), scfg, backend, ngen, ctx) },
		}, ""

	case "llamacpp":
		var ngl []string
		if backend == "cpu" {
			ngl = []string{"-ngl", "0"}
		} else if !bpMoeModels[modelKey] {
			ngl = []string{"-ngl", "99"}
		}
		argv := bpLlamacppCmd(cfg.Llamacpp, path, ctx, ngl, cfg.DeepCtx)
		cmd := exec.Command(argv[0], argv[1:]...)
		bpSetProcGroup(cmd)
		if err := cmd.Start(); err != nil {
			return nil, err.Error()
		}
		return &bpCellServer{
			cmd: cmd, port: bpLPort, url: fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", bpLPort),
			parse:     bpParseOpenAI,
			mkPayload: func() map[string]any { return bpLlamacppPayload(promptNext(), scfg, ngen) },
		}, ""

	case "mlx":
		mlxPath, ok := cfg.MlxModels[modelKey]
		if !ok {
			return nil, fmt.Sprintf("no MLX checkpoint configured for %s (MLX_MODELS)", modelKey)
		}
		if _, err := os.Stat(mlxPath); err != nil {
			return nil, fmt.Sprintf("MLX checkpoint missing on disk: %s", mlxPath)
		}
		cmd := exec.Command(cfg.MlxBin, "--model", mlxPath, "--port", strconv.Itoa(bpMPort), "--host", "127.0.0.1")
		bpSetProcGroup(cmd)
		if err := cmd.Start(); err != nil {
			return nil, err.Error()
		}
		return &bpCellServer{
			cmd: cmd, port: bpMPort, url: fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", bpMPort),
			parse:     bpParseOpenAI,
			mkPayload: func() map[string]any { return bpMlxPayload(mlxPath, promptNext(), scfg, ngen) },
		}, ""
	}
	return nil, fmt.Sprintf("unknown engine %q", engine)
}

func bpRunCell(cfg *bpConfig, prompts map[string]bpPromptEntry, active *bpActiveProc, engine, modelKey string, depth int, cfgName, backend string) bpCellResult {
	entry := cfg.Models[modelKey]
	path, tag := entry[0], entry[1]
	scfg := bpConfigs[cfgName]
	texts := bpPromptTexts(prompts[fmt.Sprintf("%s:%d", modelKey, depth)])
	pi := 0
	promptNext := func() string {
		t := texts[pi%len(texts)]
		pi++
		return t
	}
	loadTimeout := time.Duration(cfg.LoadTimeoutS) * time.Second
	if bpMoeModels[modelKey] {
		loadTimeout = 900 * time.Second
	}
	phases := map[string]any{}
	tCell := time.Now()
	swap := newBPSwapWatch(nil, nil, nil)
	var cmd *exec.Cmd
	defer func() {
		swap.Stop()
		if cmd != nil {
			tDown := time.Now()
			bpStopProc(cmd, 30*time.Second, 3*time.Second)
			active.Set(nil)
			phases["teardown_s"] = math.Round(time.Since(tDown).Seconds()*100) / 100
		}
	}()

	ngen, ncomp, nruns := bpGenParams(cfg.DeepCtx, cfg.NGen, os.Getenv("BENCH_RUNS"))
	ctx := bpCellCtx(cfg.DeepCtx, cfg.CtxPin)
	srv, startErr := bpStartCellServer(cfg, engine, modelKey, depth, cfgName, backend, path, tag, scfg, ngen, ctx, promptNext)
	if startErr != "" {
		return bpCellResult{Err: startErr, Counts: map[string]any{"swap": swap.Stop()}}
	}
	cmd = srv.cmd
	port, url, parse, mkPayload := srv.port, srv.url, srv.parse, srv.mkPayload
	serveLogPath, logOffset := srv.serveLogPath, srv.logOffset

	active.Set(cmd)
	swap.Start(cmd.Process.Pid)
	ready := false
	if engine == "llamacpp" {
		ready = bpWaitLlamaCppReady(port, loadTimeout)
	} else {
		ready = bpWaitPort(port, loadTimeout)
	}
	phases["start_to_listening_s"] = math.Round(time.Since(tCell).Seconds()*100) / 100
	if !ready {
		errMsg := swap.VoidReason()
		if errMsg == "" {
			errMsg = "server did not come up"
		}
		return bpCellResult{Err: errMsg, Counts: map[string]any{"swap": swap.Stop()}}
	}

	decodePath := ""
	if engine == "goinfer" || engine == "goinfer_old" {
		decodePath = bpDecodePathSince(serveLogPath, logOffset)
		if f, err := os.Open(serveLogPath); err == nil {
			_, _ = f.Seek(logOffset, io.SeekStart)
			if b, err := io.ReadAll(f); err == nil {
				bpLearnFitNeed(cfg.FitNeed, modelKey, string(b))
			}
			_ = f.Close()
		}
		if bad := bpDecodePathMismatch(decodePath, backend); bad != "" && os.Getenv("BENCH_ALLOW_CPU_FALLBACK") != "1" {
			return bpCellResult{Err: bad}
		}
	}

	rss := newBPRSSSampler(cmd.Process.Pid).Start()
	tWarm := time.Now()
	warm, err := bpPostStream(url, mkPayload(), parse)
	if err != nil {
		stats := swap.Stop()
		rss.Stop()
		errMsg := swap.VoidReason()
		if errMsg == "" {
			errMsg = fmt.Sprintf("warmup failed: %v", err)
		}
		return bpCellResult{Err: errMsg, Counts: map[string]any{"swap": stats}}
	}
	phases["warmup_s"] = math.Round(time.Since(tWarm).Seconds()*100) / 100
	pi = 0

	tRuns := time.Now()
	decodeS := 0.0
	var runRates, compRates []float64
	var compTokens []*int
	tokTotal, chunkTotal := 0, 0
	for r := 0; r < nruns; r++ {
		var rates []float64
		for c := 0; c < ncomp; c++ {
			sr, err := bpPostStream(url, mkPayload(), parse)
			if err != nil {
				stats := swap.Stop()
				rss.Stop()
				errMsg := swap.VoidReason()
				if errMsg == "" {
					errMsg = err.Error()
				}
				return bpCellResult{Err: errMsg, Counts: map[string]any{"swap": stats}}
			}
			dt := sr.TLast.Sub(sr.TFirst).Seconds()
			if sr.Intervals < 2 || !sr.HasFirst || !sr.HasLast || dt <= 0 {
				continue
			}
			n := sr.Intervals
			if sr.Reported != nil && *sr.Reported > 0 {
				n = *sr.Reported - 1
				tokTotal += *sr.Reported
			}
			rates = append(rates, float64(n)/dt)
			decodeS += dt
			compTokens = append(compTokens, sr.Reported)
			chunkTotal += sr.Chunks
		}
		if len(rates) > 0 {
			runRates = append(runRates, bpMean(rates))
			compRates = append(compRates, rates...)
		}
	}
	runsWall := time.Since(tRuns).Seconds()
	phases["runs_wall_s"] = math.Round(runsWall*100) / 100
	phases["decode_timed_s"] = math.Round(decodeS*100) / 100
	phases["prefill_and_request_s"] = math.Round((runsWall-decodeS)*100) / 100
	var ratio any
	if chunkTotal > 0 {
		ratio = float64(tokTotal) / float64(chunkTotal)
	}
	rssPeak := rss.Stop()
	swapStats := swap.Stop()
	var dpAny any
	if decodePath != "" {
		dpAny = decodePath
	}
	var rssAny any
	if rssPeak != nil {
		rssAny = *rssPeak
	}
	if why := swap.VoidReason(); why != "" {
		return bpCellResult{
			Err:    why,
			Counts: map[string]any{"swap": swapStats, "decode_path": dpAny, "rss_peak_kb": rssAny},
		}
	}
	var warmTok any
	if warm.Reported != nil {
		warmTok = *warm.Reported
	}
	compTokOut := make([]any, len(compTokens))
	for i, p := range compTokens {
		if p != nil {
			compTokOut[i] = *p
		}
	}
	return bpCellResult{
		Rates: runRates,
		Counts: map[string]any{
			"swap":              swapStats,
			"tokens":            tokTotal,
			"chunks":            chunkTotal,
			"tokens_per_chunk":  ratio,
			"completion_rates":  compRates,
			"ngen":              ngen,
			"completion_tokens": compTokOut,
			"warmup_tokens":     warmTok,
			"token_gate":        bpTokenGate(compTokens, ngen),
			"decode_path":       dpAny,
			"rss_peak_kb":       rssAny,
			"phases":            phases,
		},
	}
}

func bpRunEmbedCell(cfg *bpConfig, active *bpActiveProc, engine string, approxTokens, nInputs int) bpCellResult {
	texts := make([]string, nInputs)
	for i := range texts {
		texts[i] = bpEmbedFillerText(approxTokens)
	}
	var cmd *exec.Cmd
	defer func() {
		if cmd != nil {
			bpStopProc(cmd, 30*time.Second, 3*time.Second)
			active.Set(nil)
		}
	}()
	var port int
	var url string
	var build func() map[string]any
	switch engine {
	case "goinfer":
		if _, err := os.Stat(cfg.EmbedModelPath); err != nil {
			return bpCellResult{Err: fmt.Sprintf("no goinfer embed checkpoint at %s (GOINFER_EMBED_MODEL)", cfg.EmbedModelPath)}
		}
		cmd = exec.Command(cfg.Serve["cpu"], "-embed-model", cfg.EmbedModelPath, "-addr", fmt.Sprintf("127.0.0.1:%d", bpEmbedPort))
		bpSetProcGroup(cmd)
		if err := cmd.Start(); err != nil {
			cmd = nil
			return bpCellResult{Err: err.Error()}
		}
		port, url = bpEmbedPort, fmt.Sprintf("http://127.0.0.1:%d/v1/embeddings", bpEmbedPort)
		build = func() map[string]any { return bpEmbedPayloadGoinfer(texts) }
	case "ollama":
		cmd = exec.Command(cfg.Ollama, "serve")
		cmd.Env = append(os.Environ(), "OLLAMA_MODELS="+cfg.OllamaModels, fmt.Sprintf("OLLAMA_HOST=127.0.0.1:%d", bpOPort))
		bpSetProcGroup(cmd)
		if err := cmd.Start(); err != nil {
			cmd = nil
			return bpCellResult{Err: err.Error()}
		}
		port, url = bpOPort, fmt.Sprintf("http://127.0.0.1:%d/api/embed", bpOPort)
		build = func() map[string]any { return bpEmbedPayloadOllama(cfg.EmbedOllamaTag, texts) }
	default:
		return bpCellResult{Err: fmt.Sprintf("embeddings cell: unsupported engine %q", engine)}
	}
	active.Set(cmd)
	if !bpWaitPort(port, time.Duration(cfg.LoadTimeoutS)*time.Second) {
		return bpCellResult{Err: "server did not come up"}
	}
	if _, err := bpEmbedPost(url, build()); err != nil {
		return bpCellResult{Err: fmt.Sprintf("warmup failed: %v", err)}
	}
	rss := newBPRSSSampler(cmd.Process.Pid).Start()
	_, _, nruns := bpGenParams(cfg.DeepCtx, cfg.NGen, os.Getenv("BENCH_RUNS"))
	var rates, tokRates []float64
	tokensSeen := 0
	for r := 0; r < nruns; r++ {
		t0 := time.Now()
		tok, err := bpEmbedPost(url, build())
		if err != nil {
			rss.Stop()
			return bpCellResult{Err: err.Error()}
		}
		dt := time.Since(t0).Seconds()
		rates = append(rates, float64(nInputs)/dt)
		if tok != nil && *tok > 0 {
			tokRates = append(tokRates, float64(*tok)/dt)
			tokensSeen += *tok
		}
	}
	rssPeak := rss.Stop()
	var tokPerSec, tokPerReq, rssAny any
	if len(tokRates) > 0 {
		tokPerSec = math.Round(bpMean(tokRates)*10) / 10
		tokPerReq = math.Round(float64(tokensSeen)/float64(len(tokRates))*10) / 10
	}
	if rssPeak != nil {
		rssAny = *rssPeak
	}
	return bpCellResult{
		Rates: rates,
		Counts: map[string]any{
			"metric":                  "inputs_per_sec",
			"n_inputs":                nInputs,
			"tokens_per_sec":          tokPerSec,
			"tokens_per_request_mean": tokPerReq,
			"rss_peak_kb":             rssAny,
		},
	}
}

func bpRunVisionCell(cfg *bpConfig, active *bpActiveProc, engine string) bpCellResult {
	_, _, nruns := bpGenParams(cfg.DeepCtx, cfg.NGen, os.Getenv("BENCH_RUNS"))
	images := make([]string, nruns+1)
	for i := range images {
		raw, err := bpFreshImage(cfg.VisionImagePath, i)
		if err != nil {
			return bpCellResult{Err: err.Error()}
		}
		images[i] = base64.StdEncoding.EncodeToString(raw)
	}
	var cmd *exec.Cmd
	defer func() {
		if cmd != nil {
			bpStopProc(cmd, 30*time.Second, 3*time.Second)
			active.Set(nil)
		}
	}()
	var port int
	var url string
	var parse func(string) *bpStreamEvent
	var build func(string) map[string]any
	switch engine {
	case "goinfer":
		if _, err := os.Stat(cfg.VisionModelPath); err != nil {
			return bpCellResult{Err: fmt.Sprintf("no goinfer vision checkpoint at %s (BENCH_VISION_MODEL)", cfg.VisionModelPath)}
		}
		cmd = exec.Command(cfg.Serve["cpu"], "-model", "bench="+cfg.VisionModelPath, "-backend", "cpu", "-addr", fmt.Sprintf("127.0.0.1:%d", bpGPort))
		bpSetProcGroup(cmd)
		if err := cmd.Start(); err != nil {
			cmd = nil
			return bpCellResult{Err: err.Error()}
		}
		port, url, parse = bpGPort, fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", bpGPort), bpParseOpenAI
		build = bpVisionPayloadGoinfer
	case "ollama":
		cmd = exec.Command(cfg.Ollama, "serve")
		cmd.Env = append(os.Environ(), "OLLAMA_MODELS="+cfg.OllamaModels, fmt.Sprintf("OLLAMA_HOST=127.0.0.1:%d", bpOPort))
		bpSetProcGroup(cmd)
		if err := cmd.Start(); err != nil {
			cmd = nil
			return bpCellResult{Err: err.Error()}
		}
		port, url, parse = bpOPort, fmt.Sprintf("http://127.0.0.1:%d/api/chat", bpOPort), bpParseOllama
		build = func(b64 string) map[string]any { return bpVisionPayloadOllama(cfg.VisionOllamaTag, b64) }
	default:
		return bpCellResult{Err: fmt.Sprintf("vision cell: unsupported engine %q", engine)}
	}
	active.Set(cmd)
	if !bpWaitPort(port, time.Duration(cfg.LoadTimeoutS)*time.Second) {
		return bpCellResult{Err: "server did not come up"}
	}
	rss := newBPRSSSampler(cmd.Process.Pid).Start()
	var ttfts []float64
	for i := 0; i < nruns+1; i++ {
		t0 := time.Now()
		sr, err := bpPostStream(url, build(images[i]), parse)
		if err != nil {
			if i == 0 {
				rss.Stop()
				return bpCellResult{Err: fmt.Sprintf("warmup failed: %v", err)}
			}
			continue
		}
		if i > 0 && sr.HasFirst {
			ttfts = append(ttfts, sr.TFirst.Sub(t0).Seconds())
		}
	}
	rssPeak := rss.Stop()
	var rssAny any
	if rssPeak != nil {
		rssAny = *rssPeak
	}
	return bpCellResult{
		Rates:  ttfts,
		Counts: map[string]any{"metric": "ttft_seconds", "rss_peak_kb": rssAny},
	}
}

// ---- Plan builder & CLI entry point -----------------------------------------------------------

func bpBuildPlan(cfg *bpConfig) ([]bpPlanItem, []string, int, error) {
	models, err := bpPlanModels(os.Getenv("BENCH_MODELS"), cfg.Models)
	if err != nil {
		return nil, nil, 0, err
	}
	backends, err := bpPlanBackends(os.Getenv("BENCH_BACKENDS"), cfg.Serve)
	if err != nil {
		return nil, nil, 0, err
	}
	engines, err := bpPlanEngines(os.Getenv("BENCH_ENGINES"))
	if err != nil {
		return nil, nil, 0, err
	}
	phases, err := bpPlanPhases(os.Getenv("BENCH_PHASES"))
	if err != nil {
		return nil, nil, 0, err
	}
	depths, err := bpPlanDepths(os.Getenv("BENCH_DEPTHS"))
	if err != nil {
		return nil, nil, 0, err
	}
	depthBe, err := bpDepthBackend(phases, depths, backends, strings.TrimSpace(os.Getenv("BENCH_BACKENDS")) != "", os.Getenv("BENCH_DEPTH_BACKEND"), cfg.Serve)
	if err != nil {
		return nil, nil, 0, err
	}
	configs, err := bpPlanConfigs(os.Getenv("BENCH_CONFIGS"))
	if err != nil {
		return nil, nil, 0, err
	}
	sampledBe := strings.TrimSpace(bpEnvOr("BENCH_SAMPLED_BACKEND", "cuda"))
	if _, ok := cfg.Serve[sampledBe]; !ok {
		return nil, nil, 0, fmt.Errorf("BENCH_SAMPLED_BACKEND: unknown backend %q", sampledBe)
	}
	if len(configs) > 0 && !bpContains(backends, sampledBe) {
		return nil, nil, 0, fmt.Errorf("BENCH_SAMPLED_BACKEND=%q is not in BENCH_BACKENDS=%v -- phase A and C would test different backends silently", sampledBe, backends)
	}
	embedLens, err := bpPlanEmbedLengths(os.Getenv("BENCH_EMBED_LENGTHS"))
	if err != nil {
		return nil, nil, 0, err
	}
	nEmbed := bpEnvInt("BENCH_EMBED_N", 32)
	vision := bpPlanVision(os.Getenv("BENCH_VISION"))

	var plan []bpPlanItem
	phaseAPairs := [][2]string{
		{"goinfer", "cpu"}, {"ollama", "cpu"}, {"llamacpp", "cpu"},
		{"goinfer", "cuda"}, {"ollama", "cuda"}, {"llamacpp", "cuda"},
		{"goinfer", "webgpu"},
		{"goinfer", "metal"}, {"ollama", "metal"}, {"llamacpp", "metal"},
		{"mlx", "metal"},
		{"goinfer_old", "cpu"}, {"goinfer_old", "cuda"}, {"goinfer_old", "webgpu"}, {"goinfer_old", "metal"},
	}
	for _, mk := range models {
		for _, pair := range phaseAPairs {
			if phases["A"] && bpContains(backends, pair[1]) && bpContains(engines, pair[0]) {
				plan = append(plan, bpPlanItem{Phase: "A", Engine: pair[0], Backend: pair[1], Model: mk, Depth: 128, Config: "greedy"})
			}
		}
	}
	if depthBe != "" {
		for _, mk := range models {
			for _, d := range depths {
				for _, eng := range engines {
					plan = append(plan, bpPlanItem{Phase: "B", Engine: eng, Backend: depthBe, Model: mk, Depth: d, Config: "greedy"})
				}
			}
		}
	}
	for _, c := range configs {
		for _, mk := range models {
			for _, eng := range engines {
				plan = append(plan, bpPlanItem{Phase: "C", Engine: eng, Backend: sampledBe, Model: mk, Depth: 128, Config: c})
			}
		}
	}
	for _, l := range embedLens {
		for _, eng := range engines {
			if eng == "goinfer" || eng == "ollama" {
				plan = append(plan, bpPlanItem{Phase: "D", Engine: eng, Backend: "embed", Model: "embed", Depth: l, Config: "greedy"})
			}
		}
	}
	if vision {
		for _, eng := range engines {
			if eng == "goinfer" || eng == "ollama" {
				plan = append(plan, bpPlanItem{Phase: "E", Engine: eng, Backend: "vision", Model: "vision", Depth: 0, Config: "greedy"})
			}
		}
	}
	return plan, engines, nEmbed, nil
}

func bpWriteResults(path string, out []map[string]any) error {
	b, err := json.MarshalIndent(out, "", " ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(b, '\n'), 0o644)
}

func bpLoadResumeState(outPath string, cfg *bpConfig) ([]map[string]any, map[bpCellKey]bool) {
	var out []map[string]any
	if b, err := os.ReadFile(outPath); err == nil {
		if json.Unmarshal(b, &out) == nil {
			fmt.Fprintf(os.Stdout, "# resuming: %d cells already recorded in %s\n", len(out), outPath)
		}
	}
	done := map[bpCellKey]bool{}
	for _, r := range out {
		if runs, ok := r["runs"].([]any); ok && len(runs) > 0 {
			k := bpCellKey{
				Phase: fmt.Sprint(r["phase"]), Engine: fmt.Sprint(r["engine"]),
				Backend: fmt.Sprint(r["backend"]), Model: fmt.Sprint(r["model"]),
				Config: fmt.Sprint(r["config"]),
			}
			if d, ok := vrNum(r["depth"]); ok {
				k.Depth = int(d)
			}
			if blk, ok := vrNum(r["block"]); ok {
				k.HasBlk = true
				k.Block = int(blk)
			}
			done[k] = true
		}
	}
	prov := bpProvenance(cfg, clFindRepoRoot())
	if len(out) > 0 && out[0]["kind"] == "provenance" {
		prev, _ := out[0]["resumed_from"].([]any)
		delete(out[0], "resumed_from")
		snap := map[string]any{}
		for _, k := range []string{"utc", "utc_run_start", "goinfer_commit", "gpu", "uname", "instrument_read", "RECONSTRUCTED"} {
			if v, ok := out[0][k]; ok {
				snap[k] = v
			}
		}
		if len(snap) == 0 {
			snap = out[0]
		}
		prov["resumed_from"] = append(prev, snap)
		out[0] = prov
	} else {
		out = append([]map[string]any{prov}, out...)
	}
	_ = bpWriteResults(outPath, out)
	return out, done
}

func bpBuildCellRecord(cfg *bpConfig, prompts map[string]bpPromptEntry, engines []string, item bpPlanItem, res bpStartCleanResult, swapVoids []string, elapsed time.Duration) (map[string]any, string) {
	scfg := bpConfigs[item.Config]
	sent := scfg.Goinfer
	switch item.Engine {
	case "ollama":
		sent = scfg.Ollama
	case "llamacpp":
		sent = scfg.Llamacpp
	case "mlx":
		sent = scfg.Mlx
	}
	var ptoks, pfmt, ctxVal, mlxPath, errVal any
	if item.Phase == "A" || item.Phase == "B" || item.Phase == "C" {
		pe := prompts[fmt.Sprintf("%s:%d", item.Model, item.Depth)]
		ptoks = pe.Tokens
		pfmt = bpPromptFormat(pe)
	}
	if item.Engine != "mlx" {
		ctxVal = bpCellCtx(cfg.DeepCtx, cfg.CtxPin)
	} else {
		mlxPath = bpMlxServerPath(bpMlxPayload("", "", scfg, cfg.NGen))
	}
	if res.Cell.Err != "" {
		errVal = res.Cell.Err
	}
	rec := map[string]any{
		"phase": item.Phase, "engine": item.Engine, "backend": item.Backend, "model": item.Model,
		"depth": item.Depth, "prompt_tokens": ptoks, "prompt_format": pfmt,
		"config": item.Config, "sent": sent, "ctx": ctxVal, "mlx_path": mlxPath,
		"note": scfg.Note, "runs": res.Cell.Rates, "error": errVal,
		"machine": res.Machine, "secs": math.Round(elapsed.Seconds()*10) / 10,
	}
	if item.Block != nil {
		rec["block"] = *item.Block
	}
	if len(res.VoidStarts) > 0 {
		rec["void_starts"] = res.VoidStarts
	}
	if len(swapVoids) > 0 {
		rec["swap_voids"] = swapVoids
	}
	unmatched := ""
	if item.Phase == "A" || item.Phase == "B" || item.Phase == "C" {
		if item.Engine == "goinfer" || item.Engine == "goinfer_old" {
			dp, _ := res.Cell.Counts["decode_path"].(string)
			label := bpDecodePathQuant(dp)
			if label == "" {
				label, _ = bpGoinferQuant(item.Model, cfg)
			}
			rec["quant"] = label
			rec["quant_class"] = bpGoinferQuantClass[label]
			if label != "" {
				unmatched = bpQuantMismatch(item.Model, engines, label, cfg)
			}
		} else if !(item.Engine == "mlx" && cfg.MlxModels[item.Model] == "") {
			ql, qc := bpPeerQuant(item.Engine, item.Model, cfg)
			rec["quant"], rec["quant_class"] = ql, qc
		}
		rec["quant_matched"] = unmatched == ""
	}
	if res.Cell.Counts != nil {
		rec["counts"] = res.Cell.Counts
	}
	if len(res.Cell.Rates) > 0 {
		lo, hi := bpMinMax(res.Cell.Rates)
		rec["mean"] = math.Round(bpMean(res.Cell.Rates)*10) / 10
		rec["spread"] = math.Round((hi-lo)*10) / 10
	}
	return rec, unmatched
}

func runBenchPeer(args []string) int {
	if len(args) < 1 {
		fmt.Fprintln(os.Stderr, "usage: repotool bench-peer <results.json>")
		return 2
	}
	outPath := args[0]
	label := "bench-peer " + strings.Join(args, " ")
	release, err := tlHoldExclusive(label, bpEnvFloat("BENCH_LOCK_WAIT", 0))
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return tlBusyRC
	}
	defer release()

	active := &bpActiveProc{}
	unsub := bpInstallTermSignals(func(_ os.Signal) {
		active.StopNow()
		release()
		os.Exit(143)
	})
	defer unsub()

	cfg, err := bpLoadConfig(outPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	prompts, err := bpLoadPrompts(cfg.PromptsPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "load prompts %s: %v\n", cfg.PromptsPath, err)
		return 1
	}
	plan, engines, nEmbed, err := bpBuildPlan(cfg)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	if err := bpMissingPrompts(plan, prompts, cfg.PromptsPath); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	models, _ := bpPlanModels(os.Getenv("BENCH_MODELS"), cfg.Models)
	selectedPaths := bpSelectedBenchPaths(models, bpPlanVision(os.Getenv("BENCH_VISION")), cfg.VisionModelPath, cfg.Models, cfg.GoinferMoePath)
	if err := bpPreflight(cfg, selectedPaths, nil, nil, nil, nil, nil, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}

	out, done := bpLoadResumeState(outPath, cfg)

	quads := bpEnvInt("BENCH_ABBA", 0)
	plan = bpABBAPlan(plan, quads)
	if quads > 0 {
		fmt.Fprintf(os.Stdout, "# BENCH_ABBA=%d: each group runs %d mirrored quad(s) of restarted cells (A B, B A)\n", quads, quads)
	}
	fmt.Fprintf(os.Stdout, "# %d cells planned, %d already done\n", len(plan), len(done))

	seenModels := map[string]bool{}
	var checkModels []string
	for _, c := range plan {
		if (c.Phase == "A" || c.Phase == "B" || c.Phase == "C") && !seenModels[c.Model] {
			seenModels[c.Model] = true
			checkModels = append(checkModels, c.Model)
		}
	}
	sort.Strings(checkModels)
	for _, mk := range checkModels {
		why := bpQuantMismatch(mk, engines, "", cfg)
		if why != "" && !cfg.AllowUnmatched {
			fmt.Fprintf(os.Stderr, "REFUSED: the arms do not share a quant class: %s. Match goinfer's quant to the peer's (BENCH_QUANT_OVERRIDE), or set BENCH_UNMATCHED=1 to run and mark every cell unmatched.\n", why)
			return 1
		}
		msg := why
		if msg == "" {
			msg = "the arms share a quant class (or goinfer's is chosen at load: checked per cell)"
		}
		fmt.Fprintf(os.Stdout, "# quant %s: %s\n", mk, msg)
	}

	limitS := bpEnvFloat("BENCH_IDLE_WAIT", 600)
	stepS := bpEnvFloat("BENCH_VOID_WAIT", 20)
	swapStop := bpEnvInt("BENCH_SWAP_VOID_STOP", 0)
	for _, item := range plan {
		if done[item.Key()] {
			fmt.Fprintf(os.Stdout, "# skip (done): %+v\n", item)
			continue
		}
		gate, err := bpGateCellIdle(cfg, os.Stdout)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		var needMB int
		var needSrc string
		var hasNeed bool
		if item.Phase == "A" || item.Phase == "B" || item.Phase == "C" {
			needMB, needSrc, hasNeed = bpFitNeed(item.Model, os.Getenv("BENCH_FIT_NEED_GB"), cfg.FitNeed, cfg.Models)
		}
		t0 := time.Now()
		res, swapVoids, err := bpRunWithSwapVoids(swapStop, func() (bpStartCleanResult, error) {
			sc, err := bpStartClean(cfg, bpMachineState, float64(needMB), func() bpCellResult {
				switch item.Phase {
				case "D":
					return bpRunEmbedCell(cfg, active, item.Engine, item.Depth, nEmbed)
				case "E":
					return bpRunVisionCell(cfg, active, item.Engine)
				default:
					return bpRunCell(cfg, prompts, active, item.Engine, item.Model, item.Depth, item.Config, item.Backend)
				}
			}, nil, limitS, stepS, os.Stdout)
			if err != nil {
				return bpStartCleanResult{}, err
			}
			return bpApplyCellEndCheck(cfg, sc, float64(needMB), nil, nil, os.Stdout), nil
		}, os.Stdout)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		res.Machine["gate"] = gate
		if hasNeed {
			res.Machine["fit_need_mb"] = needMB
			res.Machine["fit_need_source"] = needSrc
		} else {
			res.Machine["fit_need_mb"] = nil
			res.Machine["fit_need_source"] = nil
		}
		res.Machine["fit_need_lower_bound"] = bpNeedIsLowerBound(needSrc)

		rec, unmatched := bpBuildCellRecord(cfg, prompts, engines, item, res, swapVoids, time.Since(t0))
		out = append(out, rec)
		line, _ := json.Marshal(rec)
		fmt.Fprintln(os.Stdout, string(line))
		_ = bpWriteResults(outPath, out)
		if unmatched != "" && !cfg.AllowUnmatched {
			fmt.Fprintf(os.Stderr, "REFUSED after this cell: goinfer loaded a quant the peers do not share: %s. The cell is recorded with quant_matched false; match the quants, or set BENCH_UNMATCHED=1.\n", unmatched)
			return 1
		}
	}
	return 0
}
