package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	bppGPort = 8098
	bppOPort = 11498
	bppMPort = 8099
)

func bppUniq(i int) string {
	return fmt.Sprintf("Session %04d. ", i)
}

func bppParseOpenAI(line string) (string, *int) {
	if !strings.HasPrefix(line, "data: ") {
		return "", nil
	}
	body := line[6:]
	if body == "[DONE]" {
		return "", nil
	}
	var d map[string]any
	if err := json.Unmarshal([]byte(body), &d); err != nil {
		return "", nil
	}
	var ptok *int
	if u, ok := d["usage"].(map[string]any); ok {
		if f, ok := vrNum(u["prompt_tokens"]); ok && f > 0 {
			n := int(f)
			ptok = &n
		}
	}
	ch, _ := d["choices"].([]any)
	if len(ch) == 0 {
		return "", ptok
	}
	c0, _ := ch[0].(map[string]any)
	dl, _ := c0["delta"].(map[string]any)
	txt, _ := dl["content"].(string)
	return txt, ptok
}

func bppParseOllama(line string) (string, *int) {
	var d map[string]any
	if err := json.Unmarshal([]byte(line), &d); err != nil {
		return "", nil
	}
	var ptok *int
	if f, ok := vrNum(d["prompt_eval_count"]); ok && f > 0 {
		n := int(f)
		ptok = &n
	}
	msg, _ := d["message"].(map[string]any)
	txt, _ := msg["content"].(string)
	return txt, ptok
}

func bppTTFT(url string, payload map[string]any, parse func(string) (string, *int)) (float64, bool, *int, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return 0, false, nil, err
	}
	client := &http.Client{Timeout: 900 * time.Second}
	tSend := time.Now()
	resp, err := client.Post(url, "application/json", bytes.NewReader(body))
	if err != nil {
		return 0, false, nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return 0, false, nil, fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(msg)))
	}
	var first float64
	hasFirst := false
	var ptok *int
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		txt, p := parse(line)
		if p != nil {
			ptok = p
		}
		if txt != "" && !hasFirst {
			first = time.Since(tSend).Seconds()
			hasFirst = true
		}
	}
	return first, hasFirst, ptok, sc.Err()
}

func bppMedian(xs []float64) float64 {
	cp := append([]float64(nil), xs...)
	sort.Float64s(cp)
	n := len(cp)
	if n == 0 {
		return 0
	}
	if n%2 == 1 {
		return cp[n/2]
	}
	return (cp[n/2-1] + cp[n/2]) / 2
}

type bppEngine struct {
	name       string
	modelKey   string
	backend    string
	extraFlags []string
	outPath    string
	mlxModels  map[string]string
	serveCPU   string
	serveCUDA  string
	serveMetal string
	ollamaBin  string
	ollamaMods string
	path       string
	tag        string
	cmd        *exec.Cmd
	port       int
	url        string
	parse      func(string) (string, *int)
}

func (e *bppEngine) Start() error {
	switch e.name {
	case "goinfer", "goinfer_exact":
		var argv []string
		switch e.backend {
		case "cpu":
			argv = []string{e.serveCPU, "-model", "bench=" + e.path, "-addr", fmt.Sprintf("127.0.0.1:%d", bppGPort), "-quant", bpEnvOr("GOINFER_CPU_QUANT", "int4")}
		case "metal":
			argv = []string{e.serveMetal, "-model", "bench=" + e.path, "-backend", "metal", "-addr", fmt.Sprintf("127.0.0.1:%d", bppGPort), "-quant", "int4"}
		default:
			argv = []string{e.serveCUDA, "-model", "bench=" + e.path, "-backend", "cuda", "-addr", fmt.Sprintf("127.0.0.1:%d", bppGPort), "-quant", "int4"}
		}
		if e.backend != "cpu" && !bpContains(e.extraFlags, "--exact-prefill") {
			argv = append(argv, "-require-backend")
		}
		argv = append(argv, e.extraFlags...)
		argv = append(argv, bpSplitShell(os.Getenv("BENCH_GOINFER_ARGS"))...)
		logDir := os.Getenv("BENCH_SERVE_LOG_DIR")
		if logDir == "" {
			abs, _ := filepath.Abs(e.outPath)
			logDir = filepath.Join(filepath.Dir(abs), "serve-logs")
		}
		_ = os.MkdirAll(logDir, 0o755)
		lf, err := os.OpenFile(filepath.Join(logDir, fmt.Sprintf("prefill-%s-%s-%s.log", e.name, e.backend, e.modelKey)), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			return err
		}
		e.cmd = exec.Command(argv[0], argv[1:]...)
		e.cmd.Stderr = lf
		bpSetProcGroup(e.cmd)
		err = e.cmd.Start()
		_ = lf.Close()
		if err != nil {
			e.cmd = nil
			return err
		}
		e.port = bppGPort
		e.url = fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", bppGPort)
		e.parse = bppParseOpenAI

	case "mlx":
		mlxModel := e.mlxModels[e.modelKey]
		if mlxModel == "" {
			return fmt.Errorf("mlx: no MLX_MODELS entry for %q — set MLX_MODELS env to enable", e.modelKey)
		}
		e.cmd = exec.Command(bpEnvOr("MLX_SERVER_BIN", "mlx_lm.server"), "--model", mlxModel, "--port", strconv.Itoa(bppMPort))
		bpSetProcGroup(e.cmd)
		if err := e.cmd.Start(); err != nil {
			e.cmd = nil
			return err
		}
		e.port = bppMPort
		e.url = fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", bppMPort)
		e.parse = bppParseOpenAI

	default:
		e.cmd = exec.Command(e.ollamaBin, "serve")
		e.cmd.Env = append(os.Environ(), fmt.Sprintf("OLLAMA_HOST=127.0.0.1:%d", bppOPort), "OLLAMA_MODELS="+e.ollamaMods)
		bpSetProcGroup(e.cmd)
		if err := e.cmd.Start(); err != nil {
			e.cmd = nil
			return err
		}
		e.port = bppOPort
		e.url = fmt.Sprintf("http://127.0.0.1:%d/api/chat", bppOPort)
		e.parse = bppParseOllama
	}
	if !bpWaitPort(e.port, 240*time.Second) {
		e.Stop()
		return fmt.Errorf("%s: server did not come up", e.name)
	}
	return nil
}

func (e *bppEngine) Stop() {
	bpStopProc(e.cmd, 45*time.Second, 2*time.Second)
	e.cmd = nil
}

func (e *bppEngine) Payload(text string) map[string]any {
	if e.name == "goinfer" || e.name == "goinfer_exact" {
		return map[string]any{
			"model": "bench", "stream": true, "max_tokens": 1, "temperature": 0,
			"stream_options": map[string]any{"include_usage": true},
			"messages":       []map[string]any{{"role": "user", "content": text}},
		}
	}
	if e.name == "mlx" {
		return map[string]any{
			"model": e.mlxModels[e.modelKey], "stream": true, "max_tokens": 1, "temperature": 0,
			"stream_options": map[string]any{"include_usage": true},
			"messages":       []map[string]any{{"role": "user", "content": text}},
		}
	}
	ngpu := 99
	if e.backend == "cpu" {
		ngpu = 0
	}
	return map[string]any{
		"model":    e.tag,
		"stream":   true,
		"options":  map[string]any{"temperature": 0, "num_predict": 1, "num_gpu": ngpu},
		"messages": []map[string]any{{"role": "user", "content": text}},
	}
}

func (e *bppEngine) Measure(base string, n int) ([]float64, *int) {
	_, _, _, _ = bppTTFT(e.url, e.Payload(bppUniq(9000)+base), e.parse)
	var out []float64
	var ptoks []float64
	for i := 0; i < n; i++ {
		t, ok, p, err := bppTTFT(e.url, e.Payload(bppUniq(i)+base), e.parse)
		if err != nil {
			continue
		}
		if ok && t > 0 {
			out = append(out, t)
		}
		if p != nil && *p > 0 {
			ptoks = append(ptoks, float64(*p))
		}
	}
	var medTok *int
	if len(ptoks) > 0 {
		m := int(math.Round(bppMedian(ptoks)))
		medTok = &m
	}
	return out, medTok
}

func (e *bppEngine) CacheCheck(base string) *float64 {
	_, _, _, _ = bppTTFT(e.url, e.Payload(bppUniq(8000)+base), e.parse)
	var fresh, rep []float64
	for i := 0; i < 2; i++ {
		if t, ok, _, err := bppTTFT(e.url, e.Payload(bppUniq(8100+i)+base), e.parse); err == nil && ok && t > 0 {
			fresh = append(fresh, t)
		}
	}
	repPayload := e.Payload(bppUniq(8200) + base)
	_, _, _, _ = bppTTFT(e.url, repPayload, e.parse)
	for i := 0; i < 2; i++ {
		if t, ok, _, err := bppTTFT(e.url, repPayload, e.parse); err == nil && ok && t > 0 {
			rep = append(rep, t)
		}
	}
	if len(fresh) == 0 || len(rep) == 0 {
		return nil
	}
	r := bppMedian(rep) / bppMedian(fresh)
	return &r
}

type bppMarginalPoint struct {
	Tokens float64
	TTFT   float64
}

func bppFitMarginal(pts []bppMarginalPoint) map[string]any {
	if len(pts) < 3 {
		return nil
	}
	n := float64(len(pts))
	var sx, sy, sxx, sxy float64
	for _, p := range pts {
		sx += p.Tokens
		sy += p.TTFT
		sxx += p.Tokens * p.Tokens
		sxy += p.Tokens * p.TTFT
	}
	den := n*sxx - sx*sx
	if den == 0 {
		return nil
	}
	slope := (n*sxy - sx*sy) / den
	intercept := (sy - slope*sx) / n
	if slope <= 0 {
		return nil
	}
	var local []map[string]any
	for i := 0; i+1 < len(pts); i++ {
		x0, y0 := pts[i].Tokens, pts[i].TTFT
		x1, y1 := pts[i+1].Tokens, pts[i+1].TTFT
		if x1 > x0 {
			ms := (y1 - y0) / (x1 - x0) * 1000
			var tokS any
			if ms > 0 {
				tokS = math.Round(1000.0/ms*10) / 10
			}
			local = append(local, map[string]any{
				"from":         x0,
				"to":           x1,
				"ms_per_token": math.Round(ms*10000) / 10000,
				"tok_s":        tokS,
			})
		}
	}
	entry := map[string]any{
		"marginal_tok_s":    math.Round(1.0/slope*10) / 10,
		"ms_per_token":      math.Round(slope*1000*10000) / 10000,
		"fixed_overhead_ms": math.Round(intercept*1000*10) / 10,
		"local":             local,
	}
	if intercept < 0 {
		entry["LINEAR_FIT_INVALID"] = "negative fitted overhead: TTFT is superlinear in K, so marginal_tok_s is not a constant for this engine -- read `local` instead"
	}
	return entry
}

func runBenchPeerPrefill(args []string) int {
	fs := flag.NewFlagSet("bench-peer-prefill", flag.ContinueOnError)
	modelsFlag := fs.String("models", "0.5B,1.5B", "comma-separated model keys")
	depthsFlag := fs.String("depths", "512,1024,2048", "comma-separated depths")
	nFlag := fs.Int("n", 6, "distinct prompts per cell")
	backendFlag := fs.String("backend", "cuda", "cuda|cpu|metal")
	verifyNoCache := fs.Bool("verify-nocache", true, "run repeat-vs-fresh cache check")
	cacheBar := fs.Float64("cache-bar", 0.80, "repeat/fresh threshold")
	requireScaling := fs.Bool("require-scaling", true, "refuse if TTFT does not rise with depth")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() < 1 {
		fmt.Fprintln(os.Stderr, "usage: repotool bench-peer-prefill [flags] <out.json>")
		return 2
	}
	outPath := fs.Arg(0)
	label := "bench-peer-prefill " + strings.Join(args, " ")
	release, err := tlHoldExclusive(label, bpEnvFloat("BENCH_LOCK_WAIT", 0))
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return tlBusyRC
	}
	defer release()

	root := clFindRepoRoot()
	prompts, err := bpLoadPrompts(filepath.Join(root, "scripts", "prompts.json"))
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	eh := bpExpandHome
	serveCUDA := bpEnvOr("GOINFER_SERVE_CUDA", eh("~/bench-cur/serve-cuda"))
	serveCPU := bpEnvOr("GOINFER_SERVE_CPU", eh("~/bench-cur/serve-cpu"))
	serveMetal := bpEnvOr("GOINFER_SERVE_METAL", eh("~/bench-cur/serve-metal"))
	ollamaBin := bpEnvOr("OLLAMA_BIN", eh("~/ollama-0325/bin/ollama"))
	ollamaMods := bpEnvOr("OLLAMA_MODELS", eh("~/ollama-0325/models"))
	mlxModels := map[string]string{}
	_ = json.Unmarshal([]byte(bpEnvOr("MLX_MODELS", "{}")), &mlxModels)
	modelsMap := map[string][2]string{
		"0.5B": {eh("~/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"), "q05"},
		"1.5B": {eh("~/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"), "q15"},
		"7B":   {eh("~/models/qwen2.5-7b-instruct-q4_k_m.gguf"), "q7b"},
	}

	host, _ := os.Hostname()
	driver := bpSh("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader")
	if driver == "" {
		driver = bpSh("sw_vers", "-productVersion")
	}
	hdr := map[string]any{
		"utc":            time.Now().UTC().Format("2006-01-02T15:04:05Z"),
		"host":           host,
		"driver":         driver,
		"gpu":            bpSh("nvidia-smi", "--query-gpu=name", "--format=csv,noheader"),
		"kernel":         bpSh("uname", "-r"),
		"distro":         bpSh("sh", "-c", `. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME"`),
		"goinfer_commit": bpSh("git", "-C", root, "rev-parse", "--short", "HEAD"),
		"goinfer_dirty":  bpSh("git", "-C", root, "status", "--porcelain") != "",
		"peer_version":   bpOllamaVersion(ollamaBin),
		"loadavg":        vrReadLoadAvg(),
	}
	var specs []bppEngineSpec
	if *backendFlag == "metal" {
		specs = []bppEngineSpec{{name: "goinfer_exact", flags: []string{"--exact-prefill"}}, {name: "goinfer"}, {name: "ollama"}}
		if len(mlxModels) > 0 {
			specs = append(specs, bppEngineSpec{name: "mlx"})
		}
	} else {
		specs = []bppEngineSpec{{name: "goinfer"}, {name: "ollama"}}
	}

	modelList := strings.Split(*modelsFlag, ",")
	var depthList []int
	for _, s := range strings.Split(*depthsFlag, ",") {
		if n, err := strconv.Atoi(strings.TrimSpace(s)); err == nil {
			depthList = append(depthList, n)
		}
	}
	var results, cacheChk []map[string]any
	for _, mk := range modelList {
		mk = strings.TrimSpace(mk)
		mp, ok := modelsMap[mk]
		if !ok {
			continue
		}
		for _, depth := range depthList {
			key := fmt.Sprintf("%s:%d", mk, depth)
			pe, ok := prompts[key]
			if !ok {
				fmt.Fprintf(os.Stdout, "skip %s: not in prompts.json\n", key)
				continue
			}
			cell := map[string]any{"model": mk, "depth": depth, "calibrated_tokens": pe.Tokens}
			for _, sp := range specs {
				eng := &bppEngine{
					name: sp.name, modelKey: mk, backend: *backendFlag, extraFlags: sp.flags,
					outPath: outPath, mlxModels: mlxModels,
					serveCPU: serveCPU, serveCUDA: serveCUDA, serveMetal: serveMetal,
					ollamaBin: ollamaBin, ollamaMods: ollamaMods, path: mp[0], tag: mp[1],
				}
				if err := eng.Start(); err != nil {
					fmt.Fprintf(os.Stdout, "  [skip] %s %s: %v\n", sp.name, key, err)
					continue
				}
				if *verifyNoCache {
					r := eng.CacheCheck(pe.Text)
					cacheChk = append(cacheChk, map[string]any{"model": mk, "depth": depth, "engine": sp.name, "repeat_over_new": vrFloatOrNil(r)})
					if r != nil {
						note := "no caching detected on identical prompts"
						if *r < *cacheBar {
							note = "caches; fresh prompts miss it (healthy)"
						}
						fmt.Fprintf(os.Stdout, "  [cache-check] %-12s %s repeat/fresh=%.2f  %s\n", sp.name, key, *r, note)
					}
				}
				ts, ptok := eng.Measure(pe.Text, *nFlag)
				eng.Stop()
				if len(ts) == 0 {
					cell[sp.name] = map[string]any{"error": "no timings"}
					continue
				}
				med := bppMedian(ts)
				tok := pe.Tokens
				if ptok != nil {
					tok = *ptok
				}
				lo, hi := bpMinMax(ts)
				allMS := make([]float64, len(ts))
				for i, t := range ts {
					allMS[i] = math.Round(t*1000*10) / 10
				}
				cell[sp.name] = map[string]any{
					"ttft_ms_median": math.Round(med*1000*10) / 10,
					"ttft_ms_all":    allMS,
					"prompt_tokens":  tok,
					"ttft_tok_s":     math.Round(float64(tok)/med*10) / 10,
					"spread_pct":     math.Round(100*(hi-lo)/med*10) / 10,
				}
			}
			results = append(results, cell)
		}
	}

	scaling, marg, err := bppComputeScalingAndMarginal(engineNames(specs), modelList, results, *requireScaling)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 2
	}

	payload := map[string]any{
		"header":        hdr,
		"cache_check":   cacheChk,
		"scaling_check": scaling,
		"marginal":      marg,
		"cells":         results,
	}
	b, _ := json.MarshalIndent(payload, "", "  ")
	if err := os.WriteFile(outPath, append(b, '\n'), 0o644); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	fmt.Fprintf(os.Stdout, "\nwrote %s\n", outPath)
	return 0
}

type bppEngineSpec struct {
	name  string
	flags []string
}

func engineNames(specs []bppEngineSpec) []string {
	out := make([]string, len(specs))
	for i, s := range specs {
		out[i] = s.name
	}
	return out
}

func bppComputeScalingAndMarginal(engines, modelList []string, results []map[string]any, requireScaling bool) (map[string]any, map[string]any, error) {
	scaling := map[string]any{}
	marg := map[string]any{}
	for _, name := range engines {
		for _, mk := range modelList {
			mk = strings.TrimSpace(mk)
			type pt struct {
				depth int
				ms    float64
				toks  float64
			}
			var pts []pt
			for _, c := range results {
				if c["model"] != mk {
					continue
				}
				ec, ok := c[name].(map[string]any)
				if !ok || ec["error"] != nil {
					continue
				}
				ms, _ := vrNum(ec["ttft_ms_median"])
				tk, _ := vrNum(ec["prompt_tokens"])
				d, _ := vrNum(c["depth"])
				pts = append(pts, pt{depth: int(d), ms: ms, toks: tk})
			}
			sort.Slice(pts, func(i, j int) bool { return pts[i].depth < pts[j].depth })
			if len(pts) >= 2 {
				lo, hi := pts[0], pts[len(pts)-1]
				grow := hi.ms / lo.ms
				dr := float64(hi.depth) / float64(lo.depth)
				scaling[name+":"+mk] = map[string]any{
					"depths":       []int{lo.depth, hi.depth},
					"ttft_ms":      []float64{lo.ms, hi.ms},
					"ttft_growth":  math.Round(grow*100) / 100,
					"depth_growth": math.Round(dr*100) / 100,
				}
				if requireScaling && dr >= 2 && grow < 1.5 {
					return nil, nil, fmt.Errorf("REFUSING: %s %s TTFT barely moved across depths (%d->%d tokens, %.0f->%.0f ms, %.2fx)",
						name, mk, lo.depth, hi.depth, lo.ms, hi.ms, grow)
				}
			}
			if len(pts) >= 3 {
				mpts := make([]bppMarginalPoint, len(pts))
				for i, p := range pts {
					mpts[i] = bppMarginalPoint{Tokens: p.toks, TTFT: p.ms / 1000.0}
				}
				if entry := bppFitMarginal(mpts); entry != nil {
					marg[name+":"+mk] = entry
				}
			}
		}
	}
	return scaling, marg, nil
}
