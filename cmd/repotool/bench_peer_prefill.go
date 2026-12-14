package main

import (
	"bufio"
	"bytes"
	"cmp"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"math"
	"net/http"
	"os"
	"os/exec"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"
)

func bppUniq(i int) string {
	return fmt.Sprintf("Session %04d. ", i)
}

// bppChunk is what the first-token mode reads from one streamed line: its text, the prompt-token count, and the count of
// generated tokens when the engine reports one.
type bppChunk struct {
	Text      string
	PromptTok *int
	Generated int
}

func bppParseOpenAI(line string) bppChunk {
	if !strings.HasPrefix(line, "data: ") {
		return bppChunk{}
	}
	body := line[6:]
	if body == "[DONE]" {
		return bppChunk{}
	}
	var d map[string]any
	if err := json.Unmarshal([]byte(body), &d); err != nil {
		return bppChunk{}
	}
	var c bppChunk
	if u, ok := d["usage"].(map[string]any); ok {
		if f, ok := vrNum(u["prompt_tokens"]); ok && f > 0 {
			n := int(f)
			c.PromptTok = &n
		}
		if f, ok := vrNum(u["completion_tokens"]); ok && f > 0 {
			c.Generated = int(f)
		}
	}
	ch, _ := d["choices"].([]any)
	if len(ch) == 0 {
		return c
	}
	c0, _ := ch[0].(map[string]any)
	dl, _ := c0["delta"].(map[string]any)
	c.Text = bppFirstText(dl, "content", "reasoning_content", "reasoning")
	return c
}

// bppFirstText is the first non-empty string among a streamed message's text fields. A model that reasons before it
// answers streams its first tokens in the reasoning field, and those are first tokens too.
func bppFirstText(msg map[string]any, fields ...string) string {
	for _, f := range fields {
		if txt, _ := msg[f].(string); txt != "" {
			return txt
		}
	}
	return ""
}

func bppParseOllama(line string) bppChunk {
	var d map[string]any
	if err := json.Unmarshal([]byte(line), &d); err != nil {
		return bppChunk{}
	}
	var c bppChunk
	if f, ok := vrNum(d["prompt_eval_count"]); ok && f > 0 {
		n := int(f)
		c.PromptTok = &n
	}
	if done, _ := d["done"].(bool); done {
		if f, ok := vrNum(d["eval_count"]); ok && f > 0 {
			c.Generated = int(f)
		}
	}
	msg, _ := d["message"].(map[string]any)
	c.Text = bppFirstText(msg, "content", "thinking")
	return c
}

// bppReply is one timed request: seconds to its first token, whether it had one, the prompt-token count the engine
// reported, and whether the first token was read from the engine's count of generated tokens rather than from text.
type bppReply struct {
	Secs      float64
	HasFirst  bool
	PromptTok *int
	ByCount   bool
}

// bppTTFT times one streamed request to its first token: the first chunk with text or, when no chunk carries text, the
// first chunk that counts a generated token. A one-token request whose token the engine's parser hides (a reasoning
// model's channel opener) streams no text, but the engine has prefilled and sampled it when it reports the count.
func bppTTFT(url string, payload map[string]any, parse func(string) bppChunk) (bppReply, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return bppReply{}, err
	}
	client := &http.Client{Timeout: 900 * time.Second}
	tSend := time.Now()
	resp, err := client.Post(url, "application/json", bytes.NewReader(body))
	if err != nil {
		return bppReply{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 400 {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return bppReply{}, fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(msg)))
	}
	var r bppReply
	var counted float64
	hasCounted := false
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		c := parse(line)
		if c.PromptTok != nil {
			r.PromptTok = c.PromptTok
		}
		if c.Text != "" && !r.HasFirst {
			r.Secs, r.HasFirst = time.Since(tSend).Seconds(), true
		}
		if c.Generated > 0 && !hasCounted {
			counted, hasCounted = time.Since(tSend).Seconds(), true
		}
	}
	if !r.HasFirst && hasCounted {
		r.Secs, r.HasFirst, r.ByCount = counted, true, true
	}
	return r, sc.Err()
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

// bppArm is one engine of a first-token cell. GoinferArgs are extra server flags of a goinfer arm.
type bppArm struct {
	Engine      string
	GoinferArgs []string
}

// bppPlanArms reads the -engines list. An empty list is goinfer and Ollama, with goinfer's exact prefill ahead of them
// on Metal.
func bppPlanArms(raw, backend string) ([]bppArm, error) {
	names := strings.FieldsFunc(raw, func(r rune) bool { return r == ',' || r == ' ' })
	if len(names) == 0 {
		names = []string{"goinfer", "ollama"}
		if backend == "metal" {
			names = []string{"goinfer_exact", "goinfer", "ollama"}
		}
	}
	known := []string{"goinfer", "goinfer_exact", "ollama", "ollama_old", "llamacpp", "mlx"}
	var arms []bppArm
	for _, n := range names {
		if !slices.Contains(known, n) {
			return nil, fmt.Errorf("-engines: unknown engine %q; known: %v", n, known)
		}
		if slices.ContainsFunc(arms, func(a bppArm) bool { return a.Engine == n }) {
			return nil, fmt.Errorf("-engines: %s is named twice", n)
		}
		arm := bppArm{Engine: n}
		if n == "goinfer_exact" {
			arm.GoinferArgs = []string{"--exact-prefill"}
		}
		arms = append(arms, arm)
	}
	return arms, nil
}

func bppArmNames(arms []bppArm) []string {
	out := make([]string, len(arms))
	for i, a := range arms {
		out[i] = a.Engine
	}
	return out
}

// bppOpts are one first-token session's settings: the backend, the timed requests a cell (N), the token budget of each
// request (NGen), the num_gpu an Ollama request carries on a GPU cell (zero sends none) and whether each arm's prompt
// cache is checked first.
type bppOpts struct {
	Backend           string
	N, NGen           int
	OllamaNumGPU      int
	VerifyNoCache     bool
	VerifyNoCacheOnce bool
}

// bppTokenGate is the first-token mode's token gate. A request is timed to its first token, so the count an engine can
// under-deliver is the prompt's: the gate voids an arm when a request gave no first token, when the engine reported no
// prompt-token count, or when it reported under bpTokenGateFraction of the calibrated prompt (a truncated prompt, or a
// cache hit that skipped most of it).
func bppTokenGate(promptTokens []*int, firsts, n, calibrated int) map[string]any {
	threshold := max(int(float64(calibrated)*bpTokenGateFraction), bpTokenGateFloor)
	rule := fmt.Sprintf("void if any of %d requests gave no first token or no prompt-token count, or under %d of the %d calibrated prompt tokens", n, threshold, calibrated)
	void := func(reason string) map[string]any {
		return map[string]any{"verdict": "void", "reason": reason, "threshold": threshold, "rule": rule}
	}
	if firsts < n {
		return void(fmt.Sprintf("%d of %d requests gave no first token", n-firsts, n))
	}
	lo := -1
	for _, p := range promptTokens {
		if p == nil || *p == 0 {
			return void("engine reported no prompt-token count")
		}
		if lo < 0 || *p < lo {
			lo = *p
		}
	}
	if lo < 0 {
		return void("no requests")
	}
	verdict := "void"
	if lo >= calibrated {
		verdict = "ok"
	} else if lo >= threshold {
		verdict = "short"
	}
	return map[string]any{"verdict": verdict, "min": lo, "threshold": threshold, "rule": rule}
}

// bppCacheCheck times a repeated prompt against fresh ones and returns repeat over fresh, or nil when a request failed.
// Under the bar, the engine caches a repeated prompt and the unique prefix of each timed request is what defeats it.
func bppCacheCheck(send func(i int) (bppReply, error)) *float64 {
	med := func(idx func(i int) int) (float64, bool) {
		var ts []float64
		for i := range 2 {
			if r, err := send(idx(i)); err == nil && r.HasFirst && r.Secs > 0 {
				ts = append(ts, r.Secs)
			}
		}
		return bppMedian(ts), len(ts) > 0
	}
	_, _ = send(8000)
	fresh, okFresh := med(func(i int) int { return 8100 + i })
	_, _ = send(8200)
	rep, okRep := med(func(int) int { return 8200 })
	if !okFresh || !okRep {
		return nil
	}
	return new(rep / fresh)
}

// bppRunArm serves one first-token cell on one engine: it starts the engine's server, sends a warm-up, checks the prompt
// cache when asked, then times o.N requests to their first token, each prompt opening with a prefix no earlier request
// had, and reads the server's memory before stopping it. Every engine is sent the cell's prompt, the greedy sampling
// fields with their seed, the token budget and the context.
func bppRunArm(cfg *bpConfig, active *bpActiveProc, arm bppArm, o bppOpts, model string, depth int, pe bpPromptEntry) bpCellResult {
	swap := cfg.swapWatch()
	var cmd *exec.Cmd
	var mem *bpMemWatch
	defer func() {
		swap.Stop()
		if mem != nil {
			mem.Stop()
		}
		if cmd != nil {
			bpStopProc(cmd, 45*time.Second, cfg.StopSettle)
			active.Set(nil)
		}
	}()
	counts := map[string]any{}
	fail := func(msg string) bpCellResult {
		counts["swap"] = swap.Stop()
		return bpCellResult{Err: cmp.Or(swap.VoidReason(), msg), Counts: counts}
	}

	base, prompt := bpPromptTexts(pe)[0], ""
	spec := bpCellSpec{
		Engine: arm.Engine, Model: model, Backend: o.Backend, Config: "greedy", Depth: depth, NGen: o.NGen,
		Ctx: bpCellCtx(cfg.DeepCtx, cfg.CtxPin), LogPrefix: "prefill-",
		GoinferArgs: arm.GoinferArgs, RequireBackend: arm.Engine != "goinfer_exact", OllamaNumGPU: o.OllamaNumGPU,
	}
	srv, startErr := bpStartCellServer(cfg, spec, func() string { return prompt })
	if startErr != "" {
		return fail(startErr)
	}
	cmd = srv.cmd
	active.Set(cmd)
	swap.Start(cmd.Process.Pid)
	mem = newBPMemWatch(cfg.memSource(o.Backend), cmd.Process.Pid).Start()
	loadTimeout := time.Duration(cfg.LoadTimeoutS) * time.Second
	if bpMoeModels[model] {
		loadTimeout = 900 * time.Second
	}
	if !bpWaitCellServer(srv, arm.Engine, loadTimeout) {
		msg := "server did not come up"
		if tail := bpLogTail(srv.logPath, srv.logOffset); tail != "" && !bpIsGoinfer(arm.Engine) {
			msg += ": " + tail
		}
		return fail(msg)
	}
	if bpIsGoinfer(arm.Engine) {
		decodePath, refusal := bpCellDecodePath(cfg, srv, spec)
		if decodePath != "" {
			counts["decode_path"] = decodePath
		}
		if refusal != "" && arm.Engine != "goinfer_exact" {
			return fail(refusal)
		}
	}

	parse := bppParseOpenAI
	if arm.Engine == "ollama" || arm.Engine == "ollama_old" {
		parse = bppParseOllama
	}
	send := func(i int) (bppReply, error) {
		prompt = bppUniq(i) + base
		return bppTTFT(srv.url, srv.mkPayload(), parse)
	}
	if _, err := send(9000); err != nil {
		return fail(fmt.Sprintf("warmup failed: %v", err))
	}
	if o.VerifyNoCache {
		counts["cache_repeat_over_new"] = vrFloatOrNil(bppCacheCheck(send))
	}

	var ttfts []float64
	var ptoks []*int
	var lastErr error
	byCount := 0
	mem.Measure()
	for i := range o.N {
		r, err := send(i)
		if err != nil {
			lastErr = err
			continue
		}
		ptoks = append(ptoks, r.PromptTok)
		if r.HasFirst && r.Secs > 0 {
			ttfts = append(ttfts, r.Secs)
			mem.Mark()
			if r.ByCount {
				byCount++
			}
		}
	}
	memRec := mem.Finish()
	counts["swap"] = swap.Stop()
	if why := swap.VoidReason(); why != "" {
		return bpCellResult{Err: why, Counts: counts}
	}
	ptokOut := make([]any, len(ptoks))
	for i, p := range ptoks {
		if p != nil {
			ptokOut[i] = *p
		}
	}
	counts["prompt_tokens_all"] = ptokOut
	counts["first_token_by_count"] = byCount
	counts["token_gate"] = bppTokenGate(ptoks, len(ttfts), o.N, pe.Tokens)
	counts["mem"] = memRec
	counts["system_info"] = bpSystemInfoOrNil(arm.Engine, srv)
	if lastErr != nil {
		counts["request_error"] = lastErr.Error()
	}
	return bpCellResult{Rates: ttfts, Counts: counts}
}

// bppArmRecord is one arm's entry in a first-token cell: the timings in the keys the November files carry, and beside
// them what the gates and the grader read. unmatched is the refusal when goinfer loaded a quant class the peers do not share.
func bppArmRecord(cfg *bpConfig, arm bppArm, o bppOpts, engines []string, model string, pe bpPromptEntry, res bpStartCleanResult, swapVoids []string, elapsed time.Duration) (rec map[string]any, unmatched string) {
	scfg := bpConfigs["greedy"]
	sent := maps.Clone(bpSentFields(scfg, arm.Engine))
	if (arm.Engine == "ollama" || arm.Engine == "ollama_old") && o.OllamaNumGPU != 0 && o.Backend != "cpu" {
		sent["num_gpu"] = o.OllamaNumGPU
	}
	rec = map[string]any{
		"sent": sent, "ngen": o.NGen, "ctx": nil,
		"machine": res.Machine, "secs": math.Round(elapsed.Seconds()*10) / 10,
	}
	if arm.Engine != "mlx" {
		rec["ctx"] = bpCellCtx(cfg.DeepCtx, cfg.CtxPin)
	}
	maps.Copy(rec, res.Cell.Counts)
	if len(res.VoidStarts) > 0 {
		rec["void_starts"] = res.VoidStarts
	}
	if len(swapVoids) > 0 {
		rec["swap_voids"] = swapVoids
	}
	dp, _ := res.Cell.Counts["decode_path"].(string)
	unmatched = bpRecordQuant(rec, cfg, arm.Engine, model, dp, engines)
	ts := res.Cell.Rates
	switch {
	case res.Cell.Err != "":
		rec["error"] = res.Cell.Err
	case len(ts) == 0:
		rec["error"] = "no timings"
	default:
		med := bppMedian(ts)
		tok := pe.Tokens
		var reported []float64
		for _, p := range res.Cell.Counts["prompt_tokens_all"].([]any) {
			if n, ok := p.(int); ok && n > 0 {
				reported = append(reported, float64(n))
			}
		}
		if len(reported) > 0 {
			tok = int(math.Round(bppMedian(reported)))
		}
		lo, hi := bpMinMax(ts)
		allMS := make([]float64, len(ts))
		for i, t := range ts {
			allMS[i] = math.Round(t*1000*10) / 10
		}
		rec["ttft_ms_median"] = math.Round(med*1000*10) / 10
		rec["ttft_ms_all"] = allMS
		rec["prompt_tokens"] = tok
		rec["ttft_tok_s"] = math.Round(float64(tok)/med*10) / 10
		rec["spread_pct"] = math.Round(100*(hi-lo)/med*10) / 10
	}
	return rec, unmatched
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
	nFlag := fs.Int("n", 6, "timed requests per cell, each a distinct prompt")
	ngenFlag := fs.Int("ngen", 1, "token budget of each request, sent to every engine")
	backendFlag := fs.String("backend", "cuda", "cuda|cpu|metal")
	numGPUFlag := fs.Int("ollama-num-gpu", 99, "num_gpu sent to Ollama on a GPU cell (99 offloads every layer); 0 sends none and leaves the offload to Ollama")
	enginesFlag := fs.String("engines", "", "comma-separated engines in run order: goinfer, goinfer_exact, ollama, ollama_old, llamacpp, mlx (default: goinfer,ollama; on metal goinfer_exact,goinfer,ollama)")
	verifyNoCache := fs.Bool("verify-nocache", true, "run repeat-vs-fresh cache check")
	verifyNoCacheOnce := fs.Bool("verify-nocache-once", false, "run repeat-vs-fresh cache check only once per engine (on its first model and depth)")
	cacheBar := fs.Float64("cache-bar", 0.80, "repeat/fresh threshold")
	requireScaling := fs.Bool("require-scaling", true, "refuse if TTFT does not rise with depth")
	swapScopeFlag := fs.String("swap-scope", "", "swap void scope: system|process (default: BENCH_SWAP_SCOPE or system)")
	continueOnVoid := fs.Bool("continue-on-void", false, "record a cell VOID and continue remaining cells instead of stopping the sweep")
	flags := bpRegisterFlags(fs)
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		fmt.Fprintln(os.Stderr, "usage: repotool bench-peer-prefill [flags] <out.json> (flags go before the output path)")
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
	flags.apply(cfg)
	if *swapScopeFlag != "" {
		if *swapScopeFlag != "system" && *swapScopeFlag != "process" {
			fmt.Fprintf(os.Stderr, "-swap-scope: %q is not system|process\n", *swapScopeFlag)
			return 2
		}
		cfg.SwapScope = *swapScopeFlag
	}
	if *continueOnVoid {
		cfg.ContinueOnVoid = true
	}
	arms, err := bppPlanArms(*enginesFlag, *backendFlag)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 2
	}
	opts := bppOpts{
		Backend: *backendFlag, N: *nFlag, NGen: *ngenFlag, OllamaNumGPU: *numGPUFlag,
		VerifyNoCache: *verifyNoCache, VerifyNoCacheOnce: *verifyNoCacheOnce,
	}
	var depths []int
	for s := range strings.SplitSeq(*depthsFlag, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(s))
		if err != nil {
			fmt.Fprintf(os.Stderr, "-depths: %q is not a number\n", s)
			return 2
		}
		depths = append(depths, n)
	}
	var models []string
	for s := range strings.SplitSeq(*modelsFlag, ",") {
		models = append(models, strings.TrimSpace(s))
	}
	rc, err := bppRun(cfg, active, arms, opts, models, depths, outPath, *cacheBar, *requireScaling)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
	}
	return rc
}

// bppRun runs a first-token session: every model at every depth on every arm, each arm a freshly started server under
// the cell validity rule, and writes the result file after each arm. It refuses before the first cell when a model or a
// prompt is missing, when a checkpoint sits on an archive disk, when the arms' quant classes differ, or when an engine
// cannot be identified. The error is the refusal, or what stopped the session; the int is the exit code.
func bppRun(cfg *bpConfig, active *bpActiveProc, arms []bppArm, o bppOpts, models []string, depths []int, outPath string, cacheBar float64, requireScaling bool) (int, error) {
	engines := bppArmNames(arms)
	if slices.Contains(engines, "ollama_old") && cfg.OllamaOld == "" {
		return 1, errors.New("REFUSED: -engines names ollama_old, and no second Ollama binary is configured (-ollama-old-bin)")
	}
	if _, ok := cfg.Serve[o.Backend]; !ok {
		return 2, fmt.Errorf("-backend: %q is not cuda|cpu|metal|webgpu", o.Backend)
	}
	prompts, err := bpLoadPrompts(cfg.PromptsPath)
	if err != nil {
		return 1, fmt.Errorf("load prompts %s: %v", cfg.PromptsPath, err)
	}
	var plan []bpPlanItem
	for _, mk := range models {
		if _, ok := cfg.Models[mk]; !ok {
			return 2, fmt.Errorf("-models: unknown model %q", mk)
		}
		for _, d := range depths {
			plan = append(plan, bpPlanItem{Phase: "A", Model: mk, Depth: d})
		}
	}
	if err := bpMissingPrompts(plan, prompts, cfg.PromptsPath); err != nil {
		return 1, err
	}
	for _, mk := range models {
		why := bpQuantMismatch(mk, engines, "", cfg)
		if why != "" && !cfg.AllowUnmatched {
			return 1, fmt.Errorf("REFUSED: the arms do not share a quant class: %s. Match goinfer's quant to the peer's (BENCH_QUANT_OVERRIDE), or set BENCH_UNMATCHED=1 to run and mark every cell unmatched", why)
		}
		fmt.Fprintf(os.Stdout, "# quant %s: %s\n", mk, cmp.Or(why, "the arms share a quant class (or goinfer's is chosen at load: checked per cell)"))
	}
	hdr := bpProvenance(cfg, clFindRepoRoot())
	if err := bpRequireIdentity(cfg, hdr, engines, []string{o.Backend}); err != nil {
		return 1, err
	}
	if err := bpPreflight(cfg, bpSelectedBenchPaths(models, false, "", cfg.Models, cfg.GoinferMoePath), nil, nil, nil, nil, nil, os.Stdout); err != nil {
		return 1, err
	}
	hdr["mode"] = "first-token"
	hdr["backend"], hdr["engines"], hdr["n"], hdr["ngen"] = o.Backend, engines, o.N, o.NGen
	payload := map[string]any{"header": hdr}
	var results, cacheChk []map[string]any
	write := func() error {
		payload["cache_check"], payload["cells"] = cacheChk, results
		b, _ := json.MarshalIndent(payload, "", "  ")
		return os.WriteFile(outPath, append(b, '\n'), 0o644)
	}
	cacheChecked := map[string]bool{}
	for _, item := range plan {
		key := fmt.Sprintf("%s:%d", item.Model, item.Depth)
		pe := prompts[key]
		cell := map[string]any{"model": item.Model, "depth": item.Depth, "calibrated_tokens": pe.Tokens}
		results = append(results, cell)
		for _, arm := range arms {
			armOpts := o
			if o.VerifyNoCacheOnce && cacheChecked[arm.Engine] {
				armOpts.VerifyNoCache = false
			}
			t0 := time.Now()
			res, swapVoids, err := bpGuardedCell(cfg, item.Model, func() bpCellResult {
				return bppRunArm(cfg, active, arm, armOpts, item.Model, item.Depth, pe)
			})
			if err != nil {
				if cfg.ContinueOnVoid && strings.HasPrefix(err.Error(), "STOPPED:") {
					fmt.Fprintf(os.Stderr, "# continuing after voided prefill arm %s %s: %v\n", arm.Engine, key, err)
					cell[arm.Engine] = map[string]any{"error": err.Error(), "swap_voids": swapVoids}
					_ = write()
					continue
				}
				_ = write()
				return 1, err
			}
			if armOpts.VerifyNoCache {
				cacheChecked[arm.Engine] = true
			}
			rec, unmatched := bppArmRecord(cfg, arm, armOpts, engines, item.Model, pe, res, swapVoids, time.Since(t0))
			cell[arm.Engine] = rec
			if r, ok := rec["cache_repeat_over_new"]; ok {
				cacheChk = append(cacheChk, map[string]any{"model": item.Model, "depth": item.Depth, "engine": arm.Engine, "repeat_over_new": r})
				if f, ok := r.(float64); ok {
					note := "no caching detected on identical prompts"
					if f < cacheBar {
						note = "caches; fresh prompts miss it (healthy)"
					}
					fmt.Fprintf(os.Stdout, "  [cache-check] %-13s %s repeat/fresh=%.2f  %s\n", arm.Engine, key, f, note)
				}
			}
			line, _ := json.Marshal(map[string]any{"model": item.Model, "depth": item.Depth, "engine": arm.Engine,
				"ttft_ms_all": rec["ttft_ms_all"], "token_gate": rec["token_gate"], "error": rec["error"]})
			fmt.Fprintln(os.Stdout, string(line))
			if err := write(); err != nil {
				return 1, err
			}
			if unmatched != "" && !cfg.AllowUnmatched {
				return 1, fmt.Errorf("REFUSED after this arm: goinfer loaded a quant the peers do not share: %s. The arm is recorded with quant_matched false; match the quants, or set BENCH_UNMATCHED=1", unmatched)
			}
		}
	}

	scaling, marg, err := bppComputeScalingAndMarginal(engines, models, results, requireScaling)
	if err != nil {
		payload["refused"] = err.Error()
		_ = write()
		return 2, err
	}
	payload["scaling_check"], payload["marginal"] = scaling, marg
	if err := write(); err != nil {
		return 1, err
	}
	fmt.Fprintf(os.Stdout, "\nwrote %s\n", outPath)
	return 0, nil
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
