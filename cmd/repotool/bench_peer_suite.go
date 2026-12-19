package main

import (
	"cmp"
	"encoding/json"
	"flag"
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
)

// bpsOpts configures one unified peer-suite session. Every (model, engine[, block]) runs in a single server lifecycle in
// ascending context order: cold-start warmup, optional cache/multi-turn check, prefill TTFT depths, greedy decode depths,
// optional sampled decode, and optional concurrent batched throughput.
type bpsOpts struct {
	Backend           string
	Models            []string
	Engines           []string
	PrefillDepths     []int
	DecodeDepths      []int
	Ctx               int
	Runs              int
	NComp             int
	SampledNComp      int
	NGen              int
	PrefillN          int
	ABBA              int
	SampledConfig     string
	SampledModels     map[string]bool
	Concurrency       int
	ConcurrencyModels map[string]bool
	MultiTurn         bool
	VerifyNoCacheOnce bool
	CacheBar          float64
	RequireScaling    bool
	OllamaNumGPU      int
	PreflightOnly     bool
	DryRunPreflight   bool
}

type bpsPrefillArmOut struct {
	Depth int
	Rec   map[string]any
	Cache *float64
}

type bpsSessionOut struct {
	DecodeRecs   []map[string]any
	PrefillArms  []bpsPrefillArmOut
	ColdStartMS  *float64
	CacheSpeedup *float64
	MultiTurnRec map[string]any
	DecodePath   string
	Unmatched    string
	Err          string
	Phases       map[string]any
}

type bpsRunEntry struct {
	eng   string
	block *int
}

// bpsSession holds the live server state shared across phases of one unified (model, engine) lifecycle.
type bpsSession struct {
	cfg         *bpConfig
	prompts     map[string]bpPromptEntry
	opts        bpsOpts
	engine      string
	model       string
	block       *int
	srv         *bpCellServer
	mem         *bpMemWatch
	decodePath  string
	sysInfo     any
	parseStream func(string) *bpStreamEvent
	parseTTFT   func(string) bppChunk
}

func (s *bpsSession) sendTTFT(prompt string) (bppReply, error) {
	p := bpsBuildPayload(s.cfg, s.engine, s.model, s.opts.Backend, prompt, bpConfigs["greedy"], 1, s.opts.Ctx, s.opts.OllamaNumGPU)
	return bppTTFT(s.srv.url, p, s.parseTTFT)
}

func bpsParseIntList(raw string) ([]int, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" || strings.EqualFold(raw, "none") {
		return nil, nil
	}
	var out []int
	for s := range strings.SplitSeq(raw, ",") {
		t := strings.TrimSpace(s)
		if t == "" {
			continue
		}
		n, err := strconv.Atoi(t)
		if err != nil {
			return nil, fmt.Errorf("invalid integer %q", t)
		}
		out = append(out, n)
	}
	slices.Sort(out)
	return slices.Compact(out), nil
}

func bpsParseModelSubset(raw string, allModels []string) map[string]bool {
	out := map[string]bool{}
	raw = strings.TrimSpace(raw)
	if raw == "" {
		if len(allModels) > 0 {
			out[allModels[0]] = true
		}
		return out
	}
	if strings.EqualFold(raw, "none") {
		return out
	}
	if strings.EqualFold(raw, "all") {
		for _, m := range allModels {
			out[m] = true
		}
		return out
	}
	for s := range strings.SplitSeq(raw, ",") {
		if t := strings.TrimSpace(s); t != "" {
			out[t] = true
		}
	}
	return out
}

func bpsPercentile(xs []float64, p float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	cp := slices.Sorted(slices.Values(xs))
	if len(cp) == 1 {
		return cp[0]
	}
	idx := int(math.Ceil(p*float64(len(cp)))) - 1
	idx = max(0, min(len(cp)-1, idx))
	return cp[idx]
}

// bpsBuildPayload constructs one request payload for engine, applying OllamaNumGPU when set on GPU cells.
func bpsBuildPayload(cfg *bpConfig, engine, model, backend, prompt string, scfg bpSamplingCfg, ngen, ctx, ollamaNumGPU int) map[string]any {
	switch engine {
	case "ollama", "ollama_old":
		tag := cfg.Models[model][1]
		p := bpOllamaPayload(tag, prompt, scfg, backend, ngen, ctx)
		if ollamaNumGPU != 0 && backend != "cpu" {
			p["options"].(map[string]any)["num_gpu"] = ollamaNumGPU
		}
		return p
	case "llamacpp":
		return bpLlamacppPayload(prompt, scfg, ngen)
	case "mlx":
		return bpMlxPayload(cfg.MlxModels[model], prompt, scfg, ngen)
	default:
		return bpGoinferPayload(prompt, scfg, ngen)
	}
}

// bpsMultiTurnCheck measures prefix-cache reuse with a 2-turn prompt pair: a fresh cold prompt followed by the exact
// same prefix with a short user follow-up appended. Returns cold ms, warm ms, and speedup (cold / warm).
func bpsMultiTurnCheck(send func(prompt string) (bppReply, error), base string) map[string]any {
	prefix := "MultiTurnSession 0001. " + base
	rCold, err := send(prefix)
	if err != nil || !rCold.HasFirst || rCold.Secs <= 0 {
		return nil
	}
	rWarm, err := send(prefix + "\nNow summarize the main points in two sentences.")
	if err != nil || !rWarm.HasFirst || rWarm.Secs <= 0 {
		return nil
	}
	return map[string]any{
		"cold_ms": math.Round(rCold.Secs*1000*10) / 10,
		"warm_ms": math.Round(rWarm.Secs*1000*10) / 10,
		"speedup": math.Round((rCold.Secs/rWarm.Secs)*100) / 100,
	}
}

// bpsRunConcurrency runs runs rounds of conc parallel requests and returns aggregate decode throughput (tokens/s per
// round) and per-request end-to-end latency statistics.
func bpsRunConcurrency(
	url string,
	parse func(string) *bpStreamEvent,
	mkPayload func(reqIdx int) map[string]any,
	runs, conc, ngen int,
	mem *bpMemWatch,
) ([]float64, map[string]any, error) {
	var aggRates, e2eMS []float64
	var compTokens []*int
	tokTotal, chunkTotal := 0, 0
	for r := range runs {
		type reqRes struct {
			sr  bpStreamResult
			err error
		}
		results := make([]reqRes, conc)
		var wg sync.WaitGroup
		for i := range conc {
			idx := r*conc + i
			wg.Go(func() {
				sr, err := bpPostStream(url, mkPayload(idx), parse)
				results[i] = reqRes{sr: sr, err: err}
			})
		}
		wg.Wait()
		var firstT, lastT time.Time
		roundToks := 0
		for _, rr := range results {
			if rr.err != nil {
				return nil, nil, rr.err
			}
			sr := rr.sr
			if !sr.HasFirst || !sr.HasLast {
				continue
			}
			if firstT.IsZero() || sr.TFirst.Before(firstT) {
				firstT = sr.TFirst
			}
			if lastT.IsZero() || sr.TLast.After(lastT) {
				lastT = sr.TLast
			}
			n := sr.Intervals
			if sr.Reported != nil && *sr.Reported > 0 {
				n = *sr.Reported
				tokTotal += *sr.Reported
			}
			roundToks += n
			if !sr.TSend.IsZero() {
				e2eMS = append(e2eMS, math.Round(sr.TLast.Sub(sr.TSend).Seconds()*1000*10)/10)
			}
			compTokens = append(compTokens, sr.Reported)
			chunkTotal += sr.Chunks
		}
		if !firstT.IsZero() && lastT.After(firstT) && roundToks > 0 {
			aggRates = append(aggRates, float64(roundToks)/lastT.Sub(firstT).Seconds())
			if mem != nil {
				mem.Mark()
			}
		}
	}
	compTokOut := make([]any, len(compTokens))
	for i, p := range compTokens {
		if p != nil {
			compTokOut[i] = *p
		}
	}
	counts := map[string]any{
		"concurrency":       conc,
		"tokens":            tokTotal,
		"chunks":            chunkTotal,
		"ngen":              ngen,
		"completion_tokens": compTokOut,
		"token_gate":        bpTokenGate(compTokens, ngen),
		"e2e_ms_all":        e2eMS,
	}
	if len(e2eMS) > 0 {
		counts["e2e_ms_median"] = math.Round(bppMedian(e2eMS)*10) / 10
		counts["p50_ms"] = math.Round(bpsPercentile(e2eMS, 0.50)*10) / 10
		counts["p95_ms"] = math.Round(bpsPercentile(e2eMS, 0.95)*10) / 10
		counts["max_ms"] = math.Round(slices.Max(e2eMS)*10) / 10
	}
	return aggRates, counts, nil
}

func (s *bpsSession) runPrefill(doCacheCheck bool, coldStartMS, cacheSpeedup *float64, multiTurn map[string]any) ([]bpsPrefillArmOut, float64) {
	t0 := time.Now()
	greedyCfg := bpConfigs["greedy"]
	var out []bpsPrefillArmOut
	var firstCacheRatio *float64
	for di, d := range s.opts.PrefillDepths {
		pe := s.prompts[fmt.Sprintf("%s:%d", s.model, d)]
		base := bpPromptTexts(pe)[0]
		var cacheRatio *float64
		if di == 0 && doCacheCheck {
			cacheRatio = bppCacheCheck(func(i int) (bppReply, error) { return s.sendTTFT(bppUniq(i) + base) })
			firstCacheRatio = cacheRatio
		}
		var ttfts []float64
		var ptoks []*int
		var lastErr error
		byCount := 0
		for i := range s.opts.PrefillN {
			r, err := s.sendTTFT(bppUniq(100*di+i) + base)
			if err != nil {
				lastErr = err
				continue
			}
			ptoks = append(ptoks, r.PromptTok)
			if r.HasFirst && r.Secs > 0 {
				ttfts = append(ttfts, r.Secs)
				s.mem.Mark()
				if r.ByCount {
					byCount++
				}
			}
		}
		ptokOut := make([]any, len(ptoks))
		for i, p := range ptoks {
			if p != nil {
				ptokOut[i] = *p
			}
		}
		sent := maps.Clone(bpSentFields(greedyCfg, s.engine))
		if (s.engine == "ollama" || s.engine == "ollama_old") && s.opts.OllamaNumGPU != 0 && s.opts.Backend != "cpu" {
			sent["num_gpu"] = s.opts.OllamaNumGPU
		}
		rec := map[string]any{
			"sent": sent, "ngen": 1, "ctx": s.opts.Ctx,
			"prompt_tokens_all": ptokOut, "first_token_by_count": byCount,
			"token_gate":  bppTokenGate(ptoks, len(ttfts), s.opts.PrefillN, pe.Tokens),
			"system_info": s.sysInfo,
		}
		if s.engine == "mlx" {
			rec["ctx"] = nil
		}
		if s.decodePath != "" {
			rec["decode_path"] = s.decodePath
		}
		if cacheRatio != nil {
			rec["cache_repeat_over_new"] = *cacheRatio
		}
		if coldStartMS != nil {
			rec["cold_start_ms"] = *coldStartMS
		}
		if cacheSpeedup != nil {
			rec["cache_speedup"] = *cacheSpeedup
		}
		if multiTurn != nil {
			rec["multi_turn"] = multiTurn
		}
		if lastErr != nil {
			rec["request_error"] = lastErr.Error()
		}
		if len(ttfts) == 0 {
			rec["error"] = cmp.Or(fmt.Sprint(lastErr), "no timings")
		} else {
			med := bppMedian(ttfts)
			tok := pe.Tokens
			var reported []float64
			for _, p := range ptoks {
				if p != nil && *p > 0 {
					reported = append(reported, float64(*p))
				}
			}
			if len(reported) > 0 {
				tok = int(math.Round(bppMedian(reported)))
			}
			lo, hi := bpMinMax(ttfts)
			allMS := make([]float64, len(ttfts))
			for i, t := range ttfts {
				allMS[i] = math.Round(t*1000*10) / 10
			}
			rec["ttft_ms_median"] = math.Round(med*1000*10) / 10
			rec["ttft_ms_all"] = allMS
			rec["prompt_tokens"] = tok
			rec["ttft_tok_s"] = math.Round(float64(tok)/med*10) / 10
			rec["spread_pct"] = math.Round(100*(hi-lo)/med*10) / 10
		}
		out = append(out, bpsPrefillArmOut{Depth: d, Rec: rec, Cache: firstCacheRatio})
	}
	return out, math.Round(time.Since(t0).Seconds()*100) / 100
}

func (s *bpsSession) runDecodePhase(phase string, depth int, cfgName string, ncomp int, coldStartMS *float64) (map[string]any, error) {
	pe := s.prompts[fmt.Sprintf("%s:%d", s.model, depth)]
	texts := bpPromptTexts(pe)
	scfg := bpConfigs[cfgName]
	var runRates, compRates, e2eMS []float64
	var compTokens []*int
	tokTotal, chunkTotal, pi := 0, 0, 0
	tPhase := time.Now()
	for range s.opts.Runs {
		var rates []float64
		for range ncomp {
			prompt := texts[pi%len(texts)]
			pi++
			p := bpsBuildPayload(s.cfg, s.engine, s.model, s.opts.Backend, prompt, scfg, s.opts.NGen, s.opts.Ctx, s.opts.OllamaNumGPU)
			sr, err := bpPostStream(s.srv.url, p, s.parseStream)
			if err != nil {
				return nil, err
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
			if !sr.TSend.IsZero() {
				e2eMS = append(e2eMS, math.Round(sr.TLast.Sub(sr.TSend).Seconds()*1000*10)/10)
			}
			compTokens = append(compTokens, sr.Reported)
			chunkTotal += sr.Chunks
		}
		if len(rates) > 0 {
			runRates = append(runRates, bpMean(rates))
			compRates = append(compRates, rates...)
			s.mem.Mark()
		}
	}
	var ratio, e2eMed, dpAny any
	if chunkTotal > 0 {
		ratio = float64(tokTotal) / float64(chunkTotal)
	}
	if len(e2eMS) > 0 {
		e2eMed = math.Round(bppMedian(e2eMS)*10) / 10
	}
	if s.decodePath != "" {
		dpAny = s.decodePath
	}
	compTokOut := make([]any, len(compTokens))
	for i, p := range compTokens {
		if p != nil {
			compTokOut[i] = *p
		}
	}
	counts := map[string]any{
		"tokens": tokTotal, "chunks": chunkTotal, "tokens_per_chunk": ratio,
		"completion_rates": compRates, "ngen": s.opts.NGen, "completion_tokens": compTokOut,
		"token_gate": bpTokenGate(compTokens, s.opts.NGen), "decode_path": dpAny,
		"system_info": s.sysInfo, "e2e_ms_all": e2eMS, "e2e_ms_median": e2eMed,
	}
	if coldStartMS != nil {
		counts["cold_start_ms"] = *coldStartMS
	}
	rec := map[string]any{
		"phase": phase, "engine": s.engine, "backend": s.opts.Backend, "model": s.model,
		"depth": depth, "prompt_tokens": pe.Tokens, "prompt_format": bpPromptFormat(pe),
		"config": cfgName, "sent": bpSentFields(scfg, s.engine), "ctx": s.opts.Ctx,
		"note": scfg.Note, "runs": runRates, "error": nil,
		"secs": math.Round(time.Since(tPhase).Seconds()*10) / 10, "counts": counts,
	}
	if s.engine == "mlx" {
		rec["ctx"] = nil
		rec["mlx_path"] = bpMlxServerPath(bpMlxPayload("", "", scfg, s.opts.NGen))
	}
	if s.block != nil {
		rec["block"] = *s.block
	}
	if len(runRates) > 0 {
		lo, hi := bpMinMax(runRates)
		rec["mean"] = math.Round(bpMean(runRates)*10) / 10
		rec["spread"] = math.Round((hi-lo)*10) / 10
	}
	return rec, nil
}

func (s *bpsSession) runConcurrencyPhase() (map[string]any, error) {
	cDepth := 128
	if len(s.opts.DecodeDepths) > 0 {
		cDepth = s.opts.DecodeDepths[0]
	}
	pe := s.prompts[fmt.Sprintf("%s:%d", s.model, cDepth)]
	texts := bpPromptTexts(pe)
	greedyCfg := bpConfigs["greedy"]
	t0 := time.Now()
	aggRates, cCounts, err := bpsRunConcurrency(s.srv.url, s.parseStream, func(idx int) map[string]any {
		prompt := fmt.Sprintf("Conc %04d. %s", idx, texts[idx%len(texts)])
		return bpsBuildPayload(s.cfg, s.engine, s.model, s.opts.Backend, prompt, greedyCfg, s.opts.NGen, s.opts.Ctx, s.opts.OllamaNumGPU)
	}, s.opts.Runs, s.opts.Concurrency, s.opts.NGen, s.mem)
	if err != nil {
		return nil, err
	}
	if s.decodePath != "" {
		cCounts["decode_path"] = s.decodePath
	}
	cCounts["system_info"] = s.sysInfo
	rec := map[string]any{
		"phase": "F", "engine": s.engine, "backend": s.opts.Backend, "model": s.model,
		"depth": cDepth, "prompt_tokens": pe.Tokens, "prompt_format": bpPromptFormat(pe),
		"config": fmt.Sprintf("greedy_c%d", s.opts.Concurrency), "sent": bpSentFields(greedyCfg, s.engine),
		"ctx": s.opts.Ctx, "concurrency": s.opts.Concurrency,
		"note": fmt.Sprintf("concurrent batched throughput (%d parallel requests)", s.opts.Concurrency),
		"runs": aggRates, "error": nil,
		"secs": math.Round(time.Since(t0).Seconds()*10) / 10, "counts": cCounts,
	}
	if s.block != nil {
		rec["block"] = *s.block
	}
	if len(aggRates) > 0 {
		lo, hi := bpMinMax(aggRates)
		rec["mean"] = math.Round(bpMean(aggRates)*10) / 10
		rec["spread"] = math.Round((hi-lo)*10) / 10
	}
	return rec, nil
}

// bpsRunSession executes every requested benchmark phase for one (model, engine[, block]) inside a single server
// lifecycle. It returns a bpCellResult whose Counts carry the full per-phase payload for bpGuardedCell compatibility.
func bpsRunSession(
	cfg *bpConfig,
	prompts map[string]bpPromptEntry,
	active *bpActiveProc,
	opts bpsOpts,
	engine, model string,
	block *int,
	doCacheCheck bool,
) (bpCellResult, bpsSessionOut) {
	var sout bpsSessionOut
	phases := map[string]any{}
	sout.Phases = phases
	tCell := time.Now()
	swap := cfg.swapWatch()
	var cmd *exec.Cmd
	var mem *bpMemWatch
	defer func() {
		swap.Stop()
		if mem != nil {
			mem.Stop()
		}
		if cmd != nil {
			tDown := time.Now()
			bpStopProc(cmd, 30*time.Second, cfg.StopSettle)
			active.Set(nil)
			phases["teardown_s"] = math.Round(time.Since(tDown).Seconds()*100) / 100
		}
	}()

	fail := func(msg string) (bpCellResult, bpsSessionOut) {
		st := swap.Stop()
		why := cmp.Or(swap.VoidReason(), msg)
		sout.Err = why
		return bpCellResult{Err: why, Counts: map[string]any{"swap": st, "phases": phases}}, sout
	}

	firstDepth := 128
	if len(opts.DecodeDepths) > 0 {
		firstDepth = opts.DecodeDepths[0]
	} else if len(opts.PrefillDepths) > 0 {
		firstDepth = opts.PrefillDepths[0]
	}
	spec := bpCellSpec{
		Engine: engine, Model: model, Backend: opts.Backend, Config: "greedy",
		Depth: firstDepth, NGen: opts.NGen, Ctx: opts.Ctx,
		LogPrefix: "suite-", RequireBackend: engine != "goinfer_exact", OllamaNumGPU: opts.OllamaNumGPU,
	}
	if engine == "goinfer_exact" {
		spec.GoinferArgs = []string{"--exact-prefill"}
	}
	srv, startErr := bpStartCellServer(cfg, spec, func() string { return "" })
	if startErr != "" {
		return fail(startErr)
	}
	cmd = srv.cmd
	active.Set(cmd)
	swap.Start(cmd.Process.Pid)
	mem = newBPMemWatch(cfg.memSource(opts.Backend), cmd.Process.Pid).Start()

	loadTimeout := time.Duration(cfg.LoadTimeoutS) * time.Second
	if bpMoeModels[model] {
		loadTimeout = 900 * time.Second
	}
	if !bpWaitCellServer(srv, engine, loadTimeout) {
		msg := "server did not come up"
		if tail := bpLogTail(srv.logPath, srv.logOffset); tail != "" && !bpIsGoinfer(engine) {
			msg += ": " + tail
		}
		return fail(msg)
	}
	phases["start_to_listening_s"] = math.Round(time.Since(tCell).Seconds()*100) / 100

	decodePath := ""
	if bpIsGoinfer(engine) {
		var refusal string
		if decodePath, refusal = bpCellDecodePath(cfg, srv, spec); refusal != "" && engine != "goinfer_exact" {
			return fail(refusal)
		}
		sout.DecodePath = decodePath
	}

	sess := &bpsSession{
		cfg: cfg, prompts: prompts, opts: opts, engine: engine, model: model, block: block,
		srv: srv, mem: mem, decodePath: decodePath, sysInfo: bpSystemInfoOrNil(engine, srv),
		parseStream: bpParseOpenAI, parseTTFT: bppParseOpenAI,
	}
	if engine == "ollama" || engine == "ollama_old" {
		sess.parseStream, sess.parseTTFT = bpParseOllama, bppParseOllama
	}

	tWarm := time.Now()
	warmPrompt := "Hello"
	if pe, ok := prompts[fmt.Sprintf("%s:%d", model, firstDepth)]; ok && firstDepth <= 512 {
		warmPrompt = bpPromptTexts(pe)[0]
	}
	warmRep, err := sess.sendTTFT("Warmup 0000. " + warmPrompt)
	if err != nil {
		return fail(fmt.Sprintf("warmup failed: %v", err))
	}
	phases["warmup_s"] = math.Round(time.Since(tWarm).Seconds()*100) / 100
	if warmRep.HasFirst {
		cs := math.Round(time.Since(tCell).Seconds()*1000*10) / 10
		sout.ColdStartMS = &cs
	}
	mem.Measure()

	if opts.MultiTurn && len(opts.PrefillDepths) > 0 {
		if pe, ok := prompts[fmt.Sprintf("%s:%d", model, opts.PrefillDepths[0])]; ok {
			tMT := time.Now()
			if mt := bpsMultiTurnCheck(sess.sendTTFT, bpPromptTexts(pe)[0]); mt != nil {
				sout.MultiTurnRec = mt
				if sp, ok := mt["speedup"].(float64); ok {
					sout.CacheSpeedup = &sp
				}
			}
			phases["multi_turn_s"] = math.Round(time.Since(tMT).Seconds()*100) / 100
		}
	}
	if len(opts.PrefillDepths) > 0 {
		sout.PrefillArms, phases["prefill_s"] = sess.runPrefill(doCacheCheck, sout.ColdStartMS, sout.CacheSpeedup, sout.MultiTurnRec)
	}

	tDecode := time.Now()
	for i, d := range opts.DecodeDepths {
		phase := "B"
		if i == 0 && d <= 512 {
			phase = "A"
		}
		rec, err := sess.runDecodePhase(phase, d, "greedy", opts.NComp, sout.ColdStartMS)
		if err != nil {
			return fail(err.Error())
		}
		sout.DecodeRecs = append(sout.DecodeRecs, rec)
	}
	phases["decode_s"] = math.Round(time.Since(tDecode).Seconds()*100) / 100

	if opts.SampledConfig != "" && opts.SampledModels[model] {
		sDepth := 128
		if len(opts.DecodeDepths) > 0 {
			sDepth = opts.DecodeDepths[0]
		}
		tSamp := time.Now()
		rec, err := sess.runDecodePhase("C", sDepth, opts.SampledConfig, opts.SampledNComp, sout.ColdStartMS)
		if err != nil {
			return fail(err.Error())
		}
		sout.DecodeRecs = append(sout.DecodeRecs, rec)
		phases["sampled_s"] = math.Round(time.Since(tSamp).Seconds()*100) / 100
	}
	if opts.Concurrency > 1 && opts.ConcurrencyModels[model] {
		tConc := time.Now()
		rec, err := sess.runConcurrencyPhase()
		if err != nil {
			return fail(err.Error())
		}
		sout.DecodeRecs = append(sout.DecodeRecs, rec)
		phases["concurrency_s"] = math.Round(time.Since(tConc).Seconds()*100) / 100
	}

	memRec := mem.Finish()
	swapStats := swap.Stop()
	for _, r := range sout.DecodeRecs {
		c := r["counts"].(map[string]any)
		c["mem"], c["swap"], c["phases"] = memRec, swapStats, phases
		if u := bpRecordQuant(r, cfg, engine, model, decodePath, opts.Engines); u != "" {
			sout.Unmatched = cmp.Or(sout.Unmatched, u)
		}
	}
	for i := range sout.PrefillArms {
		r := sout.PrefillArms[i].Rec
		r["mem"], r["swap"] = memRec, swapStats
		if u := bpRecordQuant(r, cfg, engine, model, decodePath, opts.Engines); u != "" {
			sout.Unmatched = cmp.Or(sout.Unmatched, u)
		}
	}
	counts := map[string]any{"swap": swapStats, "mem": memRec, "phases": phases}
	if why := swap.VoidReason(); why != "" {
		sout.Err = why
		return bpCellResult{Err: why, Counts: counts}, sout
	}
	return bpCellResult{Counts: counts}, sout
}

// bpsStampSwap writes a session's final swap reading into every record it produced. Call it after bpGuardedCell: the
// end-of-cell check replaces Counts["swap"] with a copy carrying its void, and bench-peer-grade reads a void only from
// a decode record's counts.swap.swap_void and a first-token arm's swap.swap_void.
func bpsStampSwap(res bpCellResult, sout bpsSessionOut) {
	sw, ok := res.Counts["swap"].(map[string]any)
	if !ok {
		return
	}
	for _, r := range sout.DecodeRecs {
		if c, ok := r["counts"].(map[string]any); ok {
			c["swap"] = sw
		}
	}
	for _, pa := range sout.PrefillArms {
		pa.Rec["swap"] = sw
	}
}

// bpsRunDryPreflight starts each (model, engine) once and sends a single 1-token request to verify loading, prompt
// calibration, and first-token reporting before committing to a timed run.
func bpsRunDryPreflight(cfg *bpConfig, prompts map[string]bpPromptEntry, active *bpActiveProc, opts bpsOpts) error {
	fmt.Fprintln(os.Stdout, "# dry-run preflight: verifying 1-token response for every (model, engine)")
	smokeOpts := opts
	smokeOpts.PrefillDepths, smokeOpts.DecodeDepths = nil, nil
	smokeOpts.SampledConfig, smokeOpts.Concurrency, smokeOpts.MultiTurn = "", 0, false
	for _, mk := range opts.Models {
		for _, eng := range opts.Engines {
			cell, sout := bpsRunSession(cfg, prompts, active, smokeOpts, eng, mk, nil, false)
			if cell.Err != "" || sout.Err != "" {
				return fmt.Errorf("preflight failed for %s/%s: %s", mk, eng, cmp.Or(cell.Err, sout.Err))
			}
			if sout.Unmatched != "" && !cfg.AllowUnmatched {
				return fmt.Errorf("preflight quant mismatch for %s/%s: %s", mk, eng, sout.Unmatched)
			}
			cs := 0.0
			if sout.ColdStartMS != nil {
				cs = *sout.ColdStartMS
			}
			fmt.Fprintf(os.Stdout, "#   preflight OK: %-10s %-10s cold_start=%.0f ms decode_path=%s\n", mk, eng, cs, cmp.Or(sout.DecodePath, "-"))
		}
	}
	return nil
}

func bpsValidatePlan(cfg *bpConfig, prompts map[string]bpPromptEntry, opts bpsOpts) (int, error) {
	var needPrompts []bpPlanItem
	for _, mk := range opts.Models {
		if _, ok := cfg.Models[mk]; !ok {
			return 2, fmt.Errorf("-models: unknown model %q", mk)
		}
		for _, d := range opts.PrefillDepths {
			needPrompts = append(needPrompts, bpPlanItem{Phase: "A", Model: mk, Depth: d})
		}
		for _, d := range opts.DecodeDepths {
			needPrompts = append(needPrompts, bpPlanItem{Phase: "A", Model: mk, Depth: d})
		}
		if (opts.SampledConfig != "" && opts.SampledModels[mk]) || (opts.Concurrency > 1 && opts.ConcurrencyModels[mk]) {
			d := 128
			if len(opts.DecodeDepths) > 0 {
				d = opts.DecodeDepths[0]
			}
			needPrompts = append(needPrompts, bpPlanItem{Phase: "A", Model: mk, Depth: d})
		}
	}
	if err := bpMissingPrompts(needPrompts, prompts, cfg.PromptsPath); err != nil {
		return 1, err
	}
	if opts.SampledConfig != "" {
		if _, ok := bpConfigs[opts.SampledConfig]; !ok {
			return 2, fmt.Errorf("-sampled-config: unknown config %q", opts.SampledConfig)
		}
	}
	for _, mk := range opts.Models {
		if why := bpQuantMismatch(mk, opts.Engines, "", cfg); why != "" && !cfg.AllowUnmatched {
			return 1, fmt.Errorf("REFUSED: the arms do not share a quant class: %s", why)
		}
	}
	return 0, nil
}

func bpsModelSequence(engines []string, abba int) []bpsRunEntry {
	var seq []bpsRunEntry
	if abba <= 0 {
		for _, eng := range engines {
			seq = append(seq, bpsRunEntry{eng: eng})
		}
		return seq
	}
	rev := slices.Clone(engines)
	slices.Reverse(rev)
	for q := range abba {
		b0, b1 := 2*q, 2*q+1
		for _, eng := range engines {
			b := b0
			seq = append(seq, bpsRunEntry{eng: eng, block: &b})
		}
		for _, eng := range rev {
			b := b1
			seq = append(seq, bpsRunEntry{eng: eng, block: &b})
		}
	}
	return seq
}

func bpsWriteSummary(outDir, decodePath, prefillPath string, cfg *bpConfig, opts bpsOpts, serverStarts int, elapsed time.Duration) (int, error) {
	phasesPerModel := len(opts.PrefillDepths) + len(opts.DecodeDepths)
	if opts.SampledConfig != "" {
		phasesPerModel++
	}
	legacyStarts := serverStarts * max(1, phasesPerModel)
	summary := map[string]any{
		"wall_s": math.Round(elapsed.Seconds()*10) / 10, "server_starts": serverStarts,
		"legacy_starts_est": legacyStarts, "models": opts.Models, "engines": opts.Engines,
		"backend": opts.Backend, "decode_file": decodePath, "prefill_file": prefillPath,
		"prefill_depths": opts.PrefillDepths, "decode_depths": opts.DecodeDepths,
		"ncomp": opts.NComp, "runs": opts.Runs, "concurrency": opts.Concurrency,
		"sampled_config": opts.SampledConfig, "idle_gate": cfg.IdleGate, "load_cap": cfg.LoadCap,
		"swap_scope": cfg.SwapScope, "verify_nocache_once": opts.VerifyNoCacheOnce,
	}
	sb, _ := json.MarshalIndent(summary, "", "  ")
	summaryPath := filepath.Join(outDir, "suite-summary.json")
	if err := os.WriteFile(summaryPath, append(sb, '\n'), 0o644); err != nil {
		return legacyStarts, err
	}
	fmt.Fprintf(os.Stdout, "\nwrote %s, %s, %s (%.1fs, %d server starts vs ~%d legacy)\n",
		decodePath, prefillPath, summaryPath, elapsed.Seconds(), serverStarts, legacyStarts)
	return legacyStarts, nil
}

func bpsRun(cfg *bpConfig, active *bpActiveProc, opts bpsOpts, outDir string) (int, error) {
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return 1, err
	}
	prompts, err := bpLoadPrompts(cfg.PromptsPath)
	if err != nil {
		return 1, fmt.Errorf("load prompts %s: %v", cfg.PromptsPath, err)
	}
	if rc, err := bpsValidatePlan(cfg, prompts, opts); err != nil {
		return rc, err
	}
	hdr := bpProvenance(cfg, clFindRepoRoot())
	if err := bpRequireIdentity(cfg, hdr, opts.Engines, []string{opts.Backend}); err != nil {
		return 1, err
	}
	if err := bpPreflight(cfg, bpSelectedBenchPaths(opts.Models, false, "", cfg.Models, cfg.GoinferMoePath), nil, nil, nil, nil, nil, os.Stdout); err != nil {
		return 1, err
	}
	if opts.PreflightOnly || opts.DryRunPreflight {
		if err := bpsRunDryPreflight(cfg, prompts, active, opts); err != nil {
			return 1, err
		}
		if opts.PreflightOnly {
			fmt.Fprintln(os.Stdout, "# preflight-only complete: all checks passed")
			return 0, nil
		}
	}

	decodePath, prefillPath := filepath.Join(outDir, "decode.json"), filepath.Join(outDir, "prefill.json")
	decodeOut := []map[string]any{hdr}
	prefillHdr := maps.Clone(hdr)
	prefillHdr["mode"], prefillHdr["backend"], prefillHdr["engines"], prefillHdr["n"], prefillHdr["ngen"] = "first-token", opts.Backend, opts.Engines, opts.PrefillN, 1
	prefillCells := map[string]map[string]any{}
	var prefillOrder []string
	for _, mk := range opts.Models {
		for _, d := range opts.PrefillDepths {
			key := fmt.Sprintf("%s:%d", mk, d)
			prefillOrder = append(prefillOrder, key)
			prefillCells[key] = map[string]any{"model": mk, "depth": d, "calibrated_tokens": prompts[key].Tokens}
		}
	}
	var cacheChk []map[string]any
	writeAll := func(scaling, marg map[string]any) error {
		if err := bpWriteResults(decodePath, decodeOut); err != nil {
			return err
		}
		cellsList := make([]map[string]any, 0, len(prefillOrder))
		for _, k := range prefillOrder {
			cellsList = append(cellsList, prefillCells[k])
		}
		pDoc := map[string]any{"header": prefillHdr, "cache_check": cacheChk, "cells": cellsList}
		if scaling != nil {
			pDoc["scaling_check"] = scaling
		}
		if marg != nil {
			pDoc["marginal"] = marg
		}
		b, _ := json.MarshalIndent(pDoc, "", "  ")
		return os.WriteFile(prefillPath, append(b, '\n'), 0o644)
	}

	tSuite := time.Now()
	cacheChecked := map[string]bool{}
	serverStarts := 0
	for _, mk := range opts.Models {
		for _, entry := range bpsModelSequence(opts.Engines, opts.ABBA) {
			doCache := !opts.VerifyNoCacheOnce || !cacheChecked[entry.eng]
			var sout bpsSessionOut
			t0 := time.Now()
			serverStarts++
			res, swapVoids, err := bpGuardedCell(cfg, mk, func() bpCellResult {
				var cell bpCellResult
				cell, sout = bpsRunSession(cfg, prompts, active, opts, entry.eng, mk, entry.block, doCache)
				return cell
			})
			elapsed := math.Round(time.Since(t0).Seconds()*10) / 10
			// recordFailed writes a session that produced no records of its own as an error record and an error arm at
			// each prefill depth, so the grade shows it as MISSING and VOID instead of leaving the cell out.
			recordFailed := func(msg string, prefillArms bool) {
				errRec := map[string]any{
					"phase": "A", "engine": entry.eng, "backend": opts.Backend, "model": mk,
					"depth": 128, "config": "greedy", "error": msg, "swap_voids": swapVoids, "secs": elapsed,
				}
				if entry.block != nil {
					errRec["block"] = *entry.block
				}
				decodeOut = append(decodeOut, errRec)
				if prefillArms {
					for _, d := range opts.PrefillDepths {
						prefillCells[fmt.Sprintf("%s:%d", mk, d)][entry.eng] = map[string]any{"error": msg, "swap_voids": swapVoids}
					}
				}
			}
			if err != nil {
				if cfg.ContinueOnVoid && strings.HasPrefix(err.Error(), "STOPPED:") {
					fmt.Fprintf(os.Stderr, "# continuing after voided session %s/%s: %v\n", mk, entry.eng, err)
					recordFailed(err.Error(), true)
					_ = writeAll(nil, nil)
					continue
				}
				_ = writeAll(nil, nil)
				return 1, err
			}
			if doCache {
				cacheChecked[entry.eng] = true
			}
			bpsStampSwap(res.Cell, sout)
			if res.Cell.Err != "" {
				fmt.Fprintf(os.Stderr, "# session %s/%s void or failed: %s\n", mk, entry.eng, res.Cell.Err)
				if len(sout.DecodeRecs) == 0 {
					recordFailed(res.Cell.Err, len(sout.PrefillArms) == 0)
				}
			}
			for _, r := range sout.DecodeRecs {
				r["machine"] = res.Machine
				if len(res.VoidStarts) > 0 {
					r["void_starts"] = res.VoidStarts
				}
				if len(swapVoids) > 0 {
					r["swap_voids"] = swapVoids
				}
				decodeOut = append(decodeOut, r)
			}
			for _, pa := range sout.PrefillArms {
				pa.Rec["machine"], pa.Rec["secs"] = res.Machine, elapsed
				if len(res.VoidStarts) > 0 {
					pa.Rec["void_starts"] = res.VoidStarts
				}
				if len(swapVoids) > 0 {
					pa.Rec["swap_voids"] = swapVoids
				}
				prefillCells[fmt.Sprintf("%s:%d", mk, pa.Depth)][entry.eng] = pa.Rec
				if pa.Cache != nil {
					cacheChk = append(cacheChk, map[string]any{"model": mk, "depth": pa.Depth, "engine": entry.eng, "repeat_over_new": *pa.Cache})
				}
			}
			fmt.Fprintf(os.Stdout, "# suite session %s/%s done in %.1fs (phases=%v)\n", mk, entry.eng, elapsed, sout.Phases)
			if err := writeAll(nil, nil); err != nil {
				return 1, err
			}
			if sout.Unmatched != "" && !cfg.AllowUnmatched {
				return 1, fmt.Errorf("REFUSED after session %s/%s: %s", mk, entry.eng, sout.Unmatched)
			}
		}
	}

	cellsList := make([]map[string]any, 0, len(prefillOrder))
	for _, k := range prefillOrder {
		cellsList = append(cellsList, prefillCells[k])
	}
	scaling, marg, err := bppComputeScalingAndMarginal(opts.Engines, opts.Models, cellsList, opts.RequireScaling)
	if err != nil {
		_ = writeAll(nil, nil)
		return 2, err
	}
	if err := writeAll(scaling, marg); err != nil {
		return 1, err
	}
	if _, err := bpsWriteSummary(outDir, decodePath, prefillPath, cfg, opts, serverStarts, time.Since(tSuite)); err != nil {
		return 1, err
	}
	return 0, nil
}

func runBenchPeerSuite(args []string) int {
	fs := flag.NewFlagSet("bench-peer-suite", flag.ContinueOnError)
	defaultBackend := "cuda"
	if isDarwin() {
		defaultBackend = "metal"
	}
	defaultSwapScope := "system"
	if runtime.GOOS == "linux" {
		defaultSwapScope = "process"
	}
	modelsFlag := fs.String("models", "0.5B,1.5B", "comma-separated model keys")
	enginesFlag := fs.String("engines", "goinfer,ollama,llamacpp", "comma-separated engines in run order")
	backendFlag := fs.String("backend", defaultBackend, "cuda|cpu|metal|webgpu")
	prefillDepthsFlag := fs.String("prefill-depths", "512,3900", "comma-separated TTFT prompt depths (or none)")
	decodeDepthsFlag := fs.String("decode-depths", "128,3900", "comma-separated decode prompt depths (or none)")
	ctxFlag := fs.Int("ctx", 4096, "context size sent to servers")
	runsFlag := fs.Int("runs", 3, "timed runs per decode phase")
	ncompFlag := fs.Int("ncomp", 4, "completions per greedy decode run")
	sampledNCompFlag := fs.Int("sampled-ncomp", 8, "completions per sampled decode run")
	ngenFlag := fs.Int("ngen", 64, "token budget per decode completion")
	prefillNFlag := fs.Int("prefill-n", 6, "timed TTFT requests per prefill depth")
	abbaFlag := fs.Int("abba", 0, "number of mirrored ABBA quads per model (0 = single pass)")
	sampledCfgFlag := fs.String("sampled-config", "temp0.8_topk40_topp0.9", "sampled preset for Phase C (empty to skip)")
	sampledModelsFlag := fs.String("sampled-models", "", "models for Phase C: empty=first model, all, none, or comma list")
	concFlag := fs.Int("concurrency", 0, "parallel requests for Phase F batched throughput (0 to skip)")
	concModelsFlag := fs.String("concurrency-models", "", "models for Phase F: empty=first model, all, none, or comma list")
	multiTurnFlag := fs.Bool("multi-turn", true, "measure 2-turn prefix-cache reuse speedup")
	verifyNoCacheOnceFlag := fs.Bool("verify-nocache-once", true, "run repeat-vs-fresh cache check once per engine")
	cacheBarFlag := fs.Float64("cache-bar", 0.80, "repeat/fresh threshold")
	requireScalingFlag := fs.Bool("require-scaling", true, "refuse if TTFT does not rise with depth")
	idleGateFlag := fs.String("idle-gate", "instant", "idle gate: instant|load")
	loadCapFlag := fs.Float64("load-cap", 0, "a session starts only at or under this 1-minute load average (0 = half the logical CPUs; set half the physical cores on a machine with SMT)")
	swapScopeFlag := fs.String("swap-scope", defaultSwapScope, "swap void scope: process|system")
	continueOnVoidFlag := fs.Bool("continue-on-void", true, "record a voided cell and continue remaining cells")
	ollamaNumGPUFlag := fs.Int("ollama-num-gpu", 0, "num_gpu sent to Ollama on GPU cells (0 leaves placement to Ollama)")
	preflightOnlyFlag := fs.Bool("preflight-only", false, "validate config and run 1-token smoke check per (model, engine), then exit")
	dryRunPreflightFlag := fs.Bool("dry-run-preflight", false, "run 1-token smoke check per (model, engine) before timed sessions")
	flags := bpRegisterFlags(fs)
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		fmt.Fprintln(os.Stderr, "usage: repotool bench-peer-suite [flags] <out-dir> (flags go before the output directory)")
		return 2
	}
	outDir := fs.Arg(0)

	label := "bench-peer-suite " + strings.Join(args, " ")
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

	cfg, err := bpLoadConfig(filepath.Join(outDir, "decode.json"))
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	flags.apply(cfg)
	if *idleGateFlag != "instant" && *idleGateFlag != "load" {
		fmt.Fprintf(os.Stderr, "-idle-gate: %q is not instant|load\n", *idleGateFlag)
		return 2
	}
	if *swapScopeFlag != "process" && *swapScopeFlag != "system" {
		fmt.Fprintf(os.Stderr, "-swap-scope: %q is not process|system\n", *swapScopeFlag)
		return 2
	}
	if *loadCapFlag < 0 {
		fmt.Fprintf(os.Stderr, "-load-cap: %g is negative\n", *loadCapFlag)
		return 2
	}
	cfg.LoadCap = *loadCapFlag
	cfg.IdleGate, cfg.SwapScope, cfg.ContinueOnVoid = *idleGateFlag, *swapScopeFlag, *continueOnVoidFlag
	cfg.CtxPin, cfg.NGen, cfg.NComp = *ctxFlag, *ngenFlag, *ncompFlag

	models, err := bpPlanModels(*modelsFlag, cfg.Models)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 2
	}
	engines, err := bpPlanEngines(*enginesFlag)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 2
	}
	prefillDepths, err := bpsParseIntList(*prefillDepthsFlag)
	if err != nil {
		fmt.Fprintf(os.Stderr, "-prefill-depths: %v\n", err)
		return 2
	}
	decodeDepths, err := bpsParseIntList(*decodeDepthsFlag)
	if err != nil {
		fmt.Fprintf(os.Stderr, "-decode-depths: %v\n", err)
		return 2
	}
	if _, ok := cfg.Serve[*backendFlag]; !ok {
		fmt.Fprintf(os.Stderr, "-backend: %q is not cuda|cpu|metal|webgpu\n", *backendFlag)
		return 2
	}

	opts := bpsOpts{
		Backend: *backendFlag, Models: models, Engines: engines,
		PrefillDepths: prefillDepths, DecodeDepths: decodeDepths,
		Ctx: *ctxFlag, Runs: *runsFlag, NComp: *ncompFlag, SampledNComp: *sampledNCompFlag,
		NGen: *ngenFlag, PrefillN: *prefillNFlag, ABBA: *abbaFlag,
		SampledConfig: *sampledCfgFlag, SampledModels: bpsParseModelSubset(*sampledModelsFlag, models),
		Concurrency: *concFlag, ConcurrencyModels: bpsParseModelSubset(*concModelsFlag, models),
		MultiTurn: *multiTurnFlag, VerifyNoCacheOnce: *verifyNoCacheOnceFlag,
		CacheBar: *cacheBarFlag, RequireScaling: *requireScalingFlag,
		OllamaNumGPU: *ollamaNumGPUFlag, PreflightOnly: *preflightOnlyFlag, DryRunPreflight: *dryRunPreflightFlag,
	}

	rc, err := bpsRun(cfg, active, opts, outDir)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
	}
	return rc
}
