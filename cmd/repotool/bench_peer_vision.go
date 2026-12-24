package main

import (
	"cmp"
	"encoding/base64"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"
)

// bpvOpts configures one vision (image-turn) peer benchmark session.
type bpvOpts struct {
	Backend        string // "cpu", "metal", "cuda"
	ModelName      string
	GoinferModel   string
	GoinferMMProj  string
	LlamacppModel  string
	LlamacppMMProj string
	OllamaTag      string
	ImagePath      string
	Prompt         string
	Engines        []string
	Runs           int
	ABBA           int
	NGen           int
	Ctx            int
	OutPath        string
}

// bpvArmResult holds one engine's measured image-turn runs for one block.
type bpvArmResult struct {
	Engine      string         `json:"engine"`
	Block       int            `json:"block"`
	TTFTMS      []float64      `json:"ttft_ms_all"`
	DecodeTPS   []float64      `json:"decode_tps_all,omitempty"`
	Tokens      int            `json:"tokens"`
	ColdStartMS *float64       `json:"cold_start_ms,omitempty"`
	Swap        map[string]any `json:"swap,omitempty"`
	Mem         map[string]any `json:"mem,omitempty"`
	Error       string         `json:"error,omitempty"`
}

// bpvDoc is the JSON output written by `repotool bench-peer-vision` and graded by `bench-peer-grade`.
type bpvDoc struct {
	Kind    string         `json:"kind"`
	Header  map[string]any `json:"header"`
	Cells   []bpvCell      `json:"cells"`
	Refused string         `json:"refused,omitempty"`
}

type bpvCell struct {
	Model   string         `json:"model"`
	Backend string         `json:"backend"`
	NGen    int            `json:"ngen"`
	Ctx     int            `json:"ctx"`
	Arms    []bpvArmResult `json:"arms"`
}

func bpvBuildPayload(opts bpvOpts, engine, b64 string) map[string]any {
	prompt := cmp.Or(opts.Prompt, "Describe this image in detail.")
	if engine == "ollama" {
		o := map[string]any{
			"temperature": 0.0,
			"seed":        1,
			"num_predict": opts.NGen,
			"num_ctx":     opts.Ctx,
		}
		if opts.Backend == "cpu" {
			o["num_gpu"] = 0
		}
		return map[string]any{
			"model":   opts.OllamaTag,
			"stream":  true,
			"options": o,
			"messages": []map[string]any{{
				"role":    "user",
				"content": prompt,
				"images":  []string{b64},
			}},
		}
	}
	return map[string]any{
		"model":          "bench",
		"stream":         true,
		"temperature":    0.0,
		"seed":           1,
		"max_tokens":     opts.NGen,
		"stream_options": map[string]any{"include_usage": true},
		"messages": []map[string]any{{
			"role": "user",
			"content": []map[string]any{
				{"type": "text", "text": prompt},
				{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64," + b64}},
			},
		}},
	}
}

// bpvMeasureEndpoint runs one warmup + len(images)-1 timed image-turn requests against url.
// Each request receives a distinct base64 PNG so vision-tower caching cannot hide prefill cost.
func bpvMeasureEndpoint(opts bpvOpts, engine, url string, images []string, block int, startTime time.Time, mem *bpMemWatch) bpvArmResult {
	res := bpvArmResult{Engine: engine, Block: block}
	if len(images) < 2 {
		res.Error = "need at least 2 images (warmup + timed)"
		return res
	}
	parse := bpParseOpenAI
	if engine == "ollama" {
		parse = bpParseOllama
	}

	// Warmup request measures cold-start-to-first-token and primes caches.
	warmSR, err := bpPostStream(url, bpvBuildPayload(opts, engine, images[0]), parse)
	if err != nil {
		res.Error = fmt.Sprintf("warmup failed: %v", err)
		return res
	}
	if !warmSR.HasFirst {
		res.Error = "warmup returned no first token"
		return res
	}
	cs := bpgRound(time.Since(startTime).Seconds()*1000, 1)
	res.ColdStartMS = &cs
	if mem != nil {
		mem.Measure()
	}

	for _, b64 := range images[1:] {
		t0 := time.Now()
		sr, err := bpPostStream(url, bpvBuildPayload(opts, engine, b64), parse)
		if err != nil {
			res.Error = err.Error()
			return res
		}
		if !sr.HasFirst {
			res.Error = "timed request returned no first token"
			return res
		}
		ttftMS := sr.TFirst.Sub(t0).Seconds() * 1000
		if ttftMS <= 0 {
			ttftMS = 0.01
		}
		res.TTFTMS = append(res.TTFTMS, bpgRound(ttftMS, 2))

		toks := sr.Chunks
		if sr.Reported != nil && *sr.Reported > 0 {
			toks = *sr.Reported
		}
		res.Tokens += toks
		if opts.NGen > 1 && sr.HasLast && toks > 1 {
			if dt := sr.TLast.Sub(sr.TFirst).Seconds(); dt > 0 {
				tps := float64(toks-1) / dt
				res.DecodeTPS = append(res.DecodeTPS, bpgRound(tps, 2))
			}
		}
		if mem != nil {
			mem.Mark()
		}
	}
	return res
}

func bpvRunArm(cfg *bpConfig, active *bpActiveProc, opts bpvOpts, images []string, engine string, block int) bpvArmResult {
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
			bpStopProc(cmd, 30*time.Second, cfg.StopSettle)
			active.Set(nil)
		}
	}()

	var port int
	var url string
	switch engine {
	case "goinfer":
		bin := cfg.Serve[opts.Backend]
		if bin == "" {
			return bpvArmResult{Engine: engine, Block: block, Error: fmt.Sprintf("no goinfer serve binary for backend %q", opts.Backend)}
		}
		args := []string{
			"-model", "bench=" + opts.GoinferModel,
			"-backend", opts.Backend,
			"-ctx", strconv.Itoa(opts.Ctx),
			"-addr", fmt.Sprintf("127.0.0.1:%d", bpGPort),
		}
		if opts.GoinferMMProj != "" {
			args = append(args, "-mmproj", opts.GoinferMMProj)
		}
		cmd = exec.Command(bin, args...)
		port = bpGPort
		url = fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", bpGPort)
	case "llamacpp":
		modelPath := cmp.Or(opts.LlamacppModel, opts.GoinferModel)
		mmprojPath := cmp.Or(opts.LlamacppMMProj, opts.GoinferMMProj)
		ngl := "99"
		if opts.Backend == "cpu" {
			ngl = "0"
		}
		args := []string{
			"-m", modelPath,
			"--host", "127.0.0.1",
			"--port", strconv.Itoa(bpLPort),
			"-c", strconv.Itoa(opts.Ctx),
			"-ngl", ngl,
		}
		if mmprojPath != "" {
			args = append(args, "--mmproj", mmprojPath)
		}
		cmd = exec.Command(cfg.Llamacpp, args...)
		port = bpLPort
		url = fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", bpLPort)
	case "ollama":
		cmd = exec.Command(cfg.Ollama, "serve")
		cmd.Env = append(os.Environ(), "OLLAMA_MODELS="+cfg.OllamaModels, fmt.Sprintf("OLLAMA_HOST=127.0.0.1:%d", bpOPort))
		port = bpOPort
		url = fmt.Sprintf("http://127.0.0.1:%d/api/chat", bpOPort)
	default:
		return bpvArmResult{Engine: engine, Block: block, Error: fmt.Sprintf("unsupported engine %q", engine)}
	}

	bpSetProcGroup(cmd)
	if err := cmd.Start(); err != nil {
		cmd = nil
		return bpvArmResult{Engine: engine, Block: block, Error: err.Error()}
	}
	active.Set(cmd)
	swap.Start(cmd.Process.Pid)
	mem = newBPMemWatch(cfg.memSource(opts.Backend), cmd.Process.Pid).Start()

	loadTimeout := time.Duration(cfg.LoadTimeoutS) * time.Second
	ready := bpWaitPort(port, loadTimeout)
	if ready && engine == "llamacpp" {
		ready = bpWaitLlamaCppReady(port, loadTimeout)
	}
	if !ready {
		st := swap.Stop()
		return bpvArmResult{Engine: engine, Block: block, Swap: st, Error: "server did not come up"}
	}

	res := bpvMeasureEndpoint(opts, engine, url, images, block, tCell, mem)
	res.Mem = mem.Finish()
	var void string
	if res.Swap, void = bpStopSwapWatch(swap, res.Mem); void != "" && res.Error == "" {
		res.Error = void
	}
	return res
}

func runBenchPeerVision(args []string) int {
	fs := flag.NewFlagSet("bench-peer-vision", flag.ContinueOnError)
	backend := fs.String("backend", "metal", "backend: cpu, metal, or cuda")
	modelName := fs.String("model-name", "", "short model label for results (default: basename of -model)")
	goinferModel := fs.String("model", "", "checkpoint path for goinfer (required)")
	goinferMMProj := fs.String("mmproj", "", "optional mmproj GGUF path for goinfer")
	llamaModel := fs.String("llama-model", "", "checkpoint path for llama-server (default: -model)")
	llamaMMProj := fs.String("llama-mmproj", "", "optional mmproj GGUF path for llama-server (default: -mmproj)")
	ollamaTag := fs.String("ollama-tag", "", "Ollama model tag")
	imagePath := fs.String("image", "", "base PNG/JPEG image path (required)")
	prompt := fs.String("prompt", "Describe this image in detail.", "text prompt sent beside each image")
	engines := fs.String("engines", "goinfer,llamacpp", "comma-separated engines: goinfer,llamacpp,ollama")
	runs := fs.Int("runs", 4, "timed image requests per block")
	abba := fs.Int("abba", 2, "number of A B B A blocks")
	ngen := fs.Int("ngen", 64, "max output tokens per image turn")
	ctxSize := fs.Int("ctx", 4096, "context length")
	outPath := fs.String("out", "", "output JSON path (required)")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *goinferModel == "" || *imagePath == "" || *outPath == "" {
		fmt.Fprintln(os.Stderr, "usage: repotool bench-peer-vision -model <path> -image <path> -out <file.json> [flags]")
		return 2
	}
	checkPaths := []string{bpExpandHome(*goinferModel)}
	for _, p := range []string{*goinferMMProj, *llamaModel, *llamaMMProj} {
		if p != "" {
			checkPaths = append(checkPaths, bpExpandHome(p))
		}
	}
	if err := bpCheckBenchDisk(checkPaths); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}

	label := "bench-peer-vision " + strings.Join(args, " ")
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

	cfg, err := bpLoadConfig(*outPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}

	nImages := max(1, *runs) + 1
	images := make([]string, nImages)
	for i := range images {
		raw, err := bpFreshImage(bpExpandHome(*imagePath), i)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		images[i] = base64.StdEncoding.EncodeToString(raw)
	}

	var engList []string
	for e := range strings.SplitSeq(*engines, ",") {
		if t := strings.TrimSpace(e); t != "" {
			engList = append(engList, t)
		}
	}
	opts := bpvOpts{
		Backend:        *backend,
		ModelName:      cmp.Or(*modelName, filepath.Base(bpExpandHome(*goinferModel))),
		GoinferModel:   bpExpandHome(*goinferModel),
		GoinferMMProj:  bpExpandHome(*goinferMMProj),
		LlamacppModel:  bpExpandHome(*llamaModel),
		LlamacppMMProj: bpExpandHome(*llamaMMProj),
		OllamaTag:      *ollamaTag,
		ImagePath:      bpExpandHome(*imagePath),
		Prompt:         *prompt,
		Engines:        engList,
		Runs:           max(1, *runs),
		ABBA:           max(1, *abba),
		NGen:           max(1, *ngen),
		Ctx:            max(512, *ctxSize),
		OutPath:        *outPath,
	}

	var arms []bpvArmResult
	for b := range opts.ABBA {
		order := slices.Clone(opts.Engines)
		if b%2 == 1 {
			slices.Reverse(order)
		}
		for _, eng := range order {
			arms = append(arms, bpvRunArm(cfg, active, opts, images, eng, b))
		}
	}

	doc := bpvDoc{
		Kind: "bench-peer-vision",
		Header: map[string]any{
			"backend": opts.Backend,
			"date":    time.Now().UTC().Format(time.RFC3339),
			"runs":    opts.Runs,
			"abba":    opts.ABBA,
			"ngen":    opts.NGen,
			"ctx":     opts.Ctx,
		},
		Cells: []bpvCell{{
			Model:   opts.ModelName,
			Backend: opts.Backend,
			NGen:    opts.NGen,
			Ctx:     opts.Ctx,
			Arms:    arms,
		}},
	}
	if err := os.MkdirAll(filepath.Dir(*outPath), 0o755); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	raw, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	if err := os.WriteFile(*outPath, raw, 0o644); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	fmt.Printf("wrote %s\n", *outPath)
	return 0
}
