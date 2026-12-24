package main

import (
	"bytes"
	"cmp"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"
)

// bpeOpts configures one embeddings or rerank peer benchmark session.
type bpeOpts struct {
	Mode          string // "embed" or "rerank"
	Backend       string // "cpu", "metal", "cuda"
	ModelName     string // label written to results
	GoinferModel  string // checkpoint path for goinfer
	LlamacppModel string // checkpoint path for llama-server (defaults to GoinferModel)
	OllamaTag     string // Ollama model tag (embed mode)
	Engines       []string
	Runs          int
	ABBA          int
	BatchSize     int
	ApproxTokens  int
	Query         string
	Documents     []string
	OutPath       string
}

// bpeArmResult holds one engine's measured runs for one A B B A block (or whole session).
type bpeArmResult struct {
	Engine      string         `json:"engine"`
	Block       int            `json:"block"`
	Rates       []float64      `json:"rates"`
	LatencyMS   []float64      `json:"latency_ms_all"`
	TokensPerS  []float64      `json:"tokens_per_sec,omitempty"`
	ColdStartMS *float64       `json:"cold_start_ms,omitempty"`
	SampleVec   []float64      `json:"sample_vec,omitempty"`
	RankOrder   []int          `json:"rank_order,omitempty"`
	RankScores  []float64      `json:"rank_scores,omitempty"`
	Swap        map[string]any `json:"swap,omitempty"`
	Mem         map[string]any `json:"mem,omitempty"`
	Error       string         `json:"error,omitempty"`
}

// bpeDoc is the JSON output written by `repotool bench-peer-embed` and graded by `bench-peer-grade`.
type bpeDoc struct {
	Kind    string         `json:"kind"`
	Mode    string         `json:"mode"`
	Header  map[string]any `json:"header"`
	Cells   []bpeCell      `json:"cells"`
	Refused string         `json:"refused,omitempty"`
}

type bpeCell struct {
	Model     string         `json:"model"`
	Backend   string         `json:"backend"`
	Mode      string         `json:"mode"`
	BatchSize int            `json:"batch_size"`
	Arms      []bpeArmResult `json:"arms"`
}

var bpeDefaultRerankDocs = []string{
	"Go is a statically typed, compiled language with built-in concurrency primitives.",
	"Bananas are a good source of potassium and dietary fiber.",
	"Pure-Go LLM inference runs quantized transformer models in-process without cgo.",
	"The Pacific Ocean is the largest and deepest oceanic division on Earth.",
	"KV caches store past key and value projections so decode steps avoid recomputing the prompt.",
	"Sourdough bread ferments slowly using wild yeast and lactic acid bacteria.",
	"Quantizing weights to 4-bit integers reduces memory bandwidth during token generation.",
	"Mount Rainier is an active stratovolcano located southeast of Seattle.",
}

const bpeDefaultRerankQuery = "How does pure-Go quantized LLM inference use KV caches?"

// bpeCosine returns the cosine similarity between a and b, or (0, false) if lengths mismatch or norms are zero.
func bpeCosine(a, b []float64) (float64, bool) {
	if len(a) == 0 || len(a) != len(b) {
		return 0, false
	}
	var dot, na, nb float64
	for i := range a {
		dot += a[i] * b[i]
		na += a[i] * a[i]
		nb += b[i] * b[i]
	}
	if na == 0 || nb == 0 {
		return 0, false
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb)), true
}

// bpeTopKOverlap returns the fraction of indices in the top k that appear in both a and b, plus whether top-1 matches.
func bpeTopKOverlap(a, b []int, k int) (overlap float64, top1 bool) {
	if len(a) == 0 || len(b) == 0 {
		return 0, false
	}
	top1 = a[0] == b[0]
	n := min(k, min(len(a), len(b)))
	if n == 0 {
		return 0, top1
	}
	hits := 0
	for _, idx := range a[:n] {
		if slices.Contains(b[:n], idx) {
			hits++
		}
	}
	return float64(hits) / float64(n), top1
}

type bpeEmbedResp struct {
	Vec    []float64
	Tokens int
}

type bpeRerankResp struct {
	Order  []int
	Scores []float64
}

func bpePostJSON(client *http.Client, url string, payload map[string]any) ([]byte, error) {
	raw, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	resp, err := client.Post(url, "application/json", bytes.NewReader(raw))
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}
	return body, nil
}

func bpePostEmbed(client *http.Client, engine, url, modelTag string, texts []string, backend string) (bpeEmbedResp, error) {
	var payload map[string]any
	if engine == "ollama" {
		payload = map[string]any{"model": modelTag, "input": texts}
		if backend == "cpu" {
			payload["options"] = map[string]any{"num_gpu": 0}
		}
	} else {
		payload = map[string]any{"model": "bench", "input": texts}
	}
	body, err := bpePostJSON(client, url, payload)
	if err != nil {
		return bpeEmbedResp{}, err
	}
	var doc map[string]any
	if err := json.Unmarshal(body, &doc); err != nil {
		return bpeEmbedResp{}, err
	}
	var out bpeEmbedResp
	if engine == "ollama" {
		if embs, ok := doc["embeddings"].([]any); ok && len(embs) > 0 {
			out.Vec, _ = bpgFloats(embs[0])
		}
		if n, ok := vrNum(doc["prompt_eval_count"]); ok {
			out.Tokens = int(n)
		}
		if len(out.Vec) == 0 {
			return out, fmt.Errorf("ollama /api/embed returned no embeddings")
		}
		return out, nil
	}
	if data, ok := doc["data"].([]any); ok && len(data) > 0 {
		if first, ok := data[0].(map[string]any); ok {
			out.Vec, _ = bpgFloats(first["embedding"])
		}
	}
	if u, ok := doc["usage"].(map[string]any); ok {
		if n, ok := vrNum(cmp.Or(u["prompt_tokens"], u["total_tokens"])); ok {
			out.Tokens = int(n)
		}
	}
	if len(out.Vec) == 0 {
		return out, fmt.Errorf("%s /v1/embeddings returned no embeddings", engine)
	}
	return out, nil
}

func bpePostRerank(client *http.Client, url, query string, docs []string) (bpeRerankResp, error) {
	payload := map[string]any{
		"model":     "bench",
		"query":     query,
		"documents": docs,
	}
	body, err := bpePostJSON(client, url, payload)
	if err != nil {
		return bpeRerankResp{}, err
	}
	var doc struct {
		Results []struct {
			Index          int     `json:"index"`
			RelevanceScore float64 `json:"relevance_score"`
		} `json:"results"`
	}
	if err := json.Unmarshal(body, &doc); err != nil {
		return bpeRerankResp{}, err
	}
	if len(doc.Results) == 0 {
		return bpeRerankResp{}, fmt.Errorf("/v1/rerank returned no results")
	}
	type pair struct {
		idx   int
		score float64
	}
	ps := make([]pair, len(doc.Results))
	for i, r := range doc.Results {
		ps[i] = pair{idx: r.Index, score: r.RelevanceScore}
	}
	slices.SortStableFunc(ps, func(a, b pair) int {
		if c := cmp.Compare(b.score, a.score); c != 0 {
			return c
		}
		return cmp.Compare(a.idx, b.idx)
	})
	out := bpeRerankResp{
		Order:  make([]int, len(ps)),
		Scores: make([]float64, len(ps)),
	}
	for i, p := range ps {
		out.Order[i] = p.idx
		out.Scores[i] = p.score
	}
	return out, nil
}

// bpeMeasureEndpoint runs warmup + opts.Runs timed requests against a live server endpoint and returns its arm result.
// mem may be nil in unit tests.
func bpeMeasureEndpoint(client *http.Client, opts bpeOpts, engine, url string, block int, startTime time.Time, mem *bpMemWatch) bpeArmResult {
	res := bpeArmResult{Engine: engine, Block: block}
	texts := make([]string, max(1, opts.BatchSize))
	for i := range texts {
		texts[i] = fmt.Sprintf("Item %d. %s", i+1, bpEmbedFillerText(max(16, opts.ApproxTokens)))
	}
	docs := opts.Documents
	if len(docs) == 0 {
		docs = bpeDefaultRerankDocs
	}
	query := cmp.Or(opts.Query, bpeDefaultRerankQuery)

	// Warmup request measures cold-start-to-first-response and primes caches/kernels.
	if opts.Mode == "rerank" {
		if _, err := bpePostRerank(client, url, query, docs); err != nil {
			res.Error = fmt.Sprintf("warmup failed: %v", err)
			return res
		}
	} else {
		if _, err := bpePostEmbed(client, engine, url, opts.OllamaTag, texts, opts.Backend); err != nil {
			res.Error = fmt.Sprintf("warmup failed: %v", err)
			return res
		}
	}
	cs := bpgRound(time.Since(startTime).Seconds()*1000, 1)
	res.ColdStartMS = &cs
	if mem != nil {
		mem.Measure()
	}

	nItems := float64(len(texts))
	if opts.Mode == "rerank" {
		nItems = float64(len(docs))
	}
	for range max(1, opts.Runs) {
		t0 := time.Now()
		if opts.Mode == "rerank" {
			rr, err := bpePostRerank(client, url, query, docs)
			if err != nil {
				res.Error = err.Error()
				return res
			}
			dt := time.Since(t0).Seconds()
			if dt <= 0 {
				dt = 1e-6
			}
			res.Rates = append(res.Rates, bpgRound(nItems/dt, 2))
			res.LatencyMS = append(res.LatencyMS, bpgRound(dt*1000, 2))
			if len(res.RankOrder) == 0 {
				res.RankOrder = rr.Order
				res.RankScores = bpgRoundAll(rr.Scores, 4)
			}
		} else {
			er, err := bpePostEmbed(client, engine, url, opts.OllamaTag, texts, opts.Backend)
			if err != nil {
				res.Error = err.Error()
				return res
			}
			dt := time.Since(t0).Seconds()
			if dt <= 0 {
				dt = 1e-6
			}
			res.Rates = append(res.Rates, bpgRound(nItems/dt, 2))
			res.LatencyMS = append(res.LatencyMS, bpgRound(dt*1000, 2))
			if er.Tokens > 0 {
				res.TokensPerS = append(res.TokensPerS, bpgRound(float64(er.Tokens)/dt, 1))
			}
			if len(res.SampleVec) == 0 {
				res.SampleVec = er.Vec
			}
		}
		if mem != nil {
			mem.Mark()
		}
	}
	return res
}

func bpeRunArm(cfg *bpConfig, active *bpActiveProc, opts bpeOpts, engine string, block int) bpeArmResult {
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
			return bpeArmResult{Engine: engine, Block: block, Error: fmt.Sprintf("no goinfer serve binary for backend %q", opts.Backend)}
		}
		var args []string
		if opts.Mode == "rerank" {
			args = []string{"-model", "bench=" + opts.GoinferModel, "-backend", opts.Backend, "-addr", fmt.Sprintf("127.0.0.1:%d", bpEmbedPort)}
			url = fmt.Sprintf("http://127.0.0.1:%d/v1/rerank", bpEmbedPort)
		} else {
			args = []string{"-embed-model", opts.GoinferModel, "-backend", opts.Backend, "-addr", fmt.Sprintf("127.0.0.1:%d", bpEmbedPort)}
			url = fmt.Sprintf("http://127.0.0.1:%d/v1/embeddings", bpEmbedPort)
		}
		cmd = exec.Command(bin, args...)
		port = bpEmbedPort
	case "llamacpp":
		modelPath := cmp.Or(opts.LlamacppModel, opts.GoinferModel)
		ngl := "99"
		if opts.Backend == "cpu" {
			ngl = "0"
		}
		args := []string{"-m", modelPath, "--host", "127.0.0.1", "--port", strconv.Itoa(bpLPort), "-ngl", ngl}
		if opts.Mode == "rerank" {
			args = append(args, "--reranking", "--pooling", "rank")
			url = fmt.Sprintf("http://127.0.0.1:%d/v1/rerank", bpLPort)
		} else {
			args = append(args, "--embedding")
			url = fmt.Sprintf("http://127.0.0.1:%d/v1/embeddings", bpLPort)
		}
		cmd = exec.Command(cfg.Llamacpp, args...)
		port = bpLPort
	case "ollama":
		if opts.Mode == "rerank" {
			return bpeArmResult{Engine: engine, Block: block, Error: "ollama does not support /v1/rerank"}
		}
		cmd = exec.Command(cfg.Ollama, "serve")
		cmd.Env = append(os.Environ(), "OLLAMA_MODELS="+cfg.OllamaModels, fmt.Sprintf("OLLAMA_HOST=127.0.0.1:%d", bpOPort))
		port = bpOPort
		url = fmt.Sprintf("http://127.0.0.1:%d/api/embed", bpOPort)
	default:
		return bpeArmResult{Engine: engine, Block: block, Error: fmt.Sprintf("unsupported engine %q", engine)}
	}

	bpSetProcGroup(cmd)
	if err := cmd.Start(); err != nil {
		cmd = nil
		return bpeArmResult{Engine: engine, Block: block, Error: err.Error()}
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
		return bpeArmResult{Engine: engine, Block: block, Swap: st, Error: "server did not come up"}
	}

	client := &http.Client{Timeout: 120 * time.Second}
	res := bpeMeasureEndpoint(client, opts, engine, url, block, tCell, mem)
	res.Mem = mem.Finish()
	var void string
	if res.Swap, void = bpStopSwapWatch(swap, res.Mem); void != "" && res.Error == "" {
		res.Error = void
	}
	return res
}

func runBenchPeerEmbed(args []string) int {
	fs := flag.NewFlagSet("bench-peer-embed", flag.ContinueOnError)
	mode := fs.String("mode", "embed", "benchmark mode: embed or rerank")
	backend := fs.String("backend", "cpu", "backend: cpu, metal, or cuda")
	modelName := fs.String("model-name", "", "short model label for results (default: basename of -model)")
	goinferModel := fs.String("model", "", "checkpoint path for goinfer (required)")
	llamaModel := fs.String("llama-model", "", "checkpoint path for llama-server (default: -model)")
	ollamaTag := fs.String("ollama-tag", "", "Ollama model tag (embed mode)")
	engines := fs.String("engines", "goinfer,llamacpp", "comma-separated engines: goinfer,llamacpp,ollama")
	runs := fs.Int("runs", 5, "timed requests per block")
	abba := fs.Int("abba", 2, "number of A B B A blocks")
	batchSize := fs.Int("batch", 16, "inputs per embed request")
	approxTokens := fs.Int("tokens", 128, "approximate tokens per embed input")
	outPath := fs.String("out", "", "output JSON path (required)")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *mode != "embed" && *mode != "rerank" {
		fmt.Fprintf(os.Stderr, "bench-peer-embed: -mode must be embed or rerank, got %q\n", *mode)
		return 2
	}
	if *goinferModel == "" || *outPath == "" {
		fmt.Fprintln(os.Stderr, "usage: repotool bench-peer-embed -model <path> -out <file.json> [flags]")
		return 2
	}
	checkPaths := []string{bpExpandHome(*goinferModel)}
	if *llamaModel != "" {
		checkPaths = append(checkPaths, bpExpandHome(*llamaModel))
	}
	if err := bpCheckBenchDisk(checkPaths); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}

	label := "bench-peer-embed " + strings.Join(args, " ")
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
	var engList []string
	for e := range strings.SplitSeq(*engines, ",") {
		if t := strings.TrimSpace(e); t != "" {
			engList = append(engList, t)
		}
	}
	opts := bpeOpts{
		Mode:          *mode,
		Backend:       *backend,
		ModelName:     cmp.Or(*modelName, filepath.Base(bpExpandHome(*goinferModel))),
		GoinferModel:  bpExpandHome(*goinferModel),
		LlamacppModel: bpExpandHome(*llamaModel),
		OllamaTag:     *ollamaTag,
		Engines:       engList,
		Runs:          max(1, *runs),
		ABBA:          max(1, *abba),
		BatchSize:     max(1, *batchSize),
		ApproxTokens:  max(16, *approxTokens),
		OutPath:       *outPath,
	}

	var arms []bpeArmResult
	for b := range opts.ABBA {
		order := slices.Clone(opts.Engines)
		if b%2 == 1 {
			slices.Reverse(order)
		}
		for _, eng := range order {
			arms = append(arms, bpeRunArm(cfg, active, opts, eng, b))
		}
	}

	doc := bpeDoc{
		Kind: "bench-peer-embed",
		Mode: opts.Mode,
		Header: map[string]any{
			"backend": opts.Backend,
			"mode":    opts.Mode,
			"date":    time.Now().UTC().Format(time.RFC3339),
			"runs":    opts.Runs,
			"abba":    opts.ABBA,
		},
		Cells: []bpeCell{{
			Model:     opts.ModelName,
			Backend:   opts.Backend,
			Mode:      opts.Mode,
			BatchSize: opts.BatchSize,
			Arms:      arms,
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
