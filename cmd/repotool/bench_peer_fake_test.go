//go:build !windows

package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

// TestMain lets the test binary stand in for an engine's server: a wrapper script sets BP_FAKE_ENGINE and execs it with
// the engine's own command line, so the harness starts, queries and stops it as it would the real one.
func TestMain(m *testing.M) {
	if kind := os.Getenv("BP_FAKE_ENGINE"); kind != "" {
		os.Exit(bpFakeEngine(kind, os.Args[1:]))
	}
	os.Exit(m.Run())
}

func bpFakeLog(rec map[string]any) {
	path := os.Getenv("BP_FAKE_LOG")
	if path == "" {
		return
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return
	}
	defer f.Close()
	b, _ := json.Marshal(rec)
	_, _ = f.Write(append(b, '\n'))
}

func bpFakeArg(args []string, name string) string {
	if i := slices.Index(args, name); i >= 0 && i+1 < len(args) {
		return args[i+1]
	}
	return ""
}

// bpFakeEngine serves the chat endpoint of the engine kind names. An OpenAI-style fake reports usage only when the
// request asks for it. BP_FAKE_PROMPT_TOKENS overrides the prompt-token count it reports (the prompt's word count
// otherwise), BP_FAKE_NO_TEXT makes it stream no text, BP_FAKE_REASONING makes it stream its text in the reasoning field,
// BP_FAKE_DECODE_PATH is the decode path a goinfer fake logs, and BP_FAKE_VERSION is what --version prints.
func bpFakeEngine(kind string, args []string) int {
	if slices.Contains(args, "--version") {
		v := os.Getenv("BP_FAKE_VERSION")
		if kind == "llamacpp" {
			fmt.Fprintf(os.Stderr, "version: %s\nbuilt with fakecc 1.0 for a test\n", v)
		} else {
			fmt.Println(v)
		}
		return 0
	}
	if kind == "runner" {
		time.Sleep(time.Hour)
		return 0
	}
	var addr string
	switch kind {
	case "goinfer":
		addr = bpFakeArg(args, "-addr")
		fmt.Fprintf(os.Stderr, "decode path: %s\n", os.Getenv("BP_FAKE_DECODE_PATH"))
	case "ollama":
		addr = os.Getenv("OLLAMA_HOST")
		child := exec.Command(os.Args[0])
		child.Env = append(os.Environ(), "BP_FAKE_ENGINE=runner")
		if err := child.Start(); err != nil {
			return 1
		}
		term := make(chan os.Signal, 1)
		signal.Notify(term, syscall.SIGTERM)
		go func() {
			<-term
			_ = child.Process.Kill()
			os.Exit(0)
		}()
	default:
		addr = "127.0.0.1:" + bpFakeArg(args, "--port")
		if kind == "llamacpp" {
			fmt.Fprintln(os.Stderr, "system_info: n_threads = 8 | FAKE = 1 | AVX2 = 1 |")
		}
	}
	bpFakeLog(map[string]any{"kind": kind, "argv": args, "ollama_models": os.Getenv("OLLAMA_MODELS"), "version": os.Getenv("BP_FAKE_VERSION")})

	promptTokens := func(body map[string]any) int {
		if n, err := strconv.Atoi(os.Getenv("BP_FAKE_PROMPT_TOKENS")); err == nil {
			return n
		}
		msgs, _ := body["messages"].([]any)
		last, _ := msgs[len(msgs)-1].(map[string]any)
		text, _ := last["content"].(string)
		return len(strings.Fields(text))
	}
	read := func(r *http.Request) map[string]any {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		bpFakeLog(map[string]any{"kind": kind, "path": r.URL.Path, "body": body})
		return body
	}
	emit := func(w http.ResponseWriter, format string, a ...any) {
		fmt.Fprintf(w, format, a...)
		w.(http.Flusher).Flush()
		time.Sleep(time.Millisecond)
	}
	// BP_FAKE_NO_TEXT: a server that generates nothing (no text, and a reported count of 0). BP_FAKE_HIDDEN_FIRST: a
	// server whose one token is a control token its parser drops, as Gemma 4's thinking-channel opener is: no text, and a
	// reported count of the tokens asked for.
	noText := os.Getenv("BP_FAKE_NO_TEXT") != "" || os.Getenv("BP_FAKE_HIDDEN_FIRST") != ""
	reported := func(n int) int {
		if os.Getenv("BP_FAKE_NO_TEXT") != "" {
			return 0
		}
		return n
	}
	openAIField, ollamaField := "content", "content"
	if os.Getenv("BP_FAKE_REASONING") != "" {
		openAIField, ollamaField = "reasoning_content", "thinking"
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) { fmt.Fprint(w, `{"status":"ok"}`) })
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		body := read(r)
		n, _ := body["max_tokens"].(float64)
		emit(w, "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n")
		for range int(n) {
			if !noText {
				emit(w, "data: {\"choices\":[{\"delta\":{\"%s\":\"tok \"}}]}\n\n", openAIField)
			}
		}
		if so, _ := body["stream_options"].(map[string]any); so["include_usage"] == true {
			emit(w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d}}\n\n", promptTokens(body), reported(int(n)))
		}
		emit(w, "data: [DONE]\n\n")
	})
	mux.HandleFunc("/api/chat", func(w http.ResponseWriter, r *http.Request) {
		body := read(r)
		opts, _ := body["options"].(map[string]any)
		n, _ := opts["num_predict"].(float64)
		for range int(n) {
			if !noText {
				emit(w, "{\"message\":{\"%s\":\"tok \"},\"done\":false}\n", ollamaField)
			}
		}
		emit(w, "{\"done\":true,\"eval_count\":%d,\"prompt_eval_count\":%d,\"eval_duration\":1000}\n", reported(int(n)), promptTokens(body))
	})
	if err := http.ListenAndServe(addr, mux); err != nil {
		fmt.Fprintln(os.Stderr, err)
	}
	return 1
}

// bpFakeBin writes a wrapper that runs this test binary as the engine kind, with extra KEY=value settings.
func bpFakeBin(t *testing.T, dir, name, kind, log string, env ...string) string {
	t.Helper()
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	script := "#!/bin/sh\nexport BP_FAKE_ENGINE=" + kind + " BP_FAKE_LOG='" + log + "'"
	for _, kv := range env {
		k, v, _ := strings.Cut(kv, "=")
		script += " " + k + "='" + v + "'"
	}
	script += "\nexec '" + self + "' \"$@\"\n"
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return path
}

func bpFreePorts(t *testing.T) bpPorts {
	t.Helper()
	var ports [4]int
	for i := range ports {
		l, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		defer l.Close()
		ports[i] = l.Addr().(*net.TCPAddr).Port
	}
	return bpPorts{Goinfer: ports[0], Ollama: ports[1], Llamacpp: ports[2], Mlx: ports[3]}
}

// bpFakeConfig is a harness configuration whose every engine is a fake, on free ports, with a swap reading that never
// moves, a GPU no process holds, and the real per-process memory reader of the machine the test runs on.
func bpFakeConfig(t *testing.T, log string, goinferEnv ...string) *bpConfig {
	t.Helper()
	dir := t.TempDir()
	gguf := filepath.Join(dir, "m.gguf")
	writeMinimalGGUF(t, gguf, 15)
	mlxDir := filepath.Join(dir, "mlx")
	if err := os.MkdirAll(mlxDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(mlxDir, "config.json"), []byte(`{"quantization":{"bits":4}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	serve := bpFakeBin(t, dir, "serve", "goinfer", log, append([]string{"BP_FAKE_DECODE_PATH=metal-resident (int4)"}, goinferEnv...)...)
	zero := 0.0
	return &bpConfig{
		Ollama:       bpFakeBin(t, dir, "ollama", "ollama", log, "BP_FAKE_VERSION=ollama version is 0.40.22"),
		OllamaModels: filepath.Join(dir, "store-new"),
		Llamacpp:     bpFakeBin(t, dir, "llama-server", "llamacpp", log, "BP_FAKE_VERSION=9001 (abc1234)"),
		MlxBin:       bpFakeBin(t, dir, "mlx_lm.server", "mlx", log),
		MlxModels:    map[string]string{"m": mlxDir},
		Models:       map[string][2]string{"m": {gguf, "mtag"}},
		Serve:        map[string]string{"cpu": serve, "cuda": serve, "metal": serve},
		ServeOld:     map[string]string{},
		LoadTimeoutS: 20,
		NGen:         4,
		ServeLogDir:  filepath.Join(dir, "serve-logs"),
		FitNeed:      map[string]int{},
		Ports:        bpFreePorts(t),
		Probes: bpProbes{
			Swap: func() *bpSwapWatch {
				return newBPSwapWatch(func() *float64 { return &zero }, func() (*float64, *float64) { return &zero, &zero }, map[string]string{})
			},
			GPUApps: func() []string { return nil },
		},
	}
}

// bpFakeRequests reads a fake log back: each engine's start record and the bodies it was sent.
func bpFakeRequests(t *testing.T, log string) (starts map[string]map[string]any, bodies map[string][]map[string]any) {
	t.Helper()
	b, err := os.ReadFile(log)
	if err != nil {
		t.Fatal(err)
	}
	starts, bodies = map[string]map[string]any{}, map[string][]map[string]any{}
	for line := range strings.SplitSeq(strings.TrimSpace(string(b)), "\n") {
		var rec map[string]any
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			t.Fatalf("fake log line %q: %v", line, err)
		}
		kind, _ := rec["kind"].(string)
		if body, ok := rec["body"].(map[string]any); ok {
			bodies[kind] = append(bodies[kind], body)
		} else {
			starts[kind] = rec
		}
	}
	return starts, bodies
}

func bpFakePrompt(body map[string]any) string {
	msgs, _ := body["messages"].([]any)
	last, _ := msgs[len(msgs)-1].(map[string]any)
	text, _ := last["content"].(string)
	return text
}

func bpFakeArgv(start map[string]any) []string {
	var out []string
	for _, a := range start["argv"].([]any) {
		out = append(out, a.(string))
	}
	return out
}

var bpFakeEntry = bpPromptEntry{Text: "one two three four five six seven eight nine ten eleven twelve", Tokens: 12}

// TestBenchPeerPrefill_everyArmGetsTheSameRequest runs a first-token cell on goinfer, Ollama, llama.cpp and mlx-lm fakes
// and reads back what each server was started with and sent.
func TestBenchPeerPrefill_everyArmGetsTheSameRequest(t *testing.T) {
	log := filepath.Join(t.TempDir(), "fake.jsonl")
	cfg := bpFakeConfig(t, log)
	o := bppOpts{Backend: "metal", N: 3, NGen: 1, OllamaNumGPU: 99}
	arms, err := bppPlanArms("goinfer,ollama,llamacpp,mlx", "metal")
	if err != nil {
		t.Fatal(err)
	}
	results := map[string]bpCellResult{}
	for _, arm := range arms {
		res := bppRunArm(cfg, &bpActiveProc{}, arm, o, "m", 512, bpFakeEntry)
		if res.Err != "" {
			t.Fatalf("%s: %s", arm.Engine, res.Err)
		}
		results[arm.Engine] = res
	}
	starts, bodies := bpFakeRequests(t, log)

	var wantPrompts []string
	for _, b := range bodies["goinfer"] {
		wantPrompts = append(wantPrompts, bpFakePrompt(b))
	}
	if len(wantPrompts) != 1+o.N || !strings.HasPrefix(wantPrompts[1], "Session 0000. one two") {
		t.Fatalf("goinfer was sent %q, want a warm-up and %d timed prompts, each opening with its own prefix", wantPrompts, o.N)
	}
	if distinct := slices.Compact(slices.Sorted(slices.Values(wantPrompts))); len(distinct) != len(wantPrompts) {
		t.Errorf("two requests shared a prompt: %q", wantPrompts)
	}
	for _, engine := range []string{"ollama", "llamacpp", "mlx"} {
		var got []string
		for _, b := range bodies[engine] {
			got = append(got, bpFakePrompt(b))
		}
		if !slices.Equal(got, wantPrompts) {
			t.Errorf("%s prompts = %q, want goinfer's %q", engine, got, wantPrompts)
		}
	}
	for engine, bs := range bodies {
		for _, b := range bs {
			fields, budget := b, b["max_tokens"]
			if engine == "ollama" {
				fields, _ = b["options"].(map[string]any)
				budget = fields["num_predict"]
				if fields["num_ctx"] != 4096.0 || fields["num_gpu"] != 99.0 {
					t.Errorf("ollama num_ctx = %v, num_gpu = %v; want 4096, and every layer offloaded on a GPU cell", fields["num_ctx"], fields["num_gpu"])
				}
			} else if so, _ := b["stream_options"].(map[string]any); so["include_usage"] != true {
				t.Errorf("%s request does not ask for usage, so its prompt tokens would go unreported: %v", engine, b["stream_options"])
			}
			if fields["seed"] != 1.0 || fields["temperature"] != 0.0 || budget != 1.0 {
				t.Errorf("%s request: seed %v temperature %v budget %v, want 1, 0 and 1", engine, fields["seed"], fields["temperature"], budget)
			}
		}
	}
	if argv := bpFakeArgv(starts["goinfer"]); bpFakeArg(argv, "-ctx") != "4096" || !slices.Contains(argv, "-require-backend") {
		t.Errorf("goinfer argv = %v, want -ctx 4096 and -require-backend", argv)
	}
	if argv := bpFakeArgv(starts["llamacpp"]); bpFakeArg(argv, "--ctx-size") != "4096" || bpFakeArg(argv, "-ngl") != "99" {
		t.Errorf("llama.cpp argv = %v, want --ctx-size 4096 and -ngl 99", argv)
	}

	for engine, res := range results {
		if len(res.Rates) != o.N {
			t.Errorf("%s: %d timed requests, want %d", engine, len(res.Rates), o.N)
		}
		if gate, _ := res.Counts["token_gate"].(map[string]any); gate["verdict"] != "ok" {
			t.Errorf("%s token gate = %v, want ok", engine, gate)
		}
		mem, _ := res.Counts["mem"].(map[string]any)
		peak, _ := mem["host_peak_mib"].(float64)
		runs, _ := mem["host_peak_mib_runs"].([]any)
		procs, _ := mem["host_procs"].([]map[string]any)
		wantProcs := 1
		if engine == "ollama" {
			wantProcs = 2
		}
		if peak <= 0 || len(runs) != o.N || len(procs) < wantProcs {
			t.Errorf("%s mem: peak %v MiB, %d run readings, %d processes; want a peak, %d readings and at least %d processes (%v)", engine, peak, len(runs), len(procs), o.N, wantProcs, mem)
		}
	}
	if dp := results["goinfer"].Counts["decode_path"]; dp != "metal-resident (int4)" {
		t.Errorf("goinfer decode path = %v", dp)
	}
	if si, _ := results["llamacpp"].Counts["system_info"].(string); !strings.Contains(si, "FAKE = 1") {
		t.Errorf("llama.cpp system_info = %q, want the server's own line", si)
	}
}

// TestBenchPeerPrefill_tokenGate covers the first-token token gate: its verdicts on reported counts, and a server that
// under-reports the prompt or streams no text.
func TestBenchPeerPrefill_tokenGate(t *testing.T) {
	p := func(n int) *int { return &n }
	for _, c := range []struct {
		name    string
		tokens  []*int
		firsts  int
		verdict string
	}{
		{"every request at the calibrated count", []*int{p(520), p(512), p(530)}, 3, "ok"},
		{"one request under it", []*int{p(520), p(400), p(530)}, 3, "short"},
		{"one request under half", []*int{p(520), p(200), p(530)}, 3, "void"},
		{"a count unreported", []*int{p(520), nil, p(530)}, 3, "void"},
		{"a request without a first token", []*int{p(520), p(520), p(520)}, 2, "void"},
	} {
		if got := bppTokenGate(c.tokens, c.firsts, 3, 512)["verdict"]; got != c.verdict {
			t.Errorf("%s: verdict %v, want %s", c.name, got, c.verdict)
		}
	}

	o := bppOpts{Backend: "cpu", N: 2, NGen: 1}
	cfg := bpFakeConfig(t, "")
	cfg.Llamacpp = bpFakeBin(t, t.TempDir(), "llama-server", "llamacpp", "", "BP_FAKE_PROMPT_TOKENS=3")
	res := bppRunArm(cfg, &bpActiveProc{}, bppArm{Engine: "llamacpp"}, o, "m", 512, bpFakeEntry)
	if gate, _ := res.Counts["token_gate"].(map[string]any); res.Err != "" || gate["verdict"] != "void" || gate["min"] != 3 {
		t.Errorf("a server reporting 3 of 12 prompt tokens: err %q gate %v, want a void gate with min 3", res.Err, gate)
	}
	cfg = bpFakeConfig(t, "")
	cfg.Llamacpp = bpFakeBin(t, t.TempDir(), "llama-server", "llamacpp", "", "BP_FAKE_NO_TEXT=1")
	res = bppRunArm(cfg, &bpActiveProc{}, bppArm{Engine: "llamacpp"}, o, "m", 512, bpFakeEntry)
	if gate, _ := res.Counts["token_gate"].(map[string]any); len(res.Rates) != 0 || gate["verdict"] != "void" {
		t.Errorf("a server generating nothing: %d timings, gate %v; want none and a void gate", len(res.Rates), gate)
	}
	rec, _ := bppArmRecord(cfg, bppArm{Engine: "llamacpp"}, o, []string{"goinfer", "llamacpp"}, "m", bpFakeEntry, bpStartCleanResult{Cell: res}, nil, time.Second)
	if rec["error"] != "no timings" || rec["quant_class"] != "4-bit" || rec["checkpoint"] != cfg.Models["m"][0] || rec["checkpoint_bytes"] == nil {
		t.Errorf("record of an arm without timings: error %v quant_class %v checkpoint %v (%v bytes); want the error, the class and the file the arm loaded",
			rec["error"], rec["quant_class"], rec["checkpoint"], rec["checkpoint_bytes"])
	}
}

// TestBenchPeerPrefill_reasoningIsAFirstToken: a server that streams its first text in the reasoning field is timed at
// that text, on the OpenAI-style route and on Ollama's.
func TestBenchPeerPrefill_reasoningIsAFirstToken(t *testing.T) {
	o := bppOpts{Backend: "cpu", N: 2, NGen: 1}
	cfg := bpFakeConfig(t, "")
	dir := t.TempDir()
	cfg.Llamacpp = bpFakeBin(t, dir, "llama-server", "llamacpp", "", "BP_FAKE_REASONING=1")
	cfg.Ollama = bpFakeBin(t, dir, "ollama", "ollama", "", "BP_FAKE_REASONING=1")
	for _, engine := range []string{"llamacpp", "ollama"} {
		res := bppRunArm(cfg, &bpActiveProc{}, bppArm{Engine: engine}, o, "m", 512, bpFakeEntry)
		if gate, _ := res.Counts["token_gate"].(map[string]any); res.Err != "" || len(res.Rates) != o.N || gate["verdict"] != "ok" {
			t.Errorf("%s streaming reasoning text: err %q, %d timings, gate %v; want %d timings and an ok gate", engine, res.Err, len(res.Rates), gate, o.N)
		}
	}
}

// TestBenchPeerPrefill_aCountedTokenIsAFirstToken: a server whose first token streams no text but whose final chunk
// counts it as generated (Gemma 4 through Ollama's gemma4 parser and llama.cpp's reasoning parser) is timed at that
// chunk, and the record says how many requests were timed that way.
func TestBenchPeerPrefill_aCountedTokenIsAFirstToken(t *testing.T) {
	o := bppOpts{Backend: "cpu", N: 2, NGen: 1}
	cfg := bpFakeConfig(t, "")
	dir := t.TempDir()
	cfg.Llamacpp = bpFakeBin(t, dir, "llama-server", "llamacpp", "", "BP_FAKE_HIDDEN_FIRST=1")
	cfg.Ollama = bpFakeBin(t, dir, "ollama", "ollama", "", "BP_FAKE_HIDDEN_FIRST=1")
	for _, engine := range []string{"llamacpp", "ollama"} {
		res := bppRunArm(cfg, &bpActiveProc{}, bppArm{Engine: engine}, o, "m", 512, bpFakeEntry)
		gate, _ := res.Counts["token_gate"].(map[string]any)
		if res.Err != "" || len(res.Rates) != o.N || gate["verdict"] != "ok" || res.Counts["first_token_by_count"] != o.N {
			t.Errorf("%s counting a token it streamed no text for: err %q, %d timings, gate %v, by count %v; want %d timings, an ok gate and %d by count",
				engine, res.Err, len(res.Rates), gate, res.Counts["first_token_by_count"], o.N, o.N)
		}
	}
}

// TestBenchPeerPrefill_ollamaNumGPU: a CPU cell sends Ollama num_gpu 0 whatever the session's setting, and a GPU cell
// whose session sets none sends none.
func TestBenchPeerPrefill_ollamaNumGPU(t *testing.T) {
	for _, c := range []struct {
		backend string
		numGPU  int
		want    any
	}{{"cpu", 99, 0.0}, {"metal", 0, nil}} {
		log := filepath.Join(t.TempDir(), "fake.jsonl")
		cfg := bpFakeConfig(t, log)
		o := bppOpts{Backend: c.backend, N: 1, NGen: 1, OllamaNumGPU: c.numGPU}
		res := bppRunArm(cfg, &bpActiveProc{}, bppArm{Engine: "ollama"}, o, "m", 512, bpFakeEntry)
		if res.Err != "" {
			t.Fatalf("%s: %s", c.backend, res.Err)
		}
		_, bodies := bpFakeRequests(t, log)
		for _, b := range bodies["ollama"] {
			if got := b["options"].(map[string]any)["num_gpu"]; got != c.want {
				t.Errorf("%s cell, session num_gpu %d: request num_gpu = %v, want %v", c.backend, c.numGPU, got, c.want)
			}
		}
		rec, _ := bppArmRecord(cfg, bppArm{Engine: "ollama"}, o, []string{"goinfer", "ollama"}, "m", bpFakeEntry, bpStartCleanResult{Cell: res}, nil, time.Second)
		if got := rec["sent"].(map[string]any)["num_gpu"]; (c.backend == "cpu") != (got == nil) && c.numGPU != 0 {
			t.Errorf("%s cell: the record's sent fields carry num_gpu %v", c.backend, got)
		}
	}
}

// TestBenchPeerPrefill_refusesAnUnidentifiedEngine: a session whose record cannot name an engine's version or build is
// refused before any server starts; allowing the gaps lists them in the record; and engines that say who they are leave
// none.
func TestBenchPeerPrefill_refusesAnUnidentifiedEngine(t *testing.T) {
	log := filepath.Join(t.TempDir(), "fake.jsonl")
	cfg := bpFakeConfig(t, log)
	cfg.PromptsPath = filepath.Join(t.TempDir(), "prompts.json")
	b, _ := json.Marshal(map[string]bpPromptEntry{"m:512": bpFakeEntry})
	if err := os.WriteFile(cfg.PromptsPath, b, 0o644); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(t.TempDir(), "out.json")
	arms, _ := bppPlanArms("goinfer,llamacpp", "cpu")
	rc, err := bppRun(cfg, &bpActiveProc{}, arms, bppOpts{Backend: "cpu", N: 1, NGen: 1}, []string{"m"}, []int{512}, out, 0.8, false)
	if rc != 1 || err == nil || !strings.Contains(err.Error(), "llamacpp: no build_flags") || !strings.Contains(err.Error(), "goinfer (cpu): no version") {
		t.Fatalf("a session with unidentified engines: rc %d, err %v; want rc 1 naming llama.cpp's build flags and goinfer's version", rc, err)
	}
	if _, statErr := os.Stat(log); statErr == nil {
		t.Error("the refused session started a server")
	}
	if _, statErr := os.Stat(out); statErr == nil {
		t.Error("the refused session wrote a result file")
	}

	engines := []string{"goinfer", "ollama", "llamacpp"}
	prov := bpProvenance(cfg, t.TempDir())
	cfg.AllowNoIdentity = true
	if err := bpRequireIdentity(cfg, prov, engines, []string{"cpu"}); err != nil {
		t.Errorf("the gaps allowed: %v", err)
	}
	if gaps, _ := prov["identity_gaps"].([]string); !slices.Contains(gaps, "llamacpp: no build_flags") || slices.ContainsFunc(gaps, func(g string) bool { return strings.HasPrefix(g, "ollama") }) {
		t.Errorf("identity_gaps = %v; want llama.cpp's build flags listed and nothing for Ollama, which gave a version and a hash", gaps)
	}

	named := bpFakeConfig(t, "", "BP_FAKE_VERSION=goinfer v0.0.0-test")
	cache := filepath.Join(t.TempDir(), "CMakeCache.txt")
	if err := os.WriteFile(cache, []byte("CMAKE_BUILD_TYPE:STRING=Release\nGGML_CUDA:BOOL=ON\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	named.LlamacppCMakeCache = cache
	if gaps := bpIdentityGaps(bpProvenance(named, t.TempDir()), engines, []string{"cpu"}); len(gaps) != 0 {
		t.Errorf("engines that give a version, a hash and build options: gaps %v, want none", gaps)
	}
}

// TestBenchPeerPrefill_decodePathGate: a GPU first-token cell whose goinfer server decodes on the CPU is refused, and
// the exact-prefill arm, which is not held to the backend, is not.
func TestBenchPeerPrefill_decodePathGate(t *testing.T) {
	o := bppOpts{Backend: "cuda", N: 1, NGen: 1}
	cfg := bpFakeConfig(t, "", "BP_FAKE_DECODE_PATH=cpu (int4): the GPU could not hold the model")
	res := bppRunArm(cfg, &bpActiveProc{}, bppArm{Engine: "goinfer"}, o, "m", 512, bpFakeEntry)
	if !strings.Contains(res.Err, "decode path is the CPU's") || len(res.Rates) != 0 {
		t.Errorf("goinfer on the CPU in a cuda cell: err %q, %d timings; want the decode-path refusal and none", res.Err, len(res.Rates))
	}
	log := filepath.Join(t.TempDir(), "fake.jsonl")
	cfg = bpFakeConfig(t, log, "BP_FAKE_DECODE_PATH=cpu (int4)")
	exact, _ := bppPlanArms("goinfer_exact", "cuda")
	res = bppRunArm(cfg, &bpActiveProc{}, exact[0], o, "m", 512, bpFakeEntry)
	if res.Err != "" || len(res.Rates) != 1 || res.Counts["decode_path"] != "cpu (int4)" {
		t.Errorf("goinfer_exact: err %q, %d timings, decode path %v; want it timed with its path recorded", res.Err, len(res.Rates), res.Counts["decode_path"])
	}
	starts, _ := bpFakeRequests(t, log)
	if argv := bpFakeArgv(starts["goinfer"]); !slices.Contains(argv, "--exact-prefill") || slices.Contains(argv, "-require-backend") {
		t.Errorf("goinfer_exact argv = %v, want --exact-prefill and no -require-backend", argv)
	}
}

// TestBenchPeerPrefill_refusesMismatchedQuantClasses: a first-token session whose llama.cpp checkpoint is 8-bit beside
// goinfer's 4-bit is refused before any server starts, and one naming ollama_old without its binary is refused too.
func TestBenchPeerPrefill_refusesMismatchedQuantClasses(t *testing.T) {
	log := filepath.Join(t.TempDir(), "fake.jsonl")
	cfg := bpFakeConfig(t, log)
	writeMinimalGGUF(t, cfg.Models["m"][0], 7)
	cfg.PromptsPath = filepath.Join(t.TempDir(), "prompts.json")
	b, _ := json.Marshal(map[string]bpPromptEntry{"m:512": bpFakeEntry})
	if err := os.WriteFile(cfg.PromptsPath, b, 0o644); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(t.TempDir(), "out.json")
	arms, _ := bppPlanArms("goinfer,llamacpp", "cpu")
	rc, err := bppRun(cfg, &bpActiveProc{}, arms, bppOpts{Backend: "cpu", N: 1, NGen: 1}, []string{"m"}, []int{512}, out, 0.8, false)
	if rc != 1 || err == nil || !strings.Contains(err.Error(), "the arms do not share a quant class") {
		t.Errorf("mismatched quant classes: rc %d, err %v; want rc 1 from the quant-class refusal", rc, err)
	}
	arms, _ = bppPlanArms("goinfer,ollama_old", "cpu")
	rc, err = bppRun(cfg, &bpActiveProc{}, arms, bppOpts{Backend: "cpu", N: 1, NGen: 1}, []string{"m"}, []int{512}, out, 0.8, false)
	if rc != 1 || err == nil || !strings.Contains(err.Error(), "no second Ollama binary is configured") {
		t.Errorf("ollama_old without a binary: rc %d, err %v; want rc 1 from the missing-binary refusal", rc, err)
	}
	if _, err := os.Stat(log); err == nil {
		t.Error("a refused session started a server")
	}
	if _, err := os.Stat(out); err == nil {
		t.Error("a refused session wrote a result file")
	}
	if _, err := bppPlanArms("goinfer,vllm", "cpu"); err == nil {
		t.Error("an unknown engine was accepted")
	}
	if arms, _ := bppPlanArms("", "metal"); !slices.Equal(bppArmNames(arms), []string{"goinfer_exact", "goinfer", "ollama"}) {
		t.Errorf("default arms on metal = %v", bppArmNames(arms))
	}
}

// TestBenchPeer_refusesArgumentsAfterTheOutputPath: Go's flag parsing stops at the output path, so a flag written after
// it would be dropped without a word; both modes refuse the command line instead.
func TestBenchPeer_refusesArgumentsAfterTheOutputPath(t *testing.T) {
	out := filepath.Join(t.TempDir(), "out.json")
	if rc := runBenchPeerPrefill([]string{"-backend", "cpu", out, "-ngen", "4"}); rc != 2 {
		t.Errorf("bench-peer-prefill with a flag after the output path: rc %d, want 2", rc)
	}
	if rc := runBenchPeer([]string{out, "-ollama-old-bin", "/nonexistent"}); rc != 2 {
		t.Errorf("bench-peer with a flag after the output path: rc %d, want 2", rc)
	}
	if _, err := os.Stat(out); err == nil {
		t.Error("a refused command line wrote a result file")
	}
}

// TestBenchPeer_twoOllamaVersionsInOneSession runs a decode cell on the current Ollama and on a second one beside it:
// each is its own binary on its own model store, and the provenance records each one's version and hash.
func TestBenchPeer_twoOllamaVersionsInOneSession(t *testing.T) {
	t.Setenv("BENCH_RUNS", "2")
	log := filepath.Join(t.TempDir(), "fake.jsonl")
	cfg := bpFakeConfig(t, log)
	oldDir := t.TempDir()
	flags := bpRegisterFlags(flag.NewFlagSet("bench-peer", flag.ContinueOnError))
	*flags.ollamaOld = bpFakeBin(t, oldDir, "ollama", "ollama", log, "BP_FAKE_VERSION=ollama version is 0.32.5")
	*flags.ollamaOldModels = filepath.Join(oldDir, "store-old")
	flags.apply(cfg)
	prompts := map[string]bpPromptEntry{"m:128": bpFakeEntry}

	for _, engine := range []string{"ollama", "ollama_old"} {
		res := bpRunCell(cfg, prompts, &bpActiveProc{}, engine, "m", 128, "greedy", "cpu")
		if res.Err != "" || len(res.Rates) != 2 {
			t.Fatalf("%s: err %q, %d runs; want 2", engine, res.Err, len(res.Rates))
		}
		mem, _ := res.Counts["mem"].(map[string]any)
		runs, _ := mem["host_peak_mib_runs"].([]any)
		procs, _ := mem["host_procs"].([]map[string]any)
		if peak, _ := mem["host_peak_mib"].(float64); peak <= 0 || len(runs) != 2 || len(procs) != 2 {
			t.Errorf("%s mem = %v, want a peak over the server and its runner, with a reading for each of 2 runs", engine, mem)
		}
		starts, _ := bpFakeRequests(t, log)
		want := map[string]string{"ollama": cfg.OllamaModels, "ollama_old": cfg.OllamaOldModels}[engine]
		if got := starts["ollama"]["ollama_models"]; got != want {
			t.Errorf("%s served from store %v, want %s", engine, got, want)
		}
		wantVersion := map[string]string{"ollama": "0.40.22", "ollama_old": "0.32.5"}[engine]
		if v, _ := starts["ollama"]["version"].(string); !strings.Contains(v, wantVersion) {
			t.Errorf("%s ran the binary of version %q, want %s", engine, v, wantVersion)
		}
	}

	prov := bpProvenance(cfg, t.TempDir())
	cur, _ := prov["peer"].(map[string]any)
	old, _ := prov["peer_old"].(map[string]any)
	if cur["version"] != "0.40.22" || old["version"] != "0.32.5" || cur["sha256"] == nil || cur["sha256"] == old["sha256"] || old["ollama_models"] != cfg.OllamaOldModels {
		t.Errorf("provenance peer = %v, peer_old = %v; want versions 0.40.22 and 0.32.5 with distinct hashes", cur, old)
	}
	if engines, err := bpPlanEngines("goinfer,ollama,ollama_old"); err != nil || !slices.Contains(engines, "ollama_old") {
		t.Errorf("bpPlanEngines with ollama_old = %v, %v", engines, err)
	}
	if label, class := bpPeerQuant("ollama_old", "m", cfg); label != "" || !strings.Contains(class, "no manifest") {
		t.Errorf("ollama_old quant from an empty store = %q, %q; want its own store read and no manifest found", label, class)
	}
}
