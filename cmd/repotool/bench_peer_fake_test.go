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

// bpFakeEngine serves the chat endpoint of the engine kind names. BP_FAKE_PROMPT_TOKENS overrides the prompt-token count
// it reports (the prompt's word count otherwise), BP_FAKE_NO_TEXT makes it stream no text, BP_FAKE_DECODE_PATH is the
// decode path a goinfer fake logs, and BP_FAKE_VERSION is what --version prints.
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
	noText := os.Getenv("BP_FAKE_NO_TEXT") != ""
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) { fmt.Fprint(w, `{"status":"ok"}`) })
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		body := read(r)
		n, _ := body["max_tokens"].(float64)
		emit(w, "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n")
		for range int(n) {
			if !noText {
				emit(w, "data: {\"choices\":[{\"delta\":{\"content\":\"tok \"}}]}\n\n")
			}
		}
		emit(w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d}}\n\ndata: [DONE]\n\n", promptTokens(body), int(n))
	})
	mux.HandleFunc("/api/chat", func(w http.ResponseWriter, r *http.Request) {
		body := read(r)
		opts, _ := body["options"].(map[string]any)
		n, _ := opts["num_predict"].(float64)
		for range int(n) {
			if !noText {
				emit(w, "{\"message\":{\"content\":\"tok \"},\"done\":false}\n")
			}
		}
		emit(w, "{\"done\":true,\"eval_count\":%d,\"prompt_eval_count\":%d,\"eval_duration\":1000}\n", int(n), promptTokens(body))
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
// moves and the real per-process memory reader of the machine the test runs on.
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
		Probes: bpProbes{Swap: func() *bpSwapWatch {
			return newBPSwapWatch(func() *float64 { return &zero }, func() (*float64, *float64) { return &zero, &zero }, map[string]string{})
		}},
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
	o := bppOpts{Backend: "metal", N: 3, NGen: 1}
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
				if fields["num_ctx"] != 4096.0 {
					t.Errorf("ollama num_ctx = %v, want 4096", fields["num_ctx"])
				}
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
		t.Errorf("a server streaming no text: %d timings, gate %v; want none and a void gate", len(res.Rates), gate)
	}
	rec, _ := bppArmRecord(cfg, bppArm{Engine: "llamacpp"}, o, []string{"goinfer", "llamacpp"}, "m", bpFakeEntry, bpStartCleanResult{Cell: res}, nil, time.Second)
	if rec["error"] != "no timings" || rec["quant_class"] != "4-bit" {
		t.Errorf("record of an arm without timings: error %v quant_class %v", rec["error"], rec["quant_class"])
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
	if rc := bppRun(cfg, &bpActiveProc{}, arms, bppOpts{Backend: "cpu", N: 1, NGen: 1}, []string{"m"}, []int{512}, out, 0.8, false); rc != 1 {
		t.Errorf("mismatched quant classes: rc %d, want 1", rc)
	}
	arms, _ = bppPlanArms("goinfer,ollama_old", "cpu")
	if rc := bppRun(cfg, &bpActiveProc{}, arms, bppOpts{Backend: "cpu", N: 1, NGen: 1}, []string{"m"}, []int{512}, out, 0.8, false); rc != 1 {
		t.Errorf("ollama_old without a binary: rc %d, want 1", rc)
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
