package main

import (
	"cmp"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	bpGPort     = 8099
	bpOPort     = 11499
	bpLPort     = 8098
	bpMPort     = 8097
	bpEmbedPort = 8096

	bpDefaultNComp = 8
	bpDefaultNRuns = 2

	bpTokenGateFraction = 0.5
	bpTokenGateFloor    = 10
)

var bpArchiveRoots = []string{"/srv/models", "/Volumes/"}

var bpMoeModels = map[string]bool{
	"M35": true, "M26": true, "G20": true, "G26Q": true, "qmoe": true, "dsv2lite": true,
}

var bpGoinferQuantClass = map[string]string{
	"int4": "4-bit", "int4mix": "4-bit", "q4k": "4-bit",
	"int8": "8-bit", "int8int8": "8-bit",
	"f16": "16-bit", "bf16": "16-bit", "f32": "32-bit",
}

type bpGGUFType struct {
	Label string
	Class string
}

var bpGGUFFileTypes = map[uint32]bpGGUFType{
	0: {"F32", "32-bit"}, 1: {"F16", "16-bit"}, 2: {"Q4_0", "4-bit"}, 3: {"Q4_1", "4-bit"},
	7: {"Q8_0", "8-bit"}, 8: {"Q5_0", "5-bit"}, 9: {"Q5_1", "5-bit"}, 10: {"Q2_K", "2-bit"},
	11: {"Q3_K_S", "3-bit"}, 12: {"Q3_K_M", "3-bit"}, 13: {"Q3_K_L", "3-bit"},
	14: {"Q4_K_S", "4-bit"}, 15: {"Q4_K_M", "4-bit"}, 16: {"Q5_K_S", "5-bit"},
	17: {"Q5_K_M", "5-bit"}, 18: {"Q6_K", "6-bit"}, 32: {"BF16", "16-bit"}, 38: {"MXFP4", "4-bit"},
}

type bpSamplingCfg struct {
	Goinfer  map[string]any
	Ollama   map[string]any
	Llamacpp map[string]any
	Mlx      map[string]any
	Unseeded bool
	Note     string
}

func bpBuildConfigs() map[string]bpSamplingCfg {
	mk := func(params map[string]any, note string, unseeded bool) bpSamplingCfg {
		cp := func() map[string]any {
			m := make(map[string]any, len(params))
			for k, v := range params {
				m[k] = v
			}
			return m
		}
		return bpSamplingCfg{
			Goinfer: cp(), Ollama: cp(), Llamacpp: cp(), Mlx: cp(),
			Unseeded: unseeded, Note: note,
		}
	}
	return map[string]bpSamplingCfg{
		"greedy": mk(
			map[string]any{"temperature": 0.0, "seed": 1},
			"temperature=0 both sides (deterministic)", false),
		"temp0.8_topp0.95": mk(
			map[string]any{"temperature": 0.8, "top_p": 0.95, "top_k": 0, "seed": 1},
			"temperature=0.8, top_p=0.95, no top_k, both sides", false),
		"temp1.0_notrunc": mk(
			map[string]any{"temperature": 1.0, "top_p": 1.0, "top_k": 0, "seed": 1},
			"temperature=1.0, no truncation, both sides", false),
		"temp0.2_notrunc": mk(
			map[string]any{"temperature": 0.2, "top_p": 1.0, "top_k": 0, "seed": 1},
			"temperature=0.2, no truncation, both sides", false),
		"temp0.4_notrunc": mk(
			map[string]any{"temperature": 0.4, "top_p": 1.0, "top_k": 0, "seed": 1},
			"temperature=0.4, no truncation, both sides", false),
		"temp0.6_notrunc": mk(
			map[string]any{"temperature": 0.6, "top_p": 1.0, "top_k": 0, "seed": 1},
			"temperature=0.6, no truncation, both sides", false),
		"temp0.8_notrunc": mk(
			map[string]any{"temperature": 0.8, "top_p": 1.0, "top_k": 0, "seed": 1},
			"temperature=0.8, no truncation, both sides", false),
		"temp0.8_topk40": mk(
			map[string]any{"temperature": 0.8, "top_p": 1.0, "top_k": 40, "seed": 1},
			"temperature=0.8, top_k=40 both sides", false),
		"temp0.8_topk40_topp0.9": mk(
			map[string]any{"temperature": 0.8, "top_p": 0.9, "top_k": 40, "seed": 1},
			"temperature=0.8, top_k=40, top_p=0.9 every arm (the shared truncated preset)", false),
		"temp1.0_topk40_topp0.9": mk(
			map[string]any{"temperature": 1.0, "top_p": 0.9, "top_k": 40, "seed": 1},
			"temperature=1.0, top_k=40, top_p=0.9, all arms", false),
		"own_defaults": mk(
			map[string]any{"seed": 1},
			"UNMATCHED — no sampling params sent but the shared seed; each side uses its own defaults", false),
		"temp0.8_topk40_topp0.9_unseeded": mk(
			map[string]any{"temperature": 0.8, "top_p": 0.9, "top_k": 40},
			"DIAGNOSTIC — the shared preset with no seed on any arm (mlx_lm.server's batch path)", true),
	}
}

var bpConfigs = bpBuildConfigs()

type bpConfig struct {
	Goinfer             string
	Ollama              string
	OllamaModels        string
	Llamacpp            string
	MlxBin              string
	MlxModels           map[string]string
	Models              map[string][2]string
	GoinferMoePath      map[string]string
	Serve               map[string]string
	ServeOld            map[string]string
	DeepCtx             int
	CtxPin              int
	StreamWeightsModels map[string]bool
	QuantOverride       map[string]string
	LoadTimeoutS        int
	IdleGate            string
	LoadCap             float64 // the start void's 1-minute load cap; 0 means half the logical CPUs
	BusyCap             float64
	BusyWindowS         float64
	NGen                int
	NComp               int
	ContinueOnVoid      bool
	EmbedModelPath      string
	EmbedOllamaTag      string
	VisionImagePath     string
	VisionModelPath     string
	VisionOllamaTag     string
	AllowUnmatched      bool
	ExtraGoinferArgs    []string
	ExtraGoinferOldArgs []string
	ServeLogDir         string
	PromptsPath         string
	FitNeed             map[string]int
	OllamaOld           string
	OllamaOldModels     string
	LlamacppCMakeCache  string
	AllowNoIdentity     bool
	Ports               bpPorts
	StopSettle          time.Duration
	Probes              bpProbes
	FreeMemOverrideUsed bool
	LoadSkipSaid        bool
	MemSkipSaid         bool
	EndMemSkipSaid      bool
}

// bpPorts is where each engine's server listens. A zero field takes the harness's fixed port.
type bpPorts struct {
	Goinfer, Ollama, Llamacpp, Mlx int
}

func (c *bpConfig) ports() bpPorts {
	return bpPorts{Goinfer: cmp.Or(c.Ports.Goinfer, bpGPort), Ollama: cmp.Or(c.Ports.Ollama, bpOPort),
		Llamacpp: cmp.Or(c.Ports.Llamacpp, bpLPort), Mlx: cmp.Or(c.Ports.Mlx, bpMPort)}
}

// bpProbes are the machine readings a session and its cells take. A nil field reads the machine the harness runs on.
type bpProbes struct {
	Swap    func() *bpSwapWatch
	Mem     func(backend string) bpMemSource
	Machine func() map[string]any
	GPUApps func() []string // the compute processes holding the GPU, one entry each
}

// bpSwapScope is the one scope a cell's swap verdict has: the measured server's own swap. -swap-scope and BENCH_SWAP_SCOPE
// still take it, so a recorded command runs as written.
const bpSwapScope = "process"

func bpCheckSwapScope(name, v string) error {
	switch v {
	case bpSwapScope:
		return nil
	case "system":
		return fmt.Errorf("%s: system swap never voids a cell, on any machine; only the measured server's own swap does (docs/measurements/noise-registry.md §8). Use process, the default", name)
	}
	return fmt.Errorf("%s: %q is not process", name, v)
}

func (c *bpConfig) swapWatch() *bpSwapWatch {
	if c.Probes.Swap != nil {
		return c.Probes.Swap()
	}
	return newBPSwapWatch(nil, nil, nil)
}

func (c *bpConfig) memSource(backend string) bpMemSource {
	if c.Probes.Mem != nil {
		return c.Probes.Mem(backend)
	}
	return bpHostMemSource(backend)
}

func (c *bpConfig) gpuComputeApps() []string {
	if c.Probes.GPUApps != nil {
		return c.Probes.GPUApps()
	}
	return bpGPUComputeApps()
}

// bpFlags are the settings both peer harnesses take as flags rather than from the environment.
type bpFlags struct {
	ollamaOld, ollamaOldModels, llamacppCMakeCache *string
	allowNoIdentity                                *bool
	mlxModels                                      bpKeyValues
}

// bpKeyValues collects a repeated key=value flag.
type bpKeyValues map[string]string

func (m bpKeyValues) String() string { return fmt.Sprint(map[string]string(m)) }

func (m bpKeyValues) Set(v string) error {
	k, val, ok := strings.Cut(v, "=")
	if !ok || strings.TrimSpace(k) == "" || strings.TrimSpace(val) == "" {
		return fmt.Errorf("want key=value, got %q", v)
	}
	m[strings.TrimSpace(k)] = strings.TrimSpace(val)
	return nil
}

func bpRegisterFlags(fs *flag.FlagSet) *bpFlags {
	f := &bpFlags{mlxModels: bpKeyValues{}}
	f.ollamaOld = fs.String("ollama-old-bin", "", "a second Ollama binary, run as the engine ollama_old beside the one OLLAMA_BIN names")
	f.ollamaOldModels = fs.String("ollama-old-models", "", "ollama_old's model store (default: OLLAMA_MODELS)")
	f.llamacppCMakeCache = fs.String("llamacpp-cmake-cache", "", "the CMakeCache.txt of the llama.cpp build, for its recorded build flags (default: beside the binary or one directory up)")
	f.allowNoIdentity = fs.Bool("allow-missing-identity", false, "run although an engine's version, build or binary hash could not be read (a smoke cell; never a timed run)")
	fs.Var(f.mlxModels, "mlx-model", "model=path of an MLX checkpoint for the mlx engine; repeat for each model")
	return f
}

func (f *bpFlags) apply(cfg *bpConfig) {
	cfg.OllamaOld = bpExpandHome(*f.ollamaOld)
	cfg.OllamaOldModels = cmp.Or(bpExpandHome(*f.ollamaOldModels), cfg.OllamaModels)
	cfg.LlamacppCMakeCache = bpExpandHome(*f.llamacppCMakeCache)
	cfg.AllowNoIdentity = *f.allowNoIdentity
	for k, v := range f.mlxModels {
		cfg.MlxModels[k] = bpExpandHome(v)
	}
}

func bpExpandHome(p string) string {
	if !strings.HasPrefix(p, "~") {
		return p
	}
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return p
	}
	if p == "~" {
		return home
	}
	if strings.HasPrefix(p, "~/") {
		return filepath.Join(home, p[2:])
	}
	return p
}

func bpEnvOr(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

func bpEnvInt(key string, def int) int {
	v := strings.TrimSpace(os.Getenv(key))
	if v == "" {
		return def
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return def
	}
	return n
}

func bpEnvFloat(key string, def float64) float64 {
	v := strings.TrimSpace(os.Getenv(key))
	if v == "" {
		return def
	}
	f, err := strconv.ParseFloat(v, 64)
	if err != nil {
		return def
	}
	return f
}

func bpSplitShell(s string) []string {
	var out []string
	var cur strings.Builder
	var quote rune
	esc := false
	for _, r := range s {
		if esc {
			cur.WriteRune(r)
			esc = false
			continue
		}
		if r == '\\' && quote != '\'' {
			esc = true
			continue
		}
		if quote != 0 {
			if r == quote {
				quote = 0
			} else {
				cur.WriteRune(r)
			}
			continue
		}
		if r == '\'' || r == '"' {
			quote = r
			continue
		}
		if r == ' ' || r == '\t' || r == '\n' {
			if cur.Len() > 0 {
				out = append(out, cur.String())
				cur.Reset()
			}
			continue
		}
		cur.WriteRune(r)
	}
	if cur.Len() > 0 {
		out = append(out, cur.String())
	}
	return out
}

func bpDefaultModels() map[string][2]string {
	eh := bpExpandHome
	return map[string][2]string{
		"0.5B":      {eh("~/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"), "q05"},
		"1.5B":      {eh("~/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"), "q15"},
		"E2B":       {eh("~/models/gemma-4-e2b-gguf/gemma-4-E2B_q4_0-it.gguf"), "e2b-none"},
		"7B":        {eh("~/models/qwen2.5-7b-instruct-q4_k_m.gguf"), "q7b"},
		"phi3-mini": {eh("~/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf"), "p3m-local"},
		"gemma3-1b": {eh("~/models/gemma3-1b-q4_k_m.gguf"), "g31b"},
		"gemma3-4b": {eh("~/models/gemma-3-4b-it-gguf/gemma-3-4b-it-Q4_K_M.gguf"), "g34b-none"},
		"gemma2-2b": {eh("~/models/gemma-2-2b-it-Q8_0.gguf"), "g22b-none"},
		"M35":       {eh("~/models/qwen3.6-35b-a3b-q4_k_m.gguf"), "m35q4km"},
		"Q9":        {eh("~/models/Qwen3.5-9B-Q4_K_M.gguf"), "q9-none"},
		"M26":       {eh("~/models/gemma4-26b-q4_k_m.gguf"), "m26q4km"},
		"G20":       {eh("~/models/gpt-oss-20b-MXFP4.gguf"), "g20"},
		"G26Q":      {eh("~/models/gemma4-26b-gguf/gemma-4-26B_q4_0-it.gguf"), "g4-26b"},
		"qmoe":      {eh("~/models/qwen15-moe-a27b"), "qmoe-none"},
		"cr7b":      {eh("~/models/command-r7b"), "cr7b-none"},
		"qvl3":      {eh("~/models/qwen2.5-vl-3b"), "qvl3-none"},
		"dsv2lite":  {eh("~/models/deepseek-v2-lite"), "dsv2l-none"},
	}
}

func bpLoadConfig(outPath string) (*bpConfig, error) {
	eh := bpExpandHome
	root := clFindRepoRoot()
	deepCtx := bpEnvInt("BENCH_DEEP_CTX", 0)
	ctxPin := bpEnvInt("BENCH_CTX", 0)
	if deepCtx != 0 && ctxPin != 0 {
		return nil, fmt.Errorf("BENCH_DEEP_CTX and BENCH_CTX are mutually exclusive: DEEP_CTX is the deep-context anchor protocol (deep gen params, peer flash attention OFF); CTX_PIN only pins the context")
	}
	defaultGate := "load"
	if isDarwin() {
		defaultGate = "instant"
	}
	idleGate := bpEnvOr("BENCH_IDLE_GATE", defaultGate)
	if idleGate != "load" && idleGate != "instant" {
		return nil, fmt.Errorf("BENCH_IDLE_GATE: %q is not load|instant", idleGate)
	}
	if err := bpCheckSwapScope("BENCH_SWAP_SCOPE", bpEnvOr("BENCH_SWAP_SCOPE", bpSwapScope)); err != nil {
		return nil, err
	}
	if bars := vrIgnoredBars(); bars != "" {
		fmt.Fprintln(os.Stderr, "# "+bars)
	}
	swm := map[string]bool{}
	for _, m := range strings.Split(os.Getenv("BENCH_STREAM_WEIGHTS"), ",") {
		if t := strings.TrimSpace(m); t != "" {
			swm[t] = true
		}
	}
	qo := map[string]string{}
	for _, kv := range strings.Split(bpEnvOr("BENCH_QUANT_OVERRIDE", "M35=int4mix,phi3-mini=q4k"), ",") {
		if k, v, ok := strings.Cut(kv, "="); ok {
			qo[strings.TrimSpace(k)] = strings.TrimSpace(v)
		}
	}
	logDir := os.Getenv("BENCH_SERVE_LOG_DIR")
	if logDir == "" {
		if outPath != "" {
			abs, err := filepath.Abs(outPath)
			if err == nil {
				logDir = filepath.Join(filepath.Dir(abs), "serve-logs")
			}
		}
		if logDir == "" {
			logDir = filepath.Join(".", "serve-logs")
		}
	}
	promptsPath := os.Getenv("BENCH_PROMPTS")
	if promptsPath == "" {
		promptsPath = filepath.Join(root, "scripts", "prompts.json")
	}
	return &bpConfig{
		Goinfer:      bpEnvOr("GOINFER_SERVE", "./goinfer-serve"),
		Ollama:       bpEnvOr("OLLAMA_BIN", eh("~/ollama-0325/bin/ollama")),
		OllamaModels: bpEnvOr("OLLAMA_MODELS", eh("~/ollama-0325/models")),
		Llamacpp:     bpEnvOr("LLAMACPP_BIN", "llama-server"),
		MlxBin:       bpEnvOr("MLX_SERVER_BIN", "mlx_lm.server"),
		MlxModels: map[string]string{
			"1.5B": eh(bpEnvOr("MLX_MODEL_1_5B", "~/models/mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit")),
			"7B":   eh(bpEnvOr("MLX_MODEL_7B", "~/models/mlx-community/Qwen2.5-7B-Instruct-4bit")),
			"M35":  eh(bpEnvOr("MLX_MODEL_M35", "~/models/mlx-community/Qwen3.5-35B-A3B-4bit")),
			"M26":  eh(bpEnvOr("MLX_MODEL_M26", "~/models/mlx-community/gemma-4-26b-a4b-it-4bit")),
			"G20":  eh(bpEnvOr("MLX_MODEL_G20", "~/models/mlx-community/gpt-oss-20b-MXFP4-Q4")),
		},
		Models: bpDefaultModels(),
		GoinferMoePath: map[string]string{
			"M35": eh("~/models/qwen3.6-35b-a3b-int4.giw"),
			"M26": eh("~/models/gemma4-26b-int4.giw"),
		},
		Serve: map[string]string{
			"cpu":    bpEnvOr("GOINFER_SERVE_CPU", "/home/francis/bench-v0.15.0/serve-cpu"),
			"cuda":   bpEnvOr("GOINFER_SERVE_CUDA", "/home/francis/bench-v0.15.0/serve-cuda"),
			"webgpu": bpEnvOr("GOINFER_SERVE_WEBGPU", "/home/francis/bench-v0.15.0/serve-webgpu"),
			"metal":  bpEnvOr("GOINFER_SERVE_METAL", "/nonexistent/serve-metal"),
		},
		ServeOld: map[string]string{
			"cpu":    os.Getenv("GOINFER_SERVE_CPU_OLD"),
			"cuda":   os.Getenv("GOINFER_SERVE_CUDA_OLD"),
			"webgpu": os.Getenv("GOINFER_SERVE_WEBGPU_OLD"),
			"metal":  os.Getenv("GOINFER_SERVE_METAL_OLD"),
		},
		DeepCtx:             deepCtx,
		CtxPin:              ctxPin,
		StreamWeightsModels: swm,
		QuantOverride:       qo,
		LoadTimeoutS:        bpEnvInt("BENCH_LOAD_TIMEOUT", 180),
		IdleGate:            idleGate,
		BusyCap:             bpEnvFloat("BENCH_MAX_BUSY", 10),
		BusyWindowS:         bpEnvFloat("BENCH_BUSY_WINDOW_S", 3),
		NGen:                bpEnvInt("BENCH_NGEN", 64),
		NComp:               bpEnvInt("BENCH_NCOMP", 0),
		ContinueOnVoid:      os.Getenv("BENCH_CONTINUE_ON_VOID") == "1",
		EmbedModelPath:      eh(bpEnvOr("GOINFER_EMBED_MODEL", "~/models/coderankembed")),
		EmbedOllamaTag:      bpEnvOr("BENCH_EMBED_OLLAMA_TAG", "nomic-embed-text"),
		VisionImagePath:     filepath.Join(root, "testdata", "gemma3_preprocess_image.png"),
		VisionModelPath:     eh(bpEnvOr("BENCH_VISION_MODEL", "~/models/gemma-3-4b-it")),
		VisionOllamaTag:     bpEnvOr("BENCH_VISION_OLLAMA_TAG", "gemma3:4b"),
		AllowUnmatched:      os.Getenv("BENCH_UNMATCHED") == "1",
		ExtraGoinferArgs:    bpSplitShell(os.Getenv("BENCH_GOINFER_ARGS")),
		ExtraGoinferOldArgs: bpSplitShell(os.Getenv("BENCH_GOINFER_OLD_ARGS")),
		ServeLogDir:         logDir,
		PromptsPath:         promptsPath,
		FitNeed:             map[string]int{},
		StopSettle:          3 * time.Second,
	}, nil
}

func bpGenParams(deepCtx int, ngen int, runsEnv string) (int, int, int) {
	g, c, r := ngen, bpDefaultNComp, bpDefaultNRuns
	if deepCtx != 0 {
		g, c, r = 128, 2, 2
	}
	if v := strings.TrimSpace(runsEnv); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			r = n
		}
	}
	return g, c, r
}

func bpCellCtx(deepCtx, ctxPin int) int {
	if deepCtx != 0 {
		return deepCtx
	}
	if ctxPin != 0 {
		return ctxPin
	}
	return 4096
}

func bpIsSampled(cfg bpSamplingCfg) bool {
	if v, ok := cfg.Goinfer["temperature"]; ok {
		if f, ok := vrNum(v); ok && f > 0 {
			return true
		}
	}
	return false
}

func bpMlxServerPath(payload map[string]any) string {
	if v, ok := payload["seed"]; ok && v != nil {
		return "single-request"
	}
	return "batch"
}

func bpGoinferPayload(prompt string, cfg bpSamplingCfg, ngen int) map[string]any {
	p := map[string]any{
		"model":          "bench",
		"stream":         true,
		"max_tokens":     ngen,
		"stream_options": map[string]any{"include_usage": true},
		"messages":       []map[string]any{{"role": "user", "content": prompt}},
	}
	for k, v := range cfg.Goinfer {
		p[k] = v
	}
	return p
}

func bpOllamaPayload(tag, prompt string, cfg bpSamplingCfg, backend string, ngen, ctx int) map[string]any {
	opts := map[string]any{
		"num_predict": ngen,
		"num_ctx":     ctx,
	}
	if backend == "cpu" {
		opts["num_gpu"] = 0
	}
	for k, v := range cfg.Ollama {
		opts[k] = v
	}
	if bpIsSampled(cfg) {
		opts["min_p"] = 0.0
	}
	return map[string]any{
		"model":    tag,
		"stream":   true,
		"messages": []map[string]any{{"role": "user", "content": prompt}},
		"options":  opts,
	}
}

func bpLlamacppPayload(prompt string, cfg bpSamplingCfg, ngen int) map[string]any {
	p := map[string]any{
		"model":          "bench",
		"stream":         true,
		"max_tokens":     ngen,
		"stream_options": map[string]any{"include_usage": true},
		"messages":       []map[string]any{{"role": "user", "content": prompt}},
	}
	for k, v := range cfg.Llamacpp {
		p[k] = v
	}
	if bpIsSampled(cfg) {
		p["min_p"] = 0.0
	}
	return p
}

func bpMlxPayload(modelID, prompt string, cfg bpSamplingCfg, ngen int) map[string]any {
	p := map[string]any{
		"model":          modelID,
		"stream":         true,
		"max_tokens":     ngen,
		"stream_options": map[string]any{"include_usage": true},
		"messages":       []map[string]any{{"role": "user", "content": prompt}},
	}
	for k, v := range cfg.Mlx {
		p[k] = v
	}
	return p
}

func bpGoinferCmd(serveBin, gpath, backend string, port, ctx int, extra []string) []string {
	cmd := []string{serveBin, "-model", "bench=" + gpath, "-backend", backend, "-addr", fmt.Sprintf("127.0.0.1:%d", port), "-ctx", strconv.Itoa(ctx)}
	return append(cmd, extra...)
}

func bpLlamacppCmd(llamacppBin, path string, port, ctx int, nglArgs []string, deepCtx int) []string {
	cmd := []string{llamacppBin, "--model", path, "--port", strconv.Itoa(port), "--host", "127.0.0.1", "--ctx-size", strconv.Itoa(ctx)}
	cmd = append(cmd, nglArgs...)
	if deepCtx != 0 {
		cmd = append(cmd, "-fa", "off")
	}
	return cmd
}

// ---- Planning & validation --------------------------------------------------------------------

func bpPlanModels(raw string, models map[string][2]string) ([]string, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return []string{"0.5B", "1.5B", "7B"}, nil
	}
	var picked, unknown []string
	for _, m := range strings.Split(raw, ",") {
		if t := strings.TrimSpace(m); t != "" {
			picked = append(picked, t)
			if _, ok := models[t]; !ok {
				unknown = append(unknown, t)
			}
		}
	}
	if len(unknown) > 0 {
		known := make([]string, 0, len(models))
		for k := range models {
			known = append(known, k)
		}
		sort.Strings(known)
		return nil, fmt.Errorf("BENCH_MODELS: unknown model key(s) %v; known: %v", unknown, known)
	}
	return picked, nil
}

func bpPlanDepths(raw string) ([]int, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return []int{512, 2048, 3900}, nil
	}
	if strings.EqualFold(raw, "none") {
		return nil, nil
	}
	var out []int
	for _, d := range strings.Split(raw, ",") {
		if t := strings.TrimSpace(d); t != "" {
			n, err := strconv.Atoi(t)
			if err != nil {
				return nil, fmt.Errorf("BENCH_DEPTHS: invalid depth %q", t)
			}
			out = append(out, n)
		}
	}
	return out, nil
}

func bpPlanPhases(raw string) (map[string]bool, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return map[string]bool{"A": true, "B": true}, nil
	}
	got := map[string]bool{}
	var unknown []string
	for _, p := range strings.Split(raw, ",") {
		if t := strings.ToUpper(strings.TrimSpace(p)); t != "" {
			if t != "A" && t != "B" {
				unknown = append(unknown, t)
			} else {
				got[t] = true
			}
		}
	}
	if len(got) == 0 && len(unknown) == 0 {
		return nil, fmt.Errorf("BENCH_PHASES=%q names no phase; want A, B or both", raw)
	}
	if len(unknown) > 0 {
		sort.Strings(unknown)
		return nil, fmt.Errorf("BENCH_PHASES: unknown phase(s) %v; known: A, B", unknown)
	}
	return got, nil
}

func bpPlanEngines(raw string) ([]string, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return []string{"goinfer", "ollama"}, nil
	}
	known := map[string]bool{"goinfer": true, "goinfer_old": true, "ollama": true, "ollama_old": true, "llamacpp": true, "mlx": true}
	var picked, unknown []string
	for _, e := range strings.Split(raw, ",") {
		if t := strings.TrimSpace(e); t != "" {
			picked = append(picked, t)
			if !known[t] {
				unknown = append(unknown, t)
			}
		}
	}
	if len(unknown) > 0 {
		return nil, fmt.Errorf("BENCH_ENGINES: unknown engine(s) %v; known: [goinfer goinfer_old ollama ollama_old llamacpp mlx]", unknown)
	}
	return picked, nil
}

func bpPlanBackends(raw string, serve map[string]string) ([]string, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return []string{"cpu", "cuda", "webgpu"}, nil
	}
	var picked, unknown []string
	for _, b := range strings.Split(raw, ",") {
		if t := strings.TrimSpace(b); t != "" {
			picked = append(picked, t)
			if _, ok := serve[t]; !ok {
				unknown = append(unknown, t)
			}
		}
	}
	if len(unknown) > 0 {
		known := make([]string, 0, len(serve))
		for k := range serve {
			known = append(known, k)
		}
		sort.Strings(known)
		return nil, fmt.Errorf("BENCH_BACKENDS: unknown backend(s) %v; known: %v", unknown, known)
	}
	return picked, nil
}

func bpDepthBackend(phases map[string]bool, depths []int, backends []string, backendsSet bool, raw string, serve map[string]string) (string, error) {
	if !phases["B"] {
		return "", nil
	}
	depthBe := strings.TrimSpace(raw)
	if depthBe == "" {
		depthBe = "cuda"
	}
	if _, ok := serve[depthBe]; !ok {
		known := make([]string, 0, len(serve))
		for k := range serve {
			known = append(known, k)
		}
		sort.Strings(known)
		return "", fmt.Errorf("BENCH_DEPTH_BACKEND: unknown backend %q; known: %v", depthBe, known)
	}
	if (phases["A"] || backendsSet) && len(depths) > 0 && !bpContains(backends, depthBe) {
		return "", fmt.Errorf("BENCH_DEPTH_BACKEND=%q is not in BENCH_BACKENDS=%v -- phase A and B would test different backends silently", depthBe, backends)
	}
	return depthBe, nil
}

func bpPlanConfigs(raw string) ([]string, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return nil, nil
	}
	var picked, unknown []string
	for _, c := range strings.Split(raw, ",") {
		if t := strings.TrimSpace(c); t != "" {
			picked = append(picked, t)
			if _, ok := bpConfigs[t]; !ok {
				unknown = append(unknown, t)
			}
		}
	}
	if len(unknown) > 0 {
		known := make([]string, 0, len(bpConfigs))
		for k := range bpConfigs {
			known = append(known, k)
		}
		sort.Strings(known)
		return nil, fmt.Errorf("BENCH_CONFIGS: unknown config(s) %v; known: %v", unknown, known)
	}
	return picked, nil
}

func bpPlanEmbedLengths(raw string) ([]int, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return nil, nil
	}
	var out []int
	for _, x := range strings.Split(raw, ",") {
		if t := strings.TrimSpace(x); t != "" {
			n, err := strconv.Atoi(t)
			if err != nil {
				return nil, fmt.Errorf("BENCH_EMBED_LENGTHS: invalid length %q", t)
			}
			out = append(out, n)
		}
	}
	return out, nil
}

func bpPlanVision(raw string) bool {
	return strings.TrimSpace(raw) == "1"
}

func bpContains(ss []string, target string) bool {
	for _, s := range ss {
		if s == target {
			return true
		}
	}
	return false
}

// ---- Plan items & ABBA ------------------------------------------------------------------------

type bpPlanItem struct {
	Phase   string
	Engine  string
	Backend string
	Model   string
	Depth   int
	Config  string
	Block   *int
}

type bpCellKey struct {
	Phase   string
	Engine  string
	Backend string
	Model   string
	Depth   int
	Config  string
	HasBlk  bool
	Block   int
}

func (p bpPlanItem) Key() bpCellKey {
	k := bpCellKey{
		Phase: p.Phase, Engine: p.Engine, Backend: p.Backend,
		Model: p.Model, Depth: p.Depth, Config: p.Config,
	}
	if p.Block != nil {
		k.HasBlk = true
		k.Block = *p.Block
	}
	return k
}

func bpABBAPlan(plan []bpPlanItem, quads int) []bpPlanItem {
	if quads <= 0 {
		out := make([]bpPlanItem, len(plan))
		for i, p := range plan {
			p.Block = nil
			out[i] = p
		}
		return out
	}
	type grpKey struct {
		Phase, Backend, Model string
		Depth                 int
		Config                string
	}
	groups := map[grpKey][]string{}
	var order []grpKey
	for _, p := range plan {
		if p.Phase != "A" && p.Phase != "B" && p.Phase != "C" {
			continue
		}
		g := grpKey{p.Phase, p.Backend, p.Model, p.Depth, p.Config}
		if _, ok := groups[g]; !ok {
			order = append(order, g)
		}
		if !bpContains(groups[g], p.Engine) {
			groups[g] = append(groups[g], p.Engine)
		}
	}
	var out []bpPlanItem
	for _, g := range order {
		engs := groups[g]
		rev := make([]string, len(engs))
		for i := range engs {
			rev[i] = engs[len(engs)-1-i]
		}
		for q := 0; q < quads; q++ {
			b0 := 2 * q
			for _, eng := range engs {
				b := b0
				out = append(out, bpPlanItem{g.Phase, eng, g.Backend, g.Model, g.Depth, g.Config, &b})
			}
			b1 := 2*q + 1
			for _, eng := range rev {
				b := b1
				out = append(out, bpPlanItem{g.Phase, eng, g.Backend, g.Model, g.Depth, g.Config, &b})
			}
		}
	}
	for _, p := range plan {
		if p.Phase != "A" && p.Phase != "B" && p.Phase != "C" {
			p.Block = nil
			out = append(out, p)
		}
	}
	return out
}

// ---- Prompts & token gate & decode path -------------------------------------------------------

type bpPromptEntry struct {
	Text   string   `json:"text"`
	Texts  []string `json:"texts"`
	Tokens int      `json:"tokens"`
	Format string   `json:"format"`
}

func bpLoadPrompts(path string) (map[string]bpPromptEntry, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var out map[string]bpPromptEntry
	if err := json.Unmarshal(b, &out); err != nil {
		return nil, err
	}
	return out, nil
}

func bpPromptTexts(e bpPromptEntry) []string {
	if len(e.Texts) > 0 {
		cp := make([]string, len(e.Texts))
		copy(cp, e.Texts)
		return cp
	}
	return []string{e.Text}
}

func bpPromptFormat(e bpPromptEntry) string {
	if e.Format == "" {
		return "continue-v1"
	}
	return e.Format
}

func bpMissingPrompts(plan []bpPlanItem, prompts map[string]bpPromptEntry, promptsPath string) error {
	seen := map[string]bool{}
	var gone []string
	for _, p := range plan {
		if p.Phase != "A" && p.Phase != "B" && p.Phase != "C" {
			continue
		}
		key := fmt.Sprintf("%s:%d", p.Model, p.Depth)
		if _, ok := prompts[key]; !ok && !seen[key] {
			seen[key] = true
			gone = append(gone, key)
		}
	}
	if len(gone) > 0 {
		sort.Strings(gone)
		return fmt.Errorf("no prompt for %s in %s: calibrate them (go run ./cmd/repotool bench-prompts-calibrate) or narrow the plan (BENCH_PHASES, BENCH_DEPTHS)",
			strings.Join(gone, ", "), promptsPath)
	}
	return nil
}

func bpTokenGate(compTokens []*int, ngen int) map[string]any {
	threshold := int(float64(ngen) * bpTokenGateFraction)
	if threshold < bpTokenGateFloor {
		threshold = bpTokenGateFloor
	}
	rule := fmt.Sprintf("void if any completion < %d of %d tokens or unreported", threshold, ngen)
	if len(compTokens) == 0 {
		return map[string]any{"verdict": "void", "reason": "no completions", "threshold": threshold, "rule": rule}
	}
	lo := -1
	for _, c := range compTokens {
		if c == nil || *c == 0 {
			return map[string]any{"verdict": "void", "reason": "engine reported no token count", "threshold": threshold, "rule": rule}
		}
		if lo < 0 || *c < lo {
			lo = *c
		}
	}
	verdict := "void"
	if lo >= ngen {
		verdict = "ok"
	} else if lo >= threshold {
		verdict = "short"
	}
	return map[string]any{"verdict": verdict, "min": lo, "threshold": threshold, "rule": rule}
}

func bpDecodePathSince(logPath string, offset int64) string {
	f, err := os.Open(logPath)
	if err != nil {
		return ""
	}
	defer f.Close()
	if offset > 0 {
		if _, err := f.Seek(offset, io.SeekStart); err != nil {
			return ""
		}
	}
	b, err := io.ReadAll(f)
	if err != nil {
		return ""
	}
	found := ""
	for _, ln := range strings.Split(string(b), "\n") {
		if _, after, ok := strings.Cut(ln, "decode path:"); ok {
			found = strings.TrimSpace(after)
		}
	}
	return found
}

func bpDecodePathMismatch(dp, backend string) string {
	if backend == "cpu" || dp == "" {
		return ""
	}
	if strings.HasPrefix(dp, "cpu") {
		trunc := dp
		if len(trunc) > 160 {
			trunc = trunc[:160]
		}
		return fmt.Sprintf("decode path is the CPU's, not %s's: %s", backend, trunc)
	}
	return ""
}

// ---- Disk & quant checks ----------------------------------------------------------------------

func bpSelectedBenchPaths(models []string, vision bool, visionModelPath string, modelsMap map[string][2]string, moePath map[string]string) []string {
	var paths []string
	for _, mk := range models {
		if entry, ok := modelsMap[mk]; ok {
			paths = append(paths, entry[0])
		}
		if p, ok := moePath[mk]; ok {
			paths = append(paths, p)
		}
	}
	if vision {
		paths = append(paths, visionModelPath)
	}
	return paths
}

func bpCheckBenchDisk(paths []string) error {
	var bad []string
	for _, p := range paths {
		real, err := filepath.EvalSymlinks(p)
		if err != nil {
			real = p
		}
		for _, r := range bpArchiveRoots {
			if strings.HasPrefix(real, r) || strings.HasPrefix(p, r) {
				bad = append(bad, p)
				break
			}
		}
	}
	if len(bad) > 0 {
		return fmt.Errorf("REFUSED: these checkpoints are on the ARCHIVE, which is not a bench surface on either machine:\n  %s\nThe archive is a 5400 rpm SMR disk (and over SMB from the MacBook). A run that reads it measures that disk, not the engine, and does so WITHOUT ERRORING. Copy to the local bench set first (`models-pull <name>`) and re-run. See docs/benchmarks.md, 'Model storage'",
			strings.Join(bad, "\n  "))
	}
	return nil
}

func bpGGUFFileType(path string) (uint32, bool) {
	sizes := map[uint32]int64{0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
	f, err := os.Open(path)
	if err != nil {
		return 0, false
	}
	defer f.Close()
	magic := make([]byte, 4)
	if _, err := io.ReadFull(f, magic); err != nil || string(magic) != "GGUF" {
		return 0, false
	}
	var ver uint32
	var ntensors, nkv uint64
	if err := binary.Read(f, binary.LittleEndian, &ver); err != nil {
		return 0, false
	}
	if err := binary.Read(f, binary.LittleEndian, &ntensors); err != nil {
		return 0, false
	}
	if err := binary.Read(f, binary.LittleEndian, &nkv); err != nil {
		return 0, false
	}
	readStr := func() (string, error) {
		var n uint64
		if err := binary.Read(f, binary.LittleEndian, &n); err != nil {
			return "", err
		}
		if n > 1<<20 {
			return "", fmt.Errorf("string too large")
		}
		buf := make([]byte, n)
		if _, err := io.ReadFull(f, buf); err != nil {
			return "", err
		}
		return string(buf), nil
	}
	for i := uint64(0); i < nkv; i++ {
		k, err := readStr()
		if err != nil {
			return 0, false
		}
		var t uint32
		if err := binary.Read(f, binary.LittleEndian, &t); err != nil {
			return 0, false
		}
		if k == "general.file_type" && (t == 4 || t == 5) {
			var v uint32
			if err := binary.Read(f, binary.LittleEndian, &v); err != nil {
				return 0, false
			}
			return v, true
		}
		switch t {
		case 8:
			if _, err := readStr(); err != nil {
				return 0, false
			}
		case 9:
			var et uint32
			var n uint64
			if err := binary.Read(f, binary.LittleEndian, &et); err != nil {
				return 0, false
			}
			if err := binary.Read(f, binary.LittleEndian, &n); err != nil {
				return 0, false
			}
			if et == 8 {
				for j := uint64(0); j < n; j++ {
					if _, err := readStr(); err != nil {
						return 0, false
					}
				}
			} else {
				sz, ok := sizes[et]
				if !ok {
					return 0, false
				}
				if _, err := f.Seek(sz*int64(n), io.SeekCurrent); err != nil {
					return 0, false
				}
			}
		default:
			sz, ok := sizes[t]
			if !ok {
				return 0, false
			}
			if _, err := f.Seek(sz, io.SeekCurrent); err != nil {
				return 0, false
			}
		}
	}
	return 0, false
}

// bpOllamaBlob is the model blob of an Ollama tag in the store ollamaModels, or empty. Ollama (0.40.25 does) may keep a new tag
// under manifests-v2/ollama.com, a link to a manifest among the blobs, beside the older manifests/registry.ollama.ai.
// Like Ollama, this reads the newer entry when a tag has both and the older one only when there is no newer entry (a link
// that dangles is none): a newer entry that does not parse fails to load there, so it has no blob here.
func bpOllamaBlob(ollamaModels, tag string) string {
	name, ver, ok := strings.Cut(tag, ":")
	if !ok || ver == "" {
		ver = "latest"
	}
	if !strings.Contains(name, "/") {
		name = "library/" + name
	}
	entry := filepath.Join(filepath.FromSlash(name), ver)
	b, err := os.ReadFile(filepath.Join(ollamaModels, "manifests-v2", "ollama.com", entry))
	if errors.Is(err, fs.ErrNotExist) {
		b, err = os.ReadFile(filepath.Join(ollamaModels, "manifests", "registry.ollama.ai", entry))
	}
	if err != nil {
		return ""
	}
	var man struct {
		Layers []struct {
			MediaType string `json:"mediaType"`
			Digest    string `json:"digest"`
		} `json:"layers"`
	}
	if err := json.Unmarshal(b, &man); err != nil {
		return ""
	}
	for _, layer := range man.Layers {
		if layer.MediaType == "application/vnd.ollama.image.model" {
			return filepath.Join(ollamaModels, "blobs", strings.ReplaceAll(layer.Digest, ":", "-"))
		}
	}
	return ""
}

func bpPeerQuant(engine, modelKey string, cfg *bpConfig) (string, string) {
	entry, ok := cfg.Models[modelKey]
	if !ok {
		return "", "unknown model"
	}
	path, tag := entry[0], entry[1]
	if engine == "mlx" {
		mpath := cfg.MlxModels[modelKey]
		b, err := os.ReadFile(filepath.Join(mpath, "config.json"))
		if err != nil {
			return "", "no MLX quantization config"
		}
		var doc struct {
			Quantization *struct {
				Bits *int `json:"bits"`
			} `json:"quantization"`
		}
		if err := json.Unmarshal(b, &doc); err != nil || doc.Quantization == nil || doc.Quantization.Bits == nil {
			return "", "no MLX quantization config"
		}
		bits := *doc.Quantization.Bits
		return fmt.Sprintf("mlx %d-bit", bits), fmt.Sprintf("%d-bit", bits)
	}
	src := path
	switch engine {
	case "ollama":
		src = bpOllamaBlob(cfg.OllamaModels, tag)
	case "ollama_old":
		src = bpOllamaBlob(cfg.OllamaOldModels, tag)
	}
	if src == "" {
		return "", fmt.Sprintf("no manifest for Ollama tag %q", tag)
	}
	ft, ok := bpGGUFFileType(src)
	if !ok {
		return "", fmt.Sprintf("file type <nil> of %s not in GGUF_FILE_TYPES", src)
	}
	gt, ok := bpGGUFFileTypes[ft]
	if !ok {
		return "", fmt.Sprintf("file type %d of %s not in GGUF_FILE_TYPES", ft, src)
	}
	return gt.Label, gt.Class
}

func bpGoinferQuant(modelKey string, cfg *bpConfig) (string, string) {
	if _, ok := cfg.GoinferMoePath[modelKey]; ok {
		return "", "goinfer's own bundle bakes its quant"
	}
	q := cfg.QuantOverride[modelKey]
	if q == "" {
		q = "int4"
	}
	if q == "default" {
		return "", "chosen at load (activationSafeQuant)"
	}
	return q, bpGoinferQuantClass[q]
}

var bpDecodePathQuantRe = regexp.MustCompile(`\(([a-z0-9]+)\)`)

func bpDecodePathQuant(dp string) string {
	m := bpDecodePathQuantRe.FindStringSubmatch(dp)
	if m == nil {
		return ""
	}
	return m[1]
}

func bpQuantMismatch(modelKey string, engines []string, goinferLabel string, cfg *bpConfig) string {
	var gLabel, gClass string
	if goinferLabel != "" {
		gLabel, gClass = goinferLabel, bpGoinferQuantClass[goinferLabel]
	} else {
		gLabel, gClass = bpGoinferQuant(modelKey, cfg)
	}
	if gLabel == "" {
		return ""
	}
	var bad []string
	for _, e := range engines {
		if bpIsGoinfer(e) {
			continue
		}
		if e == "mlx" {
			if _, ok := cfg.MlxModels[modelKey]; !ok {
				continue
			}
		}
		label, klass := bpPeerQuant(e, modelKey, cfg)
		if label == "" {
			bad = append(bad, fmt.Sprintf("%s: %s", e, klass))
		} else if klass != gClass {
			bad = append(bad, fmt.Sprintf("%s loads %s (%s)", e, label, klass))
		}
	}
	if len(bad) == 0 {
		return ""
	}
	return fmt.Sprintf("%s: goinfer %s (%s) but %s", modelKey, gLabel, gClass, strings.Join(bad, "; "))
}

// ---- Fit need ---------------------------------------------------------------------------------

var bpFitBannerRe = regexp.MustCompile(`needs ([\d.]+) Gi?B KV \(weights ([\d.]+) Gi?B`)

func bpLearnFitNeed(fitNeed map[string]int, modelKey, logText string) {
	matches := bpFitBannerRe.FindAllStringSubmatch(logText, -1)
	if len(matches) == 0 {
		return
	}
	last := matches[len(matches)-1]
	kv, err1 := strconv.ParseFloat(last[1], 64)
	w, err2 := strconv.ParseFloat(last[2], 64)
	if err1 == nil && err2 == nil && kv+w > 0 {
		fitNeed[modelKey] = int((kv + w) * 1024)
	}
}

func bpFitNeed(modelKey, envFitNeed string, fitNeed map[string]int, models map[string][2]string) (int, string, bool) {
	env := strings.TrimSpace(envFitNeed)
	if env != "" {
		if !strings.Contains(env, "=") {
			if f, err := strconv.ParseFloat(env, 64); err == nil {
				return int(f * 1024), "BENCH_FIT_NEED_GB", true
			}
		} else {
			for _, kv := range strings.Split(env, ",") {
				k, v, ok := strings.Cut(kv, "=")
				if ok && strings.TrimSpace(k) == modelKey && strings.TrimSpace(v) != "" {
					if f, err := strconv.ParseFloat(strings.TrimSpace(v), 64); err == nil {
						return int(f * 1024), "BENCH_FIT_NEED_GB", true
					}
				}
			}
		}
	}
	if mb, ok := fitNeed[modelKey]; ok {
		return mb, "fit banner", true
	}
	if entry, ok := models[modelKey]; ok && entry[0] != "" {
		if st, err := os.Stat(entry[0]); err == nil {
			return int(st.Size() >> 20), "file size", true
		}
	}
	return 0, "", false
}

func bpNeedIsLowerBound(source string) bool {
	return source == "file size"
}
