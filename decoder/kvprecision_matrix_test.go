package decoder

import (
	"bytes"
	"errors"
	"fmt"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// The KV precision ratchet: for every backend path, family fixture and
// requested precision, ResolveKV delivers what an explicit request asks for or refuses it by name; on the CPU, which every test box has,
// each cell is also loaded and the cache it builds is checked against it. The table is docs/kv-precision-matrix.md, generated here. A
// later phase turns refusals into deliveries; a delivery that turns back into a refusal fails until the owner's word moves it.
// Regenerate: go test ./decoder -run KVPrecision -update

const kvMatrixPath = "../docs/kv-precision-matrix.md"

var kvMatrixFixtures = []struct{ group, dir string }{
	{"dense (llama)", "llama-tiny"},
	{"dense (phi3)", "phi3-tiny"},
	{"MoE", "qwen3moe-tiny"},
	{"sliding window", "gemma2-tiny"},
	{"pairwise RoPE", "cohere-tiny"},
	{"m-RoPE (VL)", "qwen25vl-tiny"},
	{"MLA", "deepseek-tiny"},
	{"Gated DeltaNet hybrid, MoE", "qwen35-tiny"},
	{"Gated DeltaNet hybrid", "qwen3next-tiny"},
	{"Mamba-2 hybrid", "nemotron-tiny"},
	{"short-conv hybrid", "lfm2-tiny"},
	{"Gemma 4, MoE", "gemma4-moe-kv-tiny"},
	{"Inkling 2, looped MoE", "inkling2-loop-tiny"},
}

// kvMatrixGGUF maps a fixture held as one .gguf under decoder/testdata to that file; the others are config directories under
// the repo's testdata/.
var kvMatrixGGUF = map[string]string{
	"inkling2-loop-tiny": "testdata/inkling2-loop-tiny/inkling2-loop-tiny.gguf",
}

// kvMatrixFixturePath is the path a load of fixture dir opens.
func kvMatrixFixturePath(dir string) string {
	if p, ok := kvMatrixGGUF[dir]; ok {
		return p
	}
	return filepath.Join("..", "testdata", dir)
}

var kvMatrixValues = []string{"auto", "f32", "f16", "i8"}

type kvMatrixPathSpec struct {
	name, backend string
	set           func(*Options)
}

var kvMatrixPaths = []kvMatrixPathSpec{
	{"CUDA resident", "cuda", nil},
	{"CUDA resident with --drafter", "cuda", func(o *Options) { o.Drafter = true }},
	{"Metal resident", "metal", nil},
	{"WebGPU resident (coverage unsurveyed until phase 5)", "webgpu", nil},
	{"CPU", "cpu", nil},
	{"CPU, batched decode on", "cpu", func(o *Options) { o.CPUBatchDecode = CPUBatchOn }},
}

// kvMatrixOpts is the Options a load asking for v on p carries, as serve's flags would set them.
func kvMatrixOpts(p kvMatrixPathSpec, v string) Options {
	o := Options{Backend: p.backend}
	if p.backend == "cpu" {
		o.Backend = ""
		o.KVQuant = v
	} else {
		o.KVPrecision = v
	}
	if p.set != nil {
		p.set(&o)
	}
	return o
}

type kvMatrixCell struct {
	delivered, reason string
	refused           bool
}

func (c kvMatrixCell) text() string {
	if c.refused {
		return "refused: " + c.reason
	}
	if c.reason != "" {
		return c.delivered + " (" + c.reason + ")"
	}
	return c.delivered
}

func kvMatrixArch(t *testing.T, dir string) *darch.Architecture {
	t.Helper()
	var cfg *Config
	var err error
	if p, ok := kvMatrixGGUF[dir]; ok {
		g, gerr := OpenGGUFMmap(p)
		if gerr != nil {
			t.Fatalf("%s: %v", dir, gerr)
		}
		cfg, err = ggufConfig(g)
		g.Close()
	} else {
		cfg, err = loadConfig(os.DirFS(filepath.Join("..", "testdata", dir)), "config.json")
	}
	if err != nil {
		t.Fatalf("%s: config: %v", dir, err)
	}
	arch, _, err := resolveArchitecture(cfg)
	if err != nil {
		t.Fatalf("%s: architecture: %v", dir, err)
	}
	return arch
}

// kvMatrix resolves every cell.
func kvMatrix(t *testing.T) map[[3]string]kvMatrixCell {
	out := map[[3]string]kvMatrixCell{}
	for _, f := range kvMatrixFixtures {
		arch := kvMatrixArch(t, f.dir)
		for _, p := range kvMatrixPaths {
			for _, v := range kvMatrixValues {
				o := kvMatrixOpts(p, v)
				got, why := ResolveKV(p.backend, arch, o)
				c := kvMatrixCell{delivered: got, reason: why}
				if r := kvRefusal(p.backend, arch, o); r != nil {
					c.refused, c.reason = true, r.Reason
				}
				out[[3]string{p.name, f.group, v}] = c
			}
		}
	}
	return out
}

func TestKVPrecisionDelivered(t *testing.T) {
	cells := kvMatrix(t)
	for k, c := range cells {
		v := k[2]
		switch {
		case kvExplicit(v) && !c.refused && c.delivered != v && c.delivered != kvPrecNone:
			t.Errorf("%s / %s / --kv %s: delivers %q without refusing", k[0], k[1], v, c.delivered)
		case c.refused && c.reason == "":
			t.Errorf("%s / %s / --kv %s: refused with no reason", k[0], k[1], v)
		case !c.refused && c.delivered == "":
			t.Errorf("%s / %s / --kv %s: delivers nothing and does not refuse", k[0], k[1], v)
		}
	}
	// The CPU cells against a real load: a refusal is Load's KVRefusal, and a delivery builds a cache of that precision.
	for _, f := range kvMatrixFixtures {
		for _, p := range kvMatrixPaths {
			if p.backend != "cpu" {
				continue
			}
			for _, v := range kvMatrixValues {
				c := cells[[3]string{p.name, f.group, v}]
				m, err := Load(kvMatrixFixturePath(f.dir), kvMatrixOpts(p, v))
				switch {
				case c.refused:
					if _, ok := errors.AsType[*KVRefusal](err); !ok {
						t.Errorf("%s / %s / --kv %s: refused in the table, but Load returned %v", p.name, f.group, v, err)
					}
				case err != nil:
					t.Errorf("%s / %s / --kv %s: Load: %v", p.name, f.group, v, err)
				default:
					if got := m.CPUKVPrecision(); got != c.delivered {
						t.Errorf("%s / %s / --kv %s: CPUKVPrecision %q, the table says %q", p.name, f.group, v, got, c.delivered)
					}
					if c.delivered != kvPrecNone {
						if got := kvQuantName(m.NewCache(1).c.Quant); got != c.delivered {
							t.Errorf("%s / %s / --kv %s: the cache is built %s, the table says %s", p.name, f.group, v, got, c.delivered)
						}
					}
				}
				if m != nil {
					m.Close()
				}
			}
		}
	}
	// The ratchet: a cell the committed table delivers must not become a refusal.
	if old, err := os.ReadFile(kvMatrixPath); err == nil {
		for k, was := range parseKVMatrix(old) {
			if c, ok := cells[k]; ok && !strings.HasPrefix(was, "refused") && c.refused {
				t.Errorf("%s / %s / --kv %s was delivered (%s) and now refuses (%s): moving a delivery back to a refusal needs the owner's word",
					k[0], k[1], k[2], was, c.reason)
			}
		}
	}
}

func kvQuantName(q kvQuant) string {
	switch q {
	case kvI8:
		return kvPrecI8
	case kvqF16:
		return kvPrecF16
	}
	return kvPrecF32
}

// TestKVPrecisionMatrix_fresh keeps docs/kv-precision-matrix.md generated from ResolveKV. Regenerate: go test ./decoder -run KVPrecision -update
func TestKVPrecisionMatrix_fresh(t *testing.T) {
	md := renderKVMatrix(kvMatrix(t))
	if *updateMatrix {
		if err := os.WriteFile(kvMatrixPath, md, 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	got, err := os.ReadFile(kvMatrixPath)
	if err != nil {
		t.Fatalf("read %s: %v (regenerate: go test ./decoder -run KVPrecision -update)", kvMatrixPath, err)
	}
	if !bytes.Equal(got, md) {
		t.Fatalf("%s is out of date — regenerate: go test ./decoder -run KVPrecision -update", kvMatrixPath)
	}
}

func renderKVMatrix(cells map[[3]string]kvMatrixCell) []byte {
	var b bytes.Buffer
	w := func(format string, a ...any) { fmt.Fprintf(&b, format, a...) }
	w("# KV precision delivered, per backend path, family and request\n\n")
	w("Generated by `TestKVPrecisionMatrix_fresh` from `decoder/kvresolve.go:ResolveKV` (regenerate: `go test ./decoder -run KVPrecision -update`);\n")
	w("do not edit by hand. The contract: an explicit `--kv f32`, `f16` or `i8` is delivered\n")
	w("or the load **refuses** and says why; `auto` is the backend's pick, with the reason when it is not the request. `TestKVPrecisionDelivered`\n")
	w("checks every cell, loads every CPU cell and checks the cache it builds, and fails a cell that moves from delivered back to refused.\n")
	w("Each family is one tiny fixture under `testdata/`; the CPU column is the CPU (host) cache, which a load uses when no resident runner is active.\n")
	w("The `auto` cells are what `goinfer-serve` and `goinfer-chat` build with `--kv auto` or no `--kv`; a library load that leaves\n")
	w("`Options.KVQuant` empty keeps an f32 CPU cache.\n")
	w("\n## Measured cost of the lossy cells\n\n")
	w("- **int8 on CUDA** (the dense llama, mistral, qwen2, qwen3 and phi3 families): delivered on request, never an `auto` pick. G4 against an f32 cache,\n")
	w("  teacher-forced on held-out prompt set B, with int8's prefill on the tensor-core tiles (nobara, RTX 2070 SUPER, driver 595.112.07, 2026-11-08):\n")
	w("  - qwen2.5-7b-instruct-q4_k_m at 8,000 keys: about f16's quality. Agreement -0.93 pt, hard flips 14 against 11, mean KL 1.080x: inside the\n")
	w("    gate's ambiguous band (PARKED). f16 itself reads 1.057x there, and int8 against f16 is inside every bar (1.022x).\n")
	w("  - qwen2.5-coder-1.5b-instruct-q4_k_m at 3,900 keys: a measurable loss (DOES NOT PASS). Agreement -2.81 pt, hard flips 27 against 9\n")
	w("    (the bar is 15), mean KL 1.688x.\n")
	w("  - Speed against f16, the default it would replace (same session, A B B A, served): decode 0.871x / 0.723x on the 1.5B and 0.953x / 0.883x on\n")
	w("    the 7B at 128 / 512 keys (under the registered 0.95 bar except the 7B at 128), 0.99x at 4,096 and 16,384. A cold prefill is near f16's:\n")
	w("    0.99x at 4,096 keys and 1.01x to 1.02x at 16,384. It buys about twice f16's positions in the same VRAM.\n")
	w("  - The records: `docs/measurements/cuda-kv-i8-2026-11/s4-registration.md` and `s6-registration.md` (the tensor-core prefill). Widening int8\n")
	w("    to more CUDA families is parked (the task doc, P2).\n")
	w("- **f16 on CUDA** (`auto` for the dense families): speed against f32, served, A B B A, same session\n")
	w("  (nobara, RTX 2070 SUPER, driver 595.112.07, 2026-11-09; `docs/benchmarks.md` B2.1): 13 of 14 cells at or above 1.0 (phi3-mini faster by 6.7%% at 2048 keys and\n")
	w("  11.5%% at 3900); the one cost is the 7B at 8,000 keys, 68.1 against 70.1 tok/s (0.972x, under the registered 0.98 bar: PARKED). The owner accepted that cost\n")
	w("  for f16's halved KV memory (2026-11-10): `auto` stays f16 on CUDA, with no per-family rule.\n")
	w("- **f16 on CUDA for `inkling2_loop`** (Inkling-2-Mini): `auto` is f16 by an owner decision of 2026-12-05, made over its quality gate's FAIL.\n")
	w("  Teacher-forced against f32 KV, four prompts at about 3,900 tokens, 64 positions each (nobara, RTX 2070 SUPER, driver 620.70.06,\n")
	w("  2026-12-04): mean KL 0.0110 nats against a 0.010 bar (FAIL; median 0.0014), 10 of 256 argmax flips (parked). Outputs differ from f32 KV.\n")
	w("  It halves the KV (1.69 to 0.94 GiB at 4,096 positions), which buys about 7 expert-cache slots: 38 to 46 on that card, decode 14.95 to\n")
	w("  15.98 tok/s. `--kv f32` keeps the f32 cache. `inkling2` keeps f32 under `auto`: nothing of it has been measured.\n")
	w("- **f16 on CUDA for Phi-3-mini-4k** (with its 2,047-token window; the rule reads the shape, not the name): `auto` is f16 by a maintainer\n")
	w("  decision of 2026-12-19, made over a quality gate that reads AMBIGUOUS, not a pass, and against the recommendation to keep f32.\n")
	w("  Teacher-forced on Phi-3-mini-4k (`q4k`) against an f32 CPU reference, ten prompts, 64 positions each (RTX 2070 SUPER, driver 620.70.06,\n")
	w("  2026-12-19; `docs/measurements/kv-f16-phi3-window-cuda-2026-12/README.md`): on a follow-up at 2,560 tokens that reuses the cache, f16's mean KL is\n")
	w("  1.0705x f32's, inside the 1.05x to 1.10x band (the excess is 3.1 standard errors above zero); at 1,900 and 3,900 tokens it is 0.732x and 0.963x. No hard flips. Replies can\n")
	w("  differ from f32 KV. What it buys on that card at default flags: 4 conversations of 4,096 tokens instead of 2 (3.88 against 4.00 GiB of KV), and decode 1.08x as\n")
	w("  fast at 3,890 tokens (87.1 against 80.9 tok/s, `docs/measurements/pf11-phi3-window-cuda-2026-12-19/README.md`). `--kv f32` keeps the f32\n")
	w("  cache. Every other windowed phi3, Phi-3-medium-4k included, keeps f32 under `auto`: none has been measured.\n")
	w("- **f16 on the CPU** (`auto` for the families whose CPU attention reads an f16 cache): a maintainer decision of 2026-12-06, to halve the\n")
	w("  KV bytes at long context and to match Metal and CUDA. Its quality gate against an f32 cache passed at 3,900 keys on Qwen2.5-Coder-0.5B\n")
	w("  (`int4`) and Phi-3 mini (`q4k`), teacher-forced on held-out prompt set B (2026-11-23): `docs/measurements/cpu-kv-f16-2026-11-23/README.md`\n")
	w("  and `docs/measurements/cpu-kv-f16-read-2026-11-23/README.md`. `--kv f32` keeps the f32 cache. Three more families, at `int4`, 2026-12-12 to\n")
	w("  2026-12-15 (`docs/measurements/cpu-kv-f16-more-families-2026-12-12/README.md`): Gemma 2 2B passes; Gemma 3 4B misses on mean KL\n")
	w("  (1.125x f32's, one ill-conditioned row) and stays f16 by a maintainer decision of 2026-12-13; Command R7B stays f16 by a maintainer\n")
	w("  decision of 2026-12-15: mean KL 1.087x f32's on ten prompts at 3,900 tokens, inside the 1.05x to 1.10x band where the default is kept,\n")
	w("  with hard flips and agreement passing.\n")
	w("- **f16 on the CPU for `inkling2_loop`** is `auto` by a maintainer decision of 2026-12-15: half the CPU cache, exact against the\n")
	w("  f16-rounded reference (gate F1, `TestKVF16_F1Exactness`). At the released Inkling-2-Mini geometry (48 visits, 8 KV heads of 128) the CPU\n")
	w("  cache holds 384 KiB a position at f32 and 192 KiB at f16 (1.5 against 0.75 GiB at 4,096 positions). The evidence is the tiny fixture\n")
	w("  (|logit delta| against an unrounded f32 cache at most 0.006, argmax 24 of 24); no real-checkpoint reading yet. `--kv f32` keeps f32.\n")
	for _, p := range kvMatrixPaths {
		w("\n## %s\n\n| family (fixture) |", p.name)
		for _, v := range kvMatrixValues {
			w(" `--kv %s` |", v)
		}
		w("\n|---|")
		for range kvMatrixValues {
			w("---|")
		}
		w("\n")
		for _, f := range kvMatrixFixtures {
			w("| %s (`%s`) |", f.group, f.dir)
			for _, v := range kvMatrixValues {
				w(" %s |", cells[[3]string{p.name, f.group, v}].text())
			}
			w("\n")
		}
	}
	return b.Bytes()
}

var kvMatrixRow = regexp.MustCompile(`^\| (.+) \(` + "`" + `[^` + "`" + `]+` + "`" + `\) \|(.*)\|$`)

// parseKVMatrix reads a committed matrix back into (path, family, value) -> cell text.
func parseKVMatrix(md []byte) map[[3]string]string {
	out := map[[3]string]string{}
	path := ""
	for ln := range strings.SplitSeq(string(md), "\n") {
		if after, ok := strings.CutPrefix(ln, "## "); ok {
			path = after
			continue
		}
		m := kvMatrixRow.FindStringSubmatch(ln)
		if m == nil || path == "" {
			continue
		}
		cols := strings.Split(m[2], " | ")
		for i, v := range kvMatrixValues {
			if i < len(cols) {
				out[[3]string{path, m[1], v}] = strings.TrimSpace(cols[i])
			}
		}
	}
	return out
}
