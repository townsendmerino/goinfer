//go:build goinfer_testhooks

package decoder

import (
	"context"
	"encoding/json"
	"fmt"
	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"os"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/aikit/linalg"
	"github.com/townsendmerino/goinfer/internal/cost"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestR9_w4a8BatchAt7B asks whether R-06 (GOINFER_W4A8_BATCH's fused q/k/v and
// gate/up matmuls, measured on the 1.5B only, ambiguous and parked) behaves differently at 7B, where the MLP's share of the
// token is largest. w4a8BatchEnabled (decoder/weightmat.go) is a package-level var read once from GOINFER_W4A8_BATCH at
// process start, so this test cannot toggle it mid-process: it reports this run's own mean/stdev over repeated decode windows
// (fresh KV cache each, same loaded model, no reload between repeats) and is run TWICE, once per env setting, the results
// compared by hand. That is a real limitation next to R-06's own interleaved design; see the record.
//
//	GOINFER_HEAVY_TESTS=1 GOINFER_DECODE_TIMING=1 GOINFER_NO_FIT_GUARD=1 GOINFER_W4A8_BATCH=0 go test -tags goinfer_testhooks ./decoder/ -run TestR9_w4a8BatchAt7B -v -timeout 20m
//	GOINFER_HEAVY_TESTS=1 GOINFER_DECODE_TIMING=1 GOINFER_NO_FIT_GUARD=1 GOINFER_W4A8_BATCH=1 go test -tags goinfer_testhooks ./decoder/ -run TestR9_w4a8BatchAt7B -v -timeout 20m
func TestR9_w4a8BatchAt7B(t *testing.T) {
	if os.Getenv("GOINFER_HEAVY_TESTS") == "" {
		t.Skip("set GOINFER_HEAVY_TESTS=1 (loads a real 7B checkpoint on CPU)")
	}
	if os.Getenv("GOINFER_DECODE_TIMING") == "" {
		t.Skip("set GOINFER_DECODE_TIMING=1 so decoder.decodeTiming prints the per-window forward ms/token")
	}
	path := os.Getenv("GOINFER_CPU_MODEL_D7")
	if path == "" {
		path = os.ExpandEnv("$HOME/models/qwen2.5-7b-instruct-q4_k_m.gguf")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no fixture at %s (set GOINFER_CPU_MODEL_D7)", path)
	}
	m, err := Load(path, Options{Backend: "cpu", Quant: "int4"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	tk, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatalf("load tokenizer: %v", err)
	}
	text := "Continue this text. " + strings.Repeat(" the", 128)
	ids, err := tk.Encode(text, true)
	if err != nil {
		t.Fatalf("encode: %v", err)
	}
	if len(ids) > 128 {
		ids = ids[:128]
	}
	const repeats = 6
	const decodeN = 16
	t.Logf("w4a8Batch env=%q, %d repeats x %d tokens, fresh cache each (see individual DECODE TIMING lines above)", os.Getenv("GOINFER_W4A8_BATCH"), repeats, decodeN)
	for i := range repeats {
		out, g := m.Generate(context.Background(), ids, decodeN, SamplingParams{Temperature: 0})
		n := 0
		for range out {
			n++
		}
		if g.err != nil {
			t.Fatalf("repeat %d: generate: %v", i, g.err)
		}
	}
}

// TestR9_decodeAttribution is R9, step 1, Mac half: the per-component
// ms/token table step 1 asks for, using the already-shipped GOINFER_DECODE_TIMING diagnostic
// (decoder/model.go's decodeTiming var — forward/sample/logitProc/embed, already split; this test
// adds nothing new there) at the brief's own decision-cell depth (128), greedy, on 0.5B/1.5B/7B.
//
//	GOINFER_HEAVY_TESTS=1 GOINFER_DECODE_TIMING=1 go test -tags goinfer_testhooks ./decoder/ -run TestR9_decodeAttribution -v -timeout 20m
func TestR9_decodeAttribution(t *testing.T) {
	if os.Getenv("GOINFER_HEAVY_TESTS") == "" {
		t.Skip("set GOINFER_HEAVY_TESTS=1 (loads real checkpoints on CPU)")
	}
	if os.Getenv("GOINFER_DECODE_TIMING") == "" {
		t.Skip("set GOINFER_DECODE_TIMING=1 so decoder.decodeTiming prints the per-component split")
	}

	models := []struct {
		name string
		env  string
		def  string
	}{
		{"0.5B", "GOINFER_CPU_MODEL_05B", "$HOME/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"},
		{"1.5B", "GOINFER_CPU_MODEL", "$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"},
		{"7B", "GOINFER_CPU_MODEL_D7", "$HOME/models/qwen2.5-7b-instruct-q4_k_m.gguf"},
	}
	const promptDepth = 128 // R9's own decision-cell depth
	const decodeN = 24      // enough tokens for decodeTiming's per-token average to settle

	for _, mc := range models {
		t.Run(mc.name, func(t *testing.T) {
			path := os.Getenv(mc.env)
			if path == "" {
				path = os.ExpandEnv(mc.def)
			}
			if _, err := os.Stat(path); err != nil {
				t.Skipf("no fixture at %s (set %s)", path, mc.env)
			}
			m, err := Load(path, Options{Backend: "cpu", Quant: "int4"})
			if err != nil {
				t.Fatalf("load: %v", err)
			}
			defer m.Close()
			tk, err := tokenizer.LoadGGUF(path)
			if err != nil {
				t.Fatalf("load tokenizer: %v", err)
			}
			// A calibrated-shape filler prompt (scripts/bench_prompts_calibrate.py's own
			// convention: " the" repeats at ~1 token/word) tokenized for real by this model's own
			// tokenizer -- content doesn't matter for a timing run, real tokenization does.
			text := "Continue this text. " + strings.Repeat(" the", promptDepth)
			ids, err := tk.Encode(text, true)
			if err != nil {
				t.Fatalf("encode: %v", err)
			}
			if len(ids) > promptDepth {
				ids = ids[:promptDepth]
			}
			t.Logf("%s: prompt %d tokens, decoding %d greedy", mc.name, len(ids), decodeN)
			out, g := m.Generate(context.Background(), ids, decodeN, SamplingParams{Temperature: 0})
			n := 0
			for range out {
				n++
			}
			if g.err != nil {
				t.Fatalf("generate: %v", g.err)
			}
			t.Logf("%s: %d tokens generated (DECODE TIMING line printed above by decoder.decodeTiming)", mc.name, n)
		})
	}
}

// TestR9_parWidthSweep is R9 step 1's fan-out-shape reading on the Linux box: the same decode window at matmul fan-out
// widths 1 / 2 / 4 / 8 / 16 (linalg.SetParallelWidth, numerically inert by contract: every output column is still computed
// whole by one worker), on one loaded model, widths interleaved so drift cannot pose as a curve. The serial (width 1) time is
// the compute floor; the gap between width 8 and 16 on an 8-core/16-thread part is the SMT contribution; the shortfall of
// width 8 against serial/8 is the fork/join and imbalance cost. The attention head fan-out is NOT swept (maxAttnWorkers in
// scratch.go is a compile-time constant).
func TestR9_parWidthSweep(t *testing.T) {
	if os.Getenv("GOINFER_HEAVY_TESTS") == "" {
		t.Skip("set GOINFER_HEAVY_TESTS=1 (loads real checkpoints on CPU)")
	}
	if os.Getenv("GOINFER_DECODE_TIMING") == "" {
		t.Skip("set GOINFER_DECODE_TIMING=1 so decoder.decodeTiming prints the per-window forward ms/token")
	}
	models := []struct{ name, env, def string }{
		{"0.5B", "GOINFER_CPU_MODEL_05B", "$HOME/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"},
		{"1.5B", "GOINFER_CPU_MODEL", "$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"},
	}
	widths := []int{16, 8, 4, 2, 1, 1, 2, 4, 8, 16} // ABBA-shaped: up then back down
	const promptDepth, decodeN = 128, 24
	defer linalg.SetParallelWidth(0)
	for _, mc := range models {
		t.Run(mc.name, func(t *testing.T) {
			path := os.Getenv(mc.env)
			if path == "" {
				path = os.ExpandEnv(mc.def)
			}
			if _, err := os.Stat(path); err != nil {
				t.Skipf("no fixture at %s (set %s)", path, mc.env)
			}
			m, err := Load(path, Options{Backend: "cpu", Quant: "int4"})
			if err != nil {
				t.Fatalf("load: %v", err)
			}
			defer m.Close()
			tk, err := tokenizer.LoadGGUF(path)
			if err != nil {
				t.Fatalf("load tokenizer: %v", err)
			}
			ids, err := tk.Encode("Continue this text. "+strings.Repeat(" the", promptDepth), true)
			if err != nil {
				t.Fatalf("encode: %v", err)
			}
			if len(ids) > promptDepth {
				ids = ids[:promptDepth]
			}
			// warm-up at the default width, discarded
			out, g := m.Generate(context.Background(), ids, 8, SamplingParams{Temperature: 0})
			for range out {
			}
			if g.err != nil {
				t.Fatalf("warm-up: %v", g.err)
			}
			for _, w := range widths {
				linalg.SetParallelWidth(w)
				fmt.Printf("R9 WIDTH %s width=%d GOMAXPROCS=%d\n", mc.name, w, runtime.GOMAXPROCS(0))
				out, g := m.Generate(context.Background(), ids, decodeN, SamplingParams{Temperature: 0})
				for range out {
				}
				if g.err != nil {
					t.Fatalf("width %d: %v", w, g.err)
				}
			}
		})
	}
}

// TestR9_mlpMatmulIsolated separates "the kernel" from "the token around it" on the real weights:
// the exact matmulInto call mlp() makes, on the loaded model's own MLP matrices, (a) HOT — one
// matrix repeated, cache-resident — and (b) COLD — every layer's gate/up/down swept once in
// order, DRAM-streamed exactly as a decode token streams them — at fan-out widths 1 and 16.
// The cold sweep's ms is directly comparable to the decode profile's MLP ms/token (same calls,
// minus the SwiGLU between them); the hot rate is the kernel's own ceiling at this shape.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags goinfer_testhooks ./decoder/ -run TestR9_mlpMatmulIsolated -v
func TestR9_mlpMatmulIsolated(t *testing.T) {
	if os.Getenv("GOINFER_HEAVY_TESTS") == "" {
		t.Skip("set GOINFER_HEAVY_TESTS=1 (loads real checkpoints on CPU)")
	}
	models := []struct{ name, env, def string }{
		{"0.5B", "GOINFER_CPU_MODEL_05B", "$HOME/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"},
		{"1.5B", "GOINFER_CPU_MODEL", "$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"},
	}
	defer linalg.SetParallelWidth(0)
	for _, mc := range models {
		t.Run(mc.name, func(t *testing.T) {
			path := os.Getenv(mc.env)
			if path == "" {
				path = os.ExpandEnv(mc.def)
			}
			if _, err := os.Stat(path); err != nil {
				t.Skipf("no fixture at %s (set %s)", path, mc.env)
			}
			m, err := Load(path, Options{Backend: "cpu", Quant: "int4"})
			if err != nil {
				t.Fatalf("load: %v", err)
			}
			defer m.Close()
			L := m.w.Layers
			hidden, inter := L[0].GateProj.Cols(), L[0].GateProj.Rows()
			h := make([]float32, hidden)
			mid := make([]float32, inter)
			for i := range h {
				h[i] = float32(i%13)*0.01 - 0.06
			}
			for i := range mid {
				mid[i] = float32(i%7)*0.02 - 0.06
			}
			gate, up, out := make([]float32, inter), make([]float32, inter), make([]float32, hidden)
			ws := &linalg.Workspace{}
			ws.SetThreshold(DefaultDecodeParallelThreshold)
			macsPerSweep := 0.0
			for l := range L {
				macsPerSweep += float64(L[l].GateProj.Rows()*L[l].GateProj.Cols() + L[l].UpProj.Rows()*L[l].UpProj.Cols() + L[l].DownProj.Rows()*L[l].DownProj.Cols())
			}
			bytesPerSweep := macsPerSweep * 0.5 // int4 weights, scales ignored
			t.Logf("%s: %d layers, hidden %d, inter %d, %.0f MMAC / %.0f MB per MLP sweep", mc.name, len(L), hidden, inter, macsPerSweep/1e6, bytesPerSweep/1e6)
			for _, w := range []int{1, 16, 1, 16} {
				linalg.SetParallelWidth(w)
				// hot: layer 0 gate, repeated
				for range 20 {
					matmulInto(ws, m.be, &L[0].GateProj, h, gate, 1)
				}
				const hotN = 200
				t0 := time.Now()
				for range hotN {
					matmulInto(ws, m.be, &L[0].GateProj, h, gate, 1)
				}
				hot := time.Since(t0) / hotN
				hotMACs := float64(L[0].GateProj.Rows() * L[0].GateProj.Cols())
				// cold: full sweep, gate/up/down per layer in order
				const sweeps = 8
				t1 := time.Now()
				for range sweeps {
					for l := range L {
						matmulInto(ws, m.be, &L[l].GateProj, h, gate, 1)
						matmulInto(ws, m.be, &L[l].UpProj, h, up, 1)
						matmulInto(ws, m.be, &L[l].DownProj, mid, out, 1)
					}
				}
				cold := time.Since(t1) / sweeps
				t.Logf("%s width=%2d: HOT gate[%dx%d] %.3f ms/call = %.1f GMAC/s | COLD full-MLP sweep %.1f ms = %.1f GMAC/s, %.1f GB/s weights",
					mc.name, w, L[0].GateProj.Rows(), L[0].GateProj.Cols(), float64(hot.Microseconds())/1000, hotMACs/hot.Seconds()/1e9,
					float64(cold.Microseconds())/1000, macsPerSweep/cold.Seconds()/1e9, bytesPerSweep/cold.Seconds()/1e9)
			}
		})
	}
}

// TestR9_groupedDepthSweep: R13's grouped attention kernels (GOINFER_ATTN_GROUPED, default on)
// against the per-head path, on the 1.5B (the 6-heads-per-KV geometry the Linux attribution
// found paying 11 ms/token at depth 128), across prompt depth, arms interleaved ABBA on one
// loaded model. setKnob pins the arm on the model, so it flips in-process. The
// R9 ATTN line's core term is the quantity; forward ms is the token.
//
//	GOINFER_HEAVY_TESTS=1 GOINFER_DECODE_TIMING=1 GOINFER_R9_DIAG=1 go test -tags goinfer_testhooks ./decoder/ -run TestR9_groupedDepthSweep -v
func TestR9_groupedDepthSweep(t *testing.T) {
	if os.Getenv("GOINFER_HEAVY_TESTS") == "" {
		t.Skip("set GOINFER_HEAVY_TESTS=1 (loads a real checkpoint on CPU)")
	}
	if os.Getenv("GOINFER_DECODE_TIMING") == "" {
		t.Skip("set GOINFER_DECODE_TIMING=1")
	}
	path := os.Getenv("GOINFER_CPU_MODEL")
	if path == "" {
		path = os.ExpandEnv("$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no fixture at %s", path)
	}
	m, err := Load(path, Options{Backend: "cpu", Quant: "int4"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	tk, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatalf("load tokenizer: %v", err)
	}
	depths := []int{128, 512, 1024, 2048, 4096}
	if v := os.Getenv("GOINFER_R9_DEPTHS"); v != "" {
		depths = nil
		for f := range strings.SplitSeq(v, ",") {
			var d int
			fmt.Sscanf(f, "%d", &d)
			depths = append(depths, d)
		}
	}
	const decodeN = 24
	for _, depth := range depths {
		ids, err := tk.Encode("Continue this text. "+strings.Repeat(" the", depth+8), true)
		if err != nil {
			t.Fatalf("encode: %v", err)
		}
		if len(ids) > depth {
			ids = ids[:depth]
		}
		for _, arm := range []string{"1", "0", "0", "1"} {
			setKnob(t, m, knobAttnGrouped, arm)
			fmt.Printf("R9 GROUPED depth=%d grouped=%s\n", len(ids), arm)
			out, g := m.Generate(context.Background(), ids, decodeN, SamplingParams{Temperature: 0})
			for range out {
			}
			if g.err != nil {
				t.Fatalf("depth %d arm %s: %v", depth, arm, g.err)
			}
		}
	}
}

// TestR9_cpuTuningAB is the paired gate for the two Linux-attribution fixes
// (docs/measurements/cpu-decode-attribution-2026-09-22-linux.md): the activation fan-out off vs
// on, and the grouped-attention path off vs on, each flipped in-process on one loaded 1.5B,
// ABBA, reading DECODE SPLIT's own numbers. Both are bit-identical by construction (elementwise
// activation partition-independent; R13's grouped path already gated as bit-identical) — the
// speed is the question. Logged against the pre-registered 3% bar, not asserted.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags goinfer_testhooks ./decoder/ -run TestR9_cpuTuningAB -v
func TestR9_cpuTuningAB(t *testing.T) {
	if os.Getenv("GOINFER_HEAVY_TESTS") == "" {
		t.Skip("set GOINFER_HEAVY_TESTS=1 (loads a real checkpoint on CPU)")
	}
	path := os.Getenv("GOINFER_CPU_MODEL")
	if path == "" {
		path = os.ExpandEnv("$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no fixture at %s", path)
	}
	prevTiming := decodeTiming
	decodeTiming = true
	defer func() { decodeTiming = prevTiming }()
	m, err := Load(path, Options{Backend: "cpu", Quant: "int4"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	tk, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatalf("load tokenizer: %v", err)
	}
	ids, err := tk.Encode("Continue this text. "+strings.Repeat(" the", 128), true)
	if err != nil {
		t.Fatalf("encode: %v", err)
	}
	if len(ids) > 128 {
		ids = ids[:128]
	}
	gen := func() float64 {
		out, g := m.Generate(context.Background(), ids, 24, SamplingParams{Temperature: 0})
		for range out {
		}
		if g.err != nil {
			t.Fatalf("generate: %v", g.err)
		}
		return lastDecodeSplit.fwd
	}
	gen() // warm-up
	type knob struct {
		name string
		set  func(on bool)
		part func() float64
	}
	knobs := []knob{
		{"activation fan-out", func(on bool) { cpuengine.ActivationFanoutEnabled = on }, func() float64 { return lastDecodeSplit.act }},
		{"grouped attention", func(on bool) { cpuengine.AttnGroupedKernels = on }, func() float64 { return lastDecodeSplit.core }},
	}
	origAct, origGrp := cpuengine.ActivationFanoutEnabled, cpuengine.AttnGroupedKernels
	defer func() { cpuengine.ActivationFanoutEnabled, cpuengine.AttnGroupedKernels = origAct, origGrp }()
	for _, k := range knobs {
		const pairs = 3
		var rOn, rOff, pOn, pOff float64
		for p := range pairs {
			var on, off, partOn, partOff float64
			if p%2 == 0 {
				k.set(true)
				on, partOn = gen(), k.part()
				k.set(false)
				off, partOff = gen(), k.part()
			} else {
				k.set(false)
				off, partOff = gen(), k.part()
				k.set(true)
				on, partOn = gen(), k.part()
			}
			rOn, rOff, pOn, pOff = rOn+on, rOff+off, pOn+partOn, pOff+partOff
			t.Logf("%s pair %d: ON %.1f ms/tok (component %.2f) | OFF %.1f ms/tok (component %.2f) | OFF is %.3fx faster", k.name, p, on, partOn, off, partOff, on/off)
		}
		t.Logf("%s: pooled ON %.1f -> OFF %.1f ms/tok = %.3fx; component %.2f -> %.2f ms/tok", k.name, rOn/pairs, rOff/pairs, rOn/rOff, pOn/pairs, pOff/pairs)
	}
}

// ks0Models is KS0's model table (goinfer-notes tasks/task-cpu-kernel-speed-2026-12.md, § "KS0"): each model at the quant
// bench_peer.py serves it at on CPU. KS0_MODELS (comma-separated names) narrows it.
var ks0Models = []struct{ name, path, quant string }{
	{"0.5B", "$HOME/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf", "int4"},
	{"1.5B", "$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf", "int4"},
	{"phi3-mini", "$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf", "q4k"},
}

// ks0Ints parses a comma-separated list of ints from env key, or returns def.
func ks0Ints(t *testing.T, key string, def []int) []int {
	v := os.Getenv(key)
	if v == "" {
		return def
	}
	var out []int
	for _, f := range strings.Split(v, ",") {
		var n int
		if _, err := fmt.Sscanf(strings.TrimSpace(f), "%d", &n); err != nil {
			t.Fatalf("%s: %q: %v", key, f, err)
		}
		out = append(out, n)
	}
	return out
}

// ks0Each loads each selected KS0 model once and runs fn on it. KS0_WIDTH, when set, is linalg's process-wide fan-out width for
// the run (0 is GOMAXPROCS); KS9_ACT_FANOUT, when set, turns cpuengine's activation fan-out on (1) or off (0) for the run.
func ks0Each(t *testing.T, fn func(t *testing.T, name string, m *Model, prompt func(depth int) []int)) {
	testgate.RequireHeavy(t)
	if os.Getenv("GOINFER_DECODE_TIMING") == "" {
		t.Skip("set GOINFER_DECODE_TIMING=1 so decoder.decodeTiming prints the per-component split")
	}
	sel := os.Getenv("KS0_MODELS")
	for _, mc := range ks0Models {
		if sel != "" && !strings.Contains(","+sel+",", ","+mc.name+",") {
			continue
		}
		t.Run(mc.name, func(t *testing.T) {
			path := os.ExpandEnv(mc.path)
			if _, err := os.Stat(path); err != nil {
				t.Skipf("no fixture at %s", path)
			}
			m, err := Load(path, Options{Backend: "cpu", Quant: mc.quant})
			if err != nil {
				t.Fatalf("load: %v", err)
			}
			defer m.Close()
			tk, err := tokenizer.LoadGGUF(path)
			if err != nil {
				t.Fatalf("load tokenizer: %v", err)
			}
			prompt := func(depth int) []int {
				ids, err := tk.Encode("Continue this text. "+strings.Repeat(" the", depth+16), true)
				if err != nil {
					t.Fatalf("encode: %v", err)
				}
				if len(ids) < depth {
					t.Fatalf("prompt has %d tokens, want %d", len(ids), depth)
				}
				return ids[:depth]
			}
			if w := ks0Ints(t, "KS0_WIDTH", nil); len(w) == 1 {
				linalg.SetParallelWidth(w[0])
				t.Cleanup(func() { linalg.SetParallelWidth(0) })
			}
			if a := ks0Ints(t, "KS9_ACT_FANOUT", nil); len(a) == 1 {
				orig := cpuengine.ActivationFanoutEnabled
				cpuengine.ActivationFanoutEnabled = a[0] == 1
				t.Cleanup(func() { cpuengine.ActivationFanoutEnabled = orig })
			}
			fmt.Fprintf(os.Stderr, "KS0 MODEL %s quant=%s GOMAXPROCS=%d width=%d actFanout=%v path=%s\n", mc.name, mc.quant, runtime.GOMAXPROCS(0), linalg.ParallelWidth(), cpuengine.ActivationFanoutEnabled, path)
			fn(t, mc.name, m, prompt)
		})
	}
}

// ks0Drain runs one greedy generation and fails the test on an error.
func ks0Drain(t *testing.T, m *Model, ids []int, n int) int {
	out, g := m.Generate(context.Background(), ids, n, SamplingParams{Temperature: 0})
	got := 0
	for range out {
		got++
	}
	if g.err != nil {
		t.Fatalf("generate: %v", g.err)
	}
	return got
}

// TestKS0_decodeAttribution is KS0 a3: the DECODE SPLIT lines at each depth (KS0_DEPTHS, default 128 and 3,900), three
// repeats of 24 greedy tokens each with a fresh cache, after one discarded warm-up per model.
func TestKS0_decodeAttribution(t *testing.T) {
	depths := ks0Ints(t, "KS0_DEPTHS", []int{128, 3900})
	ks0Each(t, func(t *testing.T, name string, m *Model, prompt func(int) []int) {
		ks0Drain(t, m, prompt(128), 8)
		for _, d := range depths {
			ids := prompt(d)
			for r := 1; r <= 3; r++ {
				fmt.Fprintf(os.Stderr, "KS0 DECODE %s depth=%d rep=%d start=%s\n", name, d, r, time.Now().Format(time.RFC3339))
				ks0Drain(t, m, ids, 24)
			}
		}
	})
}

// TestKS0_prefill is KS0 a4: wall time to the first token at each prompt length (KS0_K, default 512 and 3,900), three
// repeats, with the walker's own per-operation cost counters (internal/cost: each operation's wall time and bytes) for the
// prefill pass printed as one JSON line per repeat.
func TestKS0_prefill(t *testing.T) {
	ks := ks0Ints(t, "KS0_K", []int{512, 3900})
	ks0Each(t, func(t *testing.T, name string, m *Model, prompt func(int) []int) {
		ks0Drain(t, m, prompt(128), 1)
		for _, k := range ks {
			ids := prompt(k)
			for r := 1; r <= 3; r++ {
				c := cost.New()
				t0 := time.Now()
				out, g := m.Generate(cost.WithCounter(context.Background(), c), ids, 1, SamplingParams{Temperature: 0})
				for range out {
				}
				wall := time.Since(t0)
				if g.err != nil {
					t.Fatalf("generate: %v", g.err)
				}
				rep := c.Report()
				js, err := json.Marshal(rep.Prefill)
				if err != nil {
					t.Fatal(err)
				}
				fmt.Fprintf(os.Stderr, "KS0 PREFILL %s K=%d rep=%d ttft_ms=%.1f cost=%s\n", name, k, r, float64(wall.Microseconds())/1000, js)
			}
		}
	})
}

// TestKS9_actFanoutPrefillBitIdentical checks that the activation fan-out changes no prefill logit: each selected KS0 model
// prefills the same prompt (KS0_K, default 512) with cpuengine.ActivationFanoutEnabled off and on, and every logit is compared
// with !=. The fan-out splits an elementwise loop, so any difference is a bug.
func TestKS9_actFanoutPrefillBitIdentical(t *testing.T) {
	ks := ks0Ints(t, "KS0_K", []int{512})
	orig := cpuengine.ActivationFanoutEnabled
	defer func() { cpuengine.ActivationFanoutEnabled = orig }()
	ks0Each(t, func(t *testing.T, name string, m *Model, prompt func(int) []int) {
		for _, k := range ks {
			ids := prompt(k)
			run := func(on bool) []float32 {
				cpuengine.ActivationFanoutEnabled = on
				lg, err := m.prefillLogits(context.Background(), ids, m.NewCache(k+8))
				if err != nil {
					t.Fatalf("prefill fanout=%v: %v", on, err)
				}
				return append([]float32(nil), lg...)
			}
			off, on := run(false), run(true)
			if len(off) != len(on) {
				t.Fatalf("%s K=%d: %d logits off, %d on", name, k, len(off), len(on))
			}
			differ := 0
			for i := range off {
				if off[i] != on[i] {
					differ++
				}
			}
			fmt.Fprintf(os.Stderr, "KS9 ACTFANOUT BITIDENT %s K=%d logits=%d differ=%d\n", name, k, len(off), differ)
			if differ != 0 {
				t.Errorf("%s K=%d: %d of %d prefill logits differ with the activation fan-out on", name, k, differ, len(off))
			}
		}
	})
}

// TestKS0_widthSweepLanes is KS0 b on nobara: the DECODE SPLIT at each matmul fan-out width (KS0_WIDTHS, default 32 down to 1 and back
// up), widths interleaved on one loaded model so drift cannot pose as a curve, at each depth in KS0_DEPTHS (default 128).
func TestKS0_widthSweepLanes(t *testing.T) {
	down := ks0Ints(t, "KS0_WIDTHS", []int{32, 24, 16, 12, 8, 4, 2, 1})
	widths := append([]int{}, down...)
	for i := len(down) - 1; i >= 0; i-- {
		widths = append(widths, down[i])
	}
	depths := ks0Ints(t, "KS0_DEPTHS", []int{128})
	defer linalg.SetParallelWidth(0)
	ks0Each(t, func(t *testing.T, name string, m *Model, prompt func(int) []int) {
		ks0Drain(t, m, prompt(128), 8)
		for _, d := range depths {
			ids := prompt(d)
			for _, w := range widths {
				linalg.SetParallelWidth(w)
				fmt.Fprintf(os.Stderr, "KS0 WIDTH %s depth=%d width=%d start=%s\n", name, d, w, time.Now().Format(time.RFC3339))
				ks0Drain(t, m, ids, 24)
			}
			linalg.SetParallelWidth(0)
		}
	})
}

// TestKS0_bytes is the bytes half of KS0 a3 and a4, untimed: the walker's cost counters (internal/cost) over 8 decode tokens
// at each depth in KS0_DEPTHS (default 128 and 3,900), printed per phase as JSON, so each component's bytes per token
// (weights, KV, registers) come from the loaded storage of every weight kind.
func TestKS0_bytes(t *testing.T) {
	depths := ks0Ints(t, "KS0_DEPTHS", []int{128, 3900})
	ks0Each(t, func(t *testing.T, name string, m *Model, prompt func(int) []int) {
		for _, d := range depths {
			c := cost.New()
			out, g := m.Generate(cost.WithCounter(context.Background(), c), prompt(d), 8, SamplingParams{Temperature: 0})
			for range out {
			}
			if g.err != nil {
				t.Fatalf("generate: %v", g.err)
			}
			js, err := json.Marshal(c.Report())
			if err != nil {
				t.Fatal(err)
			}
			fmt.Fprintf(os.Stderr, "KS0 BYTES %s depth=%d report=%s\n", name, d, js)
		}
	})
}

// TestKS0_attnWidth is KS0 b's attention arm: the DECODE SPLIT at one head-parallel fan-out cap (KS0_ATTN_CAP), set before the
// process-wide attention pool is built, so a sweep over caps runs this once per cap in its own process. One prefill and 72
// greedy tokens at each depth in KS0_DEPTHS (default 3,900): a prompt this long costs minutes to prefill on the CPU.
func TestKS0_attnWidth(t *testing.T) {
	caps := ks0Ints(t, "KS0_ATTN_CAP", nil)
	if len(caps) != 1 {
		t.Skip("set KS0_ATTN_CAP to one cap (one process per cap: the pool is sized at its first use)")
	}
	cpuengine.SetAttnWorkerCapForTest(caps[0])
	depths := ks0Ints(t, "KS0_DEPTHS", []int{3900})
	ks0Each(t, func(t *testing.T, name string, m *Model, prompt func(int) []int) {
		ks0Drain(t, m, prompt(128), 8)
		for _, d := range depths {
			fmt.Fprintf(os.Stderr, "KS0 DECODE %s depth=%d rep=1 attncap=%d start=%s\n", name, d, caps[0], time.Now().Format(time.RFC3339))
			ks0Drain(t, m, prompt(d), 72)
		}
	})
}
