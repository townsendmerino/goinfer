//go:build goinfer_testhooks

package decoder

import (
	"cmp"
	"context"
	"fmt"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/internal/cost"
	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestKS0_attribution is the CPU per-component attribution: for each model and prompt depth, one generation with the cost
// counter on, printing per operation and phase the ms per token, the bytes per token and the GB/s, plus the time to first
// token and the decode wall per token. A prompt of depth d is also a prefill pass at K = d, so the depths 128, 512 and 3,900
// give decode at 128 and 3,900 and prefill at 512 and 3,900 from one list. With GOINFER_DECODE_TIMING=1 the DECODE SPLIT
// lines add the MLP's inner split (gate+up, activation, down) for the decode window.
//
// Lines go to stdout as they happen, so run with -v. Settings, all optional:
//
//	KS0_MODELS  name=path=quant,… (default: the Qwen2.5-Coder 0.5B and 1.5B at int4 and phi3-mini at q4k, as the peer rows)
//	KS0_DEPTHS  prompt depths (default 128,512,3900)
//	KS0_DECODE  decode tokens per generation (default 24)
//	KS0_REPS    generations per depth (default 3)
//	KS0_ATTN_CAP  attention fan-out cap for the process, prefill and decode (default: the build's own)
//
//	GOINFER_MEASURE_TESTS=1 GOINFER_DECODE_TIMING=1 go test -tags goinfer_testhooks ./decoder/ -run TestKS0_attribution -v -timeout 40m
func TestKS0_attribution(t *testing.T) {
	testgate.RequireMeasure(t)
	type mcase struct{ name, path, quant string }
	models := []mcase{
		{"0.5B", "$HOME/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf", "int4"},
		{"1.5B", "$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf", "int4"},
		{"phi3-mini", "$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf", "q4k"},
	}
	if s := os.Getenv("KS0_MODELS"); s != "" {
		models = nil
		for spec := range strings.SplitSeq(s, ",") {
			f := strings.Split(spec, "=")
			if len(f) != 3 {
				t.Fatalf("KS0_MODELS entry %q: want name=path=quant", spec)
			}
			models = append(models, mcase{f[0], f[1], f[2]})
		}
	}
	ints := func(env string, def []int) []int {
		s := os.Getenv(env)
		if s == "" {
			return def
		}
		var out []int
		for f := range strings.SplitSeq(s, ",") {
			v, err := strconv.Atoi(strings.TrimSpace(f))
			if err != nil || v <= 0 {
				t.Fatalf("%s: bad entry %q", env, f)
			}
			out = append(out, v)
		}
		return out
	}
	depths := ints("KS0_DEPTHS", []int{128, 512, 3900})
	decodeN := ints("KS0_DECODE", []int{24})[0]
	reps := ints("KS0_REPS", []int{3})[0]
	if attnCap := ints("KS0_ATTN_CAP", []int{0})[0]; attnCap > 0 {
		cpuengine.SetAttnWorkerCapForTest(attnCap)
	}
	start := time.Now()
	say := func(format string, a ...any) {
		fmt.Printf("KS0 %7.1fs "+format+"\n", append([]any{time.Since(start).Seconds()}, a...)...)
	}
	say("GOMAXPROCS=%d GOARCH=%s depths=%v decode=%d reps=%d decodeTiming=%v", runtime.GOMAXPROCS(0), runtime.GOARCH, depths,
		decodeN, reps, decodeTiming)

	for mi, mc := range models {
		path := os.ExpandEnv(mc.path)
		if _, err := os.Stat(path); err != nil {
			t.Errorf("%s: no checkpoint at %s", mc.name, path)
			continue
		}
		say("model %d/%d %s: loading %s at %s", mi+1, len(models), mc.name, path, mc.quant)
		m, err := Load(path, Options{Backend: "cpu", Quant: mc.quant})
		if err != nil {
			t.Errorf("%s: load: %v", mc.name, err)
			continue
		}
		tk, err := tokenizer.LoadGGUF(path)
		if err != nil {
			m.Close()
			t.Fatalf("%s: tokenizer: %v", mc.name, err)
		}
		maxD := slices.Max(depths)
		ids, err := tk.Encode("Continue this text. "+strings.Repeat(" the", maxD+64), true)
		if err != nil || len(ids) < maxD {
			m.Close()
			t.Fatalf("%s: encode: %d tokens, err %v", mc.name, len(ids), err)
		}
		// One short generation first, discarded: page in the weights and warm the scratch.
		out, g := m.Generate(context.Background(), ids[:32], 4, SamplingParams{Temperature: 0})
		for range out {
		}
		if g.err != nil {
			m.Close()
			t.Fatalf("%s: warm-up: %v", mc.name, g.err)
		}
		for _, d := range depths {
			for rep := range reps {
				c := cost.New()
				t0 := time.Now()
				var first time.Time
				n := 0
				out, g := m.Generate(cost.WithCounter(context.Background(), c), ids[:d], decodeN, SamplingParams{Temperature: 0})
				for range out {
					if n == 0 {
						first = time.Now()
					}
					n++
				}
				end := time.Now()
				if g.err != nil {
					t.Errorf("%s depth %d: %v", mc.name, d, g.err)
					break
				}
				ttft := first.Sub(t0)
				decWall := 0.0
				if n > 1 {
					decWall = float64(end.Sub(first).Microseconds()) / 1000 / float64(n-1)
				}
				say("%s %s depth=%d rep=%d: ttft %.1f ms, decode wall %.2f ms/tok over %d tokens", mc.name, mc.quant, d, rep, ks0Ms(ttft), decWall, n)
				r := c.Report()
				ks0PrintPhase(say, mc.name, d, rep, "prefill", r.Prefill)
				ks0PrintPhase(say, mc.name, d, rep, "decode", r.Decode)
				if decodeTiming {
					s := lastDecodeSplit
					say("%s depth=%d rep=%d SPLIT fwd %.2f | qkv %.2f core %.2f o %.2f | gate+up %.2f act %.2f down %.2f | head %.2f ms/tok",
						mc.name, d, rep, s.fwd, s.qkv, s.core, s.o, s.gu, s.act, s.down, s.head)
				}
			}
		}
		m.Close()
	}
	say("done")
}

func ks0Ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }

// ks0PrintPhase prints one phase's report per operation, slowest first: ms and MB per token, GB/s read, and the share of the
// phase's counted time.
func ks0PrintPhase(say func(string, ...any), model string, depth, rep int, phase string, p *cost.PhaseReport) {
	if p == nil {
		say("%s depth=%d rep=%d %s: not counted", model, depth, rep, phase)
		return
	}
	tok := float64(max(p.Tokens, 1))
	say("%s depth=%d rep=%d %s: tokens %d, counted %.2f ms/tok, read %.1f MB/tok, %.1f GB/s overall", model, depth, rep, phase,
		p.Tokens, float64(p.Totals.TimeNs)/1e6/tok, float64(p.Totals.BytesRead)/1e6/tok, ks0GBps(p.Totals))
	names := slices.Collect(func(yield func(string) bool) {
		for k := range p.Ops {
			if !yield(k) {
				return
			}
		}
	})
	slices.SortFunc(names, func(a, b string) int { return cmp.Compare(p.Ops[b].TimeNs, p.Ops[a].TimeNs) })
	for _, k := range names {
		o := p.Ops[k]
		say("%s depth=%d rep=%d %s op=%-12s calls %6d  %8.3f ms/tok  %8.2f MB/tok  %6.1f GB/s  %5.1f%%", model, depth, rep, phase, k,
			o.Calls, float64(o.TimeNs)/1e6/tok, float64(o.BytesRead)/1e6/tok, ks0GBps(o), 100*float64(o.TimeNs)/float64(max(p.Totals.TimeNs, 1)))
	}
}

func ks0GBps(c cost.Counts) float64 {
	if c.TimeNs == 0 {
		return 0
	}
	return float64(c.BytesRead) / float64(c.TimeNs)
}

// TestKS0_widthSweep is the fan-out width sweep per lane: one loaded model, the same decode window at matmul widths
// (linalg.SetParallelWidth, numerically inert by contract) in an up-then-down order so drift cannot pose as a curve, each
// window's DECODE SPLIT printed per lane (q/k/v, o, gate+up, activation, down, LM head; the attention core's own fan-out is
// the constant cpuengine.MaxAttnWorkers and is not swept). Needs GOINFER_DECODE_TIMING=1. KS0_MODELS and KS0_DECODE as in
// TestKS0_attribution; KS0_WIDTHS (default 8,6,4,2,1,1,2,4,6,8) and KS0_DEPTHS (default 128) select the cells.
//
//	GOINFER_MEASURE_TESTS=1 GOINFER_DECODE_TIMING=1 go test -tags goinfer_testhooks ./decoder/ -run TestKS0_widthSweep -v -timeout 30m
func TestKS0_widthSweep(t *testing.T) {
	testgate.RequireMeasure(t)
	if !decodeTiming {
		t.Skip("set GOINFER_DECODE_TIMING=1 so the DECODE SPLIT lanes fill")
	}
	widths := []int{8, 6, 4, 2, 1, 1, 2, 4, 6, 8}
	if s := os.Getenv("KS0_WIDTHS"); s != "" {
		widths = nil
		for f := range strings.SplitSeq(s, ",") {
			v, err := strconv.Atoi(f)
			if err != nil {
				t.Fatalf("KS0_WIDTHS: %q", f)
			}
			widths = append(widths, v)
		}
	}
	depths := []int{128}
	if s := os.Getenv("KS0_DEPTHS"); s != "" {
		depths = nil
		for f := range strings.SplitSeq(s, ",") {
			v, _ := strconv.Atoi(f)
			depths = append(depths, v)
		}
	}
	decodeN := 16
	if v, err := strconv.Atoi(os.Getenv("KS0_DECODE")); err == nil && v > 0 {
		decodeN = v
	}
	models := [][3]string{
		{"0.5B", "$HOME/models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf", "int4"},
		{"1.5B", "$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf", "int4"},
		{"phi3-mini", "$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf", "q4k"},
	}
	if s := os.Getenv("KS0_MODELS"); s != "" {
		models = nil
		for spec := range strings.SplitSeq(s, ",") {
			f := strings.Split(spec, "=")
			if len(f) != 3 {
				t.Fatalf("KS0_MODELS entry %q: want name=path=quant", spec)
			}
			models = append(models, [3]string{f[0], f[1], f[2]})
		}
	}
	start := time.Now()
	say := func(format string, a ...any) {
		fmt.Printf("KS0W %7.1fs "+format+"\n", append([]any{time.Since(start).Seconds()}, a...)...)
	}
	defer linalg.SetParallelWidth(0)
	for _, mc := range models {
		path := os.ExpandEnv(mc[1])
		m, err := Load(path, Options{Backend: "cpu", Quant: mc[2]})
		if err != nil {
			t.Errorf("%s: load: %v", mc[0], err)
			continue
		}
		tk, err := tokenizer.LoadGGUF(path)
		if err != nil {
			m.Close()
			t.Fatalf("%s: tokenizer: %v", mc[0], err)
		}
		ids, err := tk.Encode("Continue this text. "+strings.Repeat(" the", slices.Max(depths)+64), true)
		if err != nil {
			m.Close()
			t.Fatal(err)
		}
		out, g := m.Generate(context.Background(), ids[:32], 4, SamplingParams{Temperature: 0})
		for range out {
		}
		if g.err != nil {
			m.Close()
			t.Fatalf("%s: warm-up: %v", mc[0], g.err)
		}
		for _, d := range depths {
			for i, w := range widths {
				linalg.SetParallelWidth(w)
				out, g := m.Generate(context.Background(), ids[:d], decodeN, SamplingParams{Temperature: 0})
				for range out {
				}
				if g.err != nil {
					t.Errorf("%s width %d: %v", mc[0], w, g.err)
					break
				}
				s := lastDecodeSplit
				say("%s %s depth=%d step=%d/%d width=%d: fwd %.2f | qkv %.2f core %.2f o %.2f | gate+up %.2f act %.2f down %.2f | head %.2f ms/tok",
					mc[0], mc[2], d, i+1, len(widths), w, s.fwd, s.qkv, s.core, s.o, s.gu, s.act, s.down, s.head)
			}
		}
		linalg.SetParallelWidth(0)
		m.Close()
	}
}
