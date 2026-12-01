//go:build darwin && goinfer_testhooks

package metal

import (
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"
	"unsafe"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/tokenizer"

	"github.com/townsendmerino/goinfer/internal/app/loadflags"
	"github.com/townsendmerino/goinfer/internal/guard/swapguard"
	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"
	"github.com/townsendmerino/goinfer/internal/runtime/modelload"
	"github.com/townsendmerino/goinfer/internal/runtime/moecache"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"golang.org/x/sys/unix"
)

// TestQwen35_35B_pagedRuns is the at-scale payoff run for the GENERIC Metal expert pager — the
// qwen3_5_moe twin of TestGemma4_26B_pagedRuns, and the measurement the "Metal expert streaming"
// front had never had. Qwen3.5-35B-A3B: nE=256, topK=8, 40 MoE layers, 22.1 GB of int4 weights on
// a 16 GB box, so the expert set cannot be resident and paging is not an optimization but the only
// way the model runs at all.
//
// WHAT THIS MEASURES AND WHAT IT DOES NOT. Steady-state decode rate through the pager, plus the staging decomposition (how
// much of a token is expert I/O). It is NOT a peer comparison: no Ollama/llama.cpp arm runs here, and the CPU-paged figure
// this lane once quoted came from another session on another path, so no ratio against it is computed. The rule this run was
// written against, before it produced a number, is ~/goinfer-bench-logs/PREREGISTERED-qwen35-metal-paging.md.
//
// DECODE IS GREEDY SELF-FEEDING (argmax -> next token), not a random token walk. Routing locality
// is the whole mechanism under test: a random-ID sequence would destroy the temporal expert reuse
// that real decode has, and would understate the pager. Seeded from a fixed token so the
// trajectory is deterministic.
//
// STEADY STATE IS THE POINT. The first tokens are dominated by cold page-in and by the pool still
// filling (with 32 slots and topK=8, no eviction can happen until token 5), so early tokens are
// unrepresentatively fast on reuse and unrepresentatively slow on I/O. The reported rate is the
// MEDIAN over the last two thirds; p90 is reported alongside because paging has a heavy right tail
// that a mean would launder.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags goinfer_testhooks ./metal/ -run TestQwen35_35B_pagedRuns -v -timeout 60m
func TestQwen35_35B_pagedRuns(t *testing.T) {
	testgate.RequireHeavy(t)
	giw := modelPath("Qwen3.5-35B-A3B-Q4_K_M.int4.giw")
	if _, err := os.Stat(giw); err != nil {
		t.Skipf("no 35B .giw (%s)", giw)
	}
	// Guard the bench-surface rule: a run off the archive (5400 rpm SMR, or the SMB mount) returns a
	// plausible WRONG number instead of erroring. Fail loudly rather than record a void row.
	if strings.HasPrefix(giw, "/Volumes/") || strings.HasPrefix(giw, "/srv/models") {
		t.Fatalf("model path %s is an ARCHIVE path, not a bench surface — any row measured here is void", giw)
	}
	N := 32
	if v := os.Getenv("GOINFER_PAGED_N"); v != "" {
		N, _ = strconv.Atoi(v)
	}
	ntok := 120
	if v := os.Getenv("GOINFER_PAGED_TOKENS"); v != "" {
		ntok, _ = strconv.Atoi(v)
	}
	t.Setenv("GOINFER_METAL_MOE_SLOTS", strconv.Itoa(N))
	preadOn := os.Getenv("GOINFER_MOE_PREAD") != "0"

	rssMB := func() int {
		out, err := exec.Command("ps", "-o", "rss=", "-p", strconv.Itoa(os.Getpid())).Output()
		if err != nil {
			return -1
		}
		kb, _ := strconv.Atoi(strings.TrimSpace(string(out)))
		return kb / 1024
	}
	rusage := func() (int64, int64) {
		var ru syscall.Rusage
		_ = syscall.Getrusage(syscall.RUSAGE_SELF, &ru)
		return int64(ru.Majflt), int64(ru.Minflt)
	}
	// Progress to stderr, not t.Logf: t.Logf buffers until the test returns, which cannot tell a
	// slow run from a hung one. Long-test rule.
	say := func(f string, a ...any) {
		fmt.Fprintf(os.Stderr, "[35B %s] "+f+"\n", append([]any{time.Now().Format("15:04:05")}, a...)...)
	}

	say("ARM pread=%v slots=%d tokens=%d | loading %s", preadOn, N, ntok, giw)
	tLoad := time.Now()
	m, err := decoder.Load(giw, decoder.Options{Quant: "int4"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()
	say("loaded %.1fs rss=%d MB", time.Since(tLoad).Seconds(), rssMB())

	tBuild := time.Now()
	r, err := buildResident(m, metalCtxPlan{})
	if err != nil {
		t.Fatalf("buildResident (paged N=%d): %v — the 35B did not build", N, err)
	}
	defer r.Close()
	buildSecs := time.Since(tBuild).Seconds()
	if r.moe == nil || !r.moe.paged {
		t.Fatalf("expected a paged GENERIC MoE build (moe=%v)", r.moe)
	}
	nPaged := 0
	for l := range r.layers {
		if ml := r.layers[l].moe; ml != nil && ml.pool != nil {
			nPaged++
		}
	}
	rssBuilt := rssMB()
	say("PAGED BUILD OK %.1fs: nE=%d topK=%d slots=%d, %d/%d paged MoE layers, stagePread wired=%v, rss=%d MB",
		buildSecs, r.moe.nE, r.moe.k, r.moe.slots, nPaged, r.nL, r.moe.giwFile != nil, rssBuilt)

	// Assert the arm is the arm: a silent fallback to byte-copy would otherwise be reported as a
	// pread number. Checked again after decode via the pool counters.
	poolTotals := func() (stages, preads, hits, evict int, stageNs int64) {
		for l := range r.layers {
			if ml := r.layers[l].moe; ml != nil && ml.pool != nil {
				stages += ml.pool.stages
				preads += ml.pool.preads
				hits += ml.pool.hits
				evict += ml.pool.evictions
				stageNs += ml.pool.stageNanos
			}
		}
		return
	}

	// Warm-up token: cold-start page-in + first fill. Excluded from every statistic.
	tok := 7
	tWarm := time.Now()
	lg := r.ForwardEmb(m.EmbedResidentForTest(tok), 0)
	if lg == nil {
		t.Fatalf("warm-up token returned nil logits: %v", r.takeExecErr())
	}
	tok = argmaxF(lg)
	say("warm-up token %.2fs rss=%d MB", time.Since(tWarm).Seconds(), rssMB())

	s0, p0, h0, e0, sn0 := poolTotals()
	mj0, mn0 := rusage()
	times := make([]float64, 0, ntok)
	tRun := time.Now()
	for i := 1; i <= ntok; i++ {
		st := time.Now()
		lg = r.ForwardEmb(m.EmbedResidentForTest(tok), i)
		d := time.Since(st).Seconds()
		if lg == nil {
			t.Fatalf("token %d nil logits: %v", i, r.takeExecErr())
		}
		times = append(times, d)
		tok = argmaxF(lg)
		if i%20 == 0 {
			done := time.Since(tRun).Seconds()
			say("token %d/%d  last %.3fs  elapsed %.0fs  eta %.0fs  rss=%d MB",
				i, ntok, d, done, done/float64(i)*float64(ntok-i), rssMB())
		}
	}
	runSecs := time.Since(tRun).Seconds()
	mj1, mn1 := rusage()
	s1, p1, h1, e1, sn1 := poolTotals()

	stages, preads, hits, evict := s1-s0, p1-p0, h1-h0, e1-e0
	stageSecs := float64(sn1-sn0) / 1e9
	if preadOn && preads == 0 {
		t.Fatalf("pread arm ran %d stages but 0 preads — stagePread was NOT wired, so this is a "+
			"byte-copy number mislabelled as pread", stages)
	}
	if !preadOn && preads != 0 {
		t.Fatalf("byte-copy arm took the pread path %d times — arms are not separated", preads)
	}

	// Steady state = last two thirds. Median, plus p90 for the paging tail.
	cut := len(times) / 3
	tail := slices.Clone(times[cut:])
	slices.Sort(tail)
	q := func(p float64) float64 { return tail[min(int(p*float64(len(tail))), len(tail)-1)] }
	med, p10, p90 := q(0.50), q(0.10), q(0.90)
	early := 0.0
	for _, v := range times[:cut] {
		early += v
	}
	early /= float64(cut)

	say("=== RESULT (arm pread=%v, slots=%d) ===", preadOn, N)
	say("steady-state MEDIAN %.3f s/tok = %.3f tok/s   [p10 %.3f  p90 %.3f]  (last %d of %d tokens)",
		med, 1/med, p10, p90, len(tail), len(times))
	say("first-third mean %.3f s/tok = %.3f tok/s (warming: page cache + pool fill) — reported, never pooled",
		early, 1/early)
	say("whole run %.1fs for %d tokens = %.3f tok/s", runSecs, ntok, float64(ntok)/runSecs)
	say("staging: %d stages (%d pread) %d hits %d evictions | hit-rate %.1f%% | stage %.1fs = %.0f%% of decode",
		stages, preads, hits, evict, 100*float64(hits)/float64(hits+stages), stageSecs, 100*stageSecs/runSecs)
	say("faults over timed window: major %d (%.1f/stage) minor %d | rss %d MB",
		mj1-mj0, float64(mj1-mj0)/float64(max(stages, 1)), mn1-mn0, rssMB())
	t.Logf("35B paged steady-state %.3f tok/s (median), arm pread=%v slots=%d", 1/med, preadOn, N)
}

// TestQwen35_35B_cpuPagedBaseline is the DO-NOTHING ARM for the run above: the same checkpoint, box and session, decoded
// through the CPU expert pager (StreamWeights, decoder/moepaging.go) instead of the Metal one. Without it, "Metal paging is
// faster" would be a cross-session ratio against a number measured on another day, which can drift by multiples from machine
// load alone.
//
// IT LIVES IN metal/ AND USES NO METAL. That is deliberate: its only reason to exist is to be the baseline for the Metal
// number, and a baseline that drifts away from its comparand into another package (and another run) goes stale. Same helpers,
// same seed token, same greedy self-feeding trajectory, same token count.
//
// STILL NOT PER-TOKEN INTERLEAVED. It is an adjacent run, not a matched-pair one: the two pagers
// cannot share a process cheaply (the CPU arm wants a multi-GB budget while the Metal arm holds its
// slots). So it inherits session-level drift, and is reported as a same-day side-by-side rather
// than as a ratio with error bars. The pread A/B above IS matched — identical trajectory, identical
// stage/hit/eviction counts — which is why the pread claim is the strong one and this is context.
//
//	GOINFER_HEAVY_TESTS=1 go test -count=1 -tags goinfer_testhooks ./metal/ -run TestQwen35_35B_cpuPagedBaseline -v -timeout 60m
func TestQwen35_35B_cpuPagedBaseline(t *testing.T) {
	testgate.RequireHeavy(t)
	giw := modelPath("Qwen3.5-35B-A3B-Q4_K_M.int4.giw")
	if _, err := os.Stat(giw); err != nil {
		t.Skipf("no 35B .giw (%s)", giw)
	}
	budgetGB := 6.0 // matches the 6 GB kind-3 row (1.605 tok/s, 3-run avg)
	if v := os.Getenv("GOINFER_CPU_BUDGET_GB"); v != "" {
		budgetGB, _ = strconv.ParseFloat(v, 64)
	}
	ntok := 120
	if v := os.Getenv("GOINFER_PAGED_TOKENS"); v != "" {
		ntok, _ = strconv.Atoi(v)
	}
	say := func(f string, a ...any) {
		fmt.Fprintf(os.Stderr, "[35B-cpu %s] "+f+"\n", append([]any{time.Now().Format("15:04:05")}, a...)...)
	}

	say("CPU-paged arm: budget %.1f GB, %d tokens | loading %s", budgetGB, ntok, giw)
	tLoad := time.Now()
	m, err := decoder.Load(giw, decoder.Options{
		Quant: "int4", StreamWeights: true, WeightCacheBytes: int64(budgetGB * 1e9),
	})
	if err != nil {
		t.Fatalf("Load(stream-weights): %v", err)
	}
	defer m.Close()
	say("loaded %.1fs", time.Since(tLoad).Seconds())

	cache := m.NewCache(ntok + 8)
	tok := 7 // same seed as the Metal arm, so the trajectory is the same decode
	lg, err := m.ForwardForTest(tok, cache)
	if err != nil {
		t.Fatalf("warm-up forward: %v", err)
	}
	tok = argmaxF(lg)
	say("warm-up token done")

	times := make([]float64, 0, ntok)
	tRun := time.Now()
	for i := 1; i <= ntok; i++ {
		st := time.Now()
		lg, err = m.ForwardForTest(tok, cache)
		if err != nil {
			t.Fatalf("token %d: %v", i, err)
		}
		times = append(times, time.Since(st).Seconds())
		tok = argmaxF(lg)
		if i%20 == 0 {
			done := time.Since(tRun).Seconds()
			say("token %d/%d last %.3fs elapsed %.0fs eta %.0fs", i, ntok, times[len(times)-1], done, done/float64(i)*float64(ntok-i))
		}
	}
	runSecs := time.Since(tRun).Seconds()
	cut := len(times) / 3
	tail := slices.Clone(times[cut:])
	slices.Sort(tail)
	q := func(p float64) float64 { return tail[min(int(p*float64(len(tail))), len(tail)-1)] }
	med, p10, p90 := q(0.50), q(0.10), q(0.90)
	say("=== RESULT (CPU-paged, budget %.1f GB) ===", budgetGB)
	say("steady-state MEDIAN %.3f s/tok = %.3f tok/s  [p10 %.3f p90 %.3f] (last %d of %d)",
		med, 1/med, p10, p90, len(tail), len(times))
	say("whole run %.1fs for %d tokens = %.3f tok/s", runSecs, ntok, float64(ntok)/runSecs)
	t.Logf("35B CPU-paged steady-state %.3f tok/s (median), budget %.1f GB", 1/med, budgetGB)
}

// The MX harness on Metal (goinfer-notes, tasks/task-moe-expert-ideas-2026-11.md, MX4) is backend/cuda's TestMXCostMap for this
// backend's expert cache: the 35B loaded the way serve loads it with -backend metal -moe-cache-experts, its decode token split
// into phases from pagedProfile, and a speculative round's cost read from the layer-major prefill, the only multi-row pass a
// paged MoE has here. Every cell prints its box state as it starts, and an in-process tripwire ends the process when swap grows
// past the swap guard's threshold.
//
//	GOINFER_HEAVY_TESTS=1 go test -count=1 -timeout 40m -tags goinfer_testhooks -run '^TestMXCostMapMetal$' -v ./backend/metal/
//
// GOINFER_MX_MODEL names the .giw under the models directory (default qwen3.6-35b-a3b-int4.giw), GOINFER_MX_CTX the context
// (default 4096).

// mxMetalVoidLoad is the void rule's load term on an 8-core Mac: half its cores (docs/measurements/noise-registry.md §8).
const mxMetalVoidLoad = 4.0

func mxMetalEnv(name, def string) string {
	if v := os.Getenv(name); v != "" {
		return v
	}
	return def
}

type mxMetalRig struct {
	m    *decoder.Model
	a    *metalResident
	r    *resident
	tk   *tokenizer.Tokenizer
	tmpl *chat.Template
}

// mxLoad1 is the 1-minute load average from the vm.loadavg sysctl (three fixpt_t, then the long fscale at byte 16). It does
// not fork: a fork while the GPU holds wired pages can copy them (docs/measurements/m26-alias-fork-collapse-2026-09-24.md).
func mxLoad1() float64 {
	v, err := syscall.Sysctl("vm.loadavg")
	if err != nil {
		return -1
	}
	b := append([]byte(v), make([]byte, 24)...) // syscall.Sysctl drops one trailing NUL
	fscale := binary.LittleEndian.Uint64(b[16:24])
	if fscale == 0 {
		return -1
	}
	return float64(binary.LittleEndian.Uint32(b[0:4])) / float64(fscale)
}

// mxMacBox is a cell's box state at its start: the load average, goinfer's reclaimable and available readings, system swap,
// and this process's compressed pages and footprint.
func mxMacBox() (desc string, load1 float64, reclaimable int64) {
	load1 = mxLoad1()
	rd, _ := probe.Read()
	sw, _ := probe.SwapUsed()
	tv, _ := probe.ReadTask(os.Getpid())
	gib := func(b int64) float64 { return float64(b) / (1 << 30) }
	return fmt.Sprintf("load1 %.2f, reclaimable %.2f GiB, available %.2f GiB, swap used %d MB, this process compressed %d MB, footprint %.2f GiB",
		load1, gib(rd.Reclaimable), gib(rd.Available), sw>>20, tv.Compressed>>20, gib(tv.PhysFootprint)), load1, rd.Reclaimable
}

// mxArmSwapTripwire ends the process with status 3 when system swap, or this process's compressed pages (the per-process figure
// serve's swap guard watches on macOS), grow past swapguard.ThresholdBytes over their values at arming. It polls once a second;
// os.Exit rather than t.Fatal because the trip lands outside the test's goroutine. The returned func disarms it.
func mxArmSwapTripwire(t *testing.T) (stop func()) {
	t.Helper()
	limit, mb, on := swapguard.ThresholdBytes()
	if !on {
		t.Fatal("GOINFER_SWAP_GUARD=off: this harness does not run without its tripwire")
	}
	sys0, ok := probe.SwapUsed()
	if !ok {
		t.Fatal("system swap is unreadable: the tripwire cannot arm")
	}
	own0, ok := probe.ReadTask(os.Getpid())
	if !ok {
		t.Fatal("this process's task_vm_info is unreadable: the tripwire cannot arm")
	}
	fmt.Fprintf(os.Stderr, "[mx4] swap tripwire armed: system swap %d MB, this process compressed %d MB; trips at +%d MB on either\n",
		sys0>>20, own0.Compressed>>20, mb)
	done := make(chan struct{})
	go func() {
		tick := time.NewTicker(time.Second)
		defer tick.Stop()
		for {
			select {
			case <-done:
				return
			case <-tick.C:
			}
			sys, _ := probe.SwapUsed()
			own, _ := probe.ReadTask(os.Getpid())
			for _, c := range []struct {
				what  string
				delta int64
			}{{"system swap", sys - sys0}, {"this process's compressed pages", own.Compressed - own0.Compressed}} {
				if c.delta > limit {
					fmt.Fprintf(os.Stderr, "[mx4] SWAP TRIPWIRE at %s: %s grew %d MB over its baseline (limit %d MB); exiting\n",
						time.Now().Format("15:04:05"), c.what, c.delta>>20, mb)
					os.Exit(3)
				}
			}
		}
	}()
	return func() { close(done) }
}

// mxMetalLoad loads the MX model as serve does for -backend metal -moe-cache-experts (loadflags and modelload.Plan, serve's
// four KV sessions), its swap tripwire armed first, and fails unless the load took the paged generic-MoE Metal resident.
func mxMetalLoad(t *testing.T) *mxMetalRig {
	t.Helper()
	testgate.RequireHeavy(t)
	path := modelPath(mxMetalEnv("GOINFER_MX_MODEL", "qwen3.6-35b-a3b-int4.giw"))
	if strings.HasPrefix(path, "/Volumes/") || strings.HasPrefix(path, "/srv/models") {
		t.Fatalf("VOID: %s is an archive path, not local disk (docs/benchmarks.md, \"Model storage\")", path)
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no model at %s", path)
	}
	tk, err := modelload.Tokenizer(path)
	if err != nil {
		t.Fatalf("tokenizer from %s: %v", path, err)
	}
	tmpl, err := chat.Detect(chat.Meta{ChatTemplate: tk.ChatTemplate(), HasToken: tk.Has})
	if err != nil {
		t.Fatalf("chat template: %v", err)
	}
	tmpl = tmpl.WithThinking(chat.ThinkOff)
	t.Cleanup(mxArmSwapTripwire(t))
	flags := []string{"-backend", "metal", "-moe-cache-experts", "-ctx", mxMetalEnv("GOINFER_MX_CTX", "4096")}
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	f := loadflags.Register(fs, loadflags.Serve)
	if err := fs.Parse(flags); err != nil {
		t.Fatal(err)
	}
	if err := f.Validate(); err != nil {
		t.Fatal(err)
	}
	opts := loadflags.Resolve(*f, loadflags.Machine{Auto: decoder.AutoBackend()}, loadflags.Overrides{Serve: &loadflags.ServeLoad{KVSessions: 4}})
	pl, err := modelload.Plan(modelload.Request{Spec: path, Opts: opts})
	if err != nil {
		t.Fatal(err)
	}
	if pl.Build != "" {
		t.Fatalf("the load would build %s first; this harness loads the .giw as it stands", pl.Build)
	}
	box, _, _ := mxMacBox()
	fmt.Fprintf(os.Stderr, "[mx4] %s loading %s with %v (%s)\n", time.Now().Format("15:04:05"), pl.LoadPath, flags, box)
	t0 := time.Now()
	m, err := decoder.Load(pl.LoadPath, pl.Opts)
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	t.Cleanup(func() { m.Close() })
	dp := m.DecodePath()
	if !strings.HasPrefix(dp, "metal-resident") {
		t.Fatalf("the load declined the Metal expert cache: decode path %q (%s)", dp, m.ResidentDecline())
	}
	a, ok := m.ResidentForwardForTest().(*metalResident)
	if !ok || a.r.moe == nil || !a.r.moe.paged {
		t.Fatalf("decode path %q, but no paged generic-MoE Metal resident", dp)
	}
	r := a.r
	box, _, _ = mxMacBox()
	fmt.Fprintf(os.Stderr, "[mx4] loaded in %v: decode path %s, %d expert slots per layer, %d layers, top-%d of %d, pread %v (%s)\n",
		time.Since(t0).Round(time.Millisecond), dp, r.moe.slots, r.nL, r.moe.k, r.moe.nE, r.moe.giwFile != nil, box)
	return &mxMetalRig{m: m, a: a, r: r, tk: tk, tmpl: tmpl}
}

func (g *mxMetalRig) embs(ids []int) [][]float32 {
	e := make([][]float32, len(ids))
	for i, id := range ids {
		e[i] = slices.Clone(g.m.EmbedResidentForTest(id))
	}
	return e
}

// prefill runs the prompt from position 0 through the adapter's PrefillLast (a paged MoE's layer-major pass, which resets the
// recurrent state at position 0) and returns the first generated token.
func (g *mxMetalRig) prefill(t *testing.T, ids []int) int {
	t.Helper()
	lg, err := g.a.PrefillLast(context.Background(), g.embs(ids), 0)
	if err != nil {
		t.Fatalf("prefill: %v", err)
	}
	return argmaxF(lg)
}

// depthPrompt is backend/cuda's mxDepthPrompt: a chat prompt of about want tokens, an instruction over a prefix of a fixed repo
// document, so both boxes decode from the same token ids.
func (g *mxMetalRig) depthPrompt(t *testing.T, want int) []int {
	t.Helper()
	src, err := os.ReadFile(filepath.Join("..", "..", "docs", "completed", "task-moe-streaming.md"))
	if err != nil {
		t.Fatal(err)
	}
	text := string(src)
	n := len(text)
	for range 12 {
		ids, err := g.tk.Encode(g.tmpl.Render("", []chat.Turn{{Role: "user", Content: "Summarize the following engineering notes as a numbered list of findings.\n\n" + text[:n]}}), false)
		if err != nil {
			t.Fatalf("encode: %v", err)
		}
		if len(ids) <= want && len(ids) >= want-8 {
			return ids
		}
		n = min(int(float64(n)*float64(want-4)/float64(len(ids))), len(text))
	}
	t.Fatalf("no prompt of about %d tokens", want)
	return nil
}

// poolTotals sums the paged layers' expert-pool counters.
func (g *mxMetalRig) poolTotals() (stages, hits, preads int) {
	for l := range g.r.layers {
		if ml := g.r.layers[l].moe; ml != nil && ml.pool != nil {
			stages += ml.pool.stages
			hits += ml.pool.hits
			preads += ml.pool.preads
		}
	}
	return
}

// mxMetalProfLine is a cell's per-token phase split in ms, from pagedProfile's deltas over n tokens: phase 1 (mixer or attention
// plus the router, its wall including the wait for the previous layer's phase 2 when that is asynchronous), the route readback,
// staging the misses, phase 2 (the routed and shared experts), and the rest of the token's wall (the head, the embedding upload).
func mxMetalProfLine(p0, p1 pagedProfile, n int, wall time.Duration) string {
	ms := func(ns int64) float64 { return float64(ns) / 1e6 / float64(n) }
	d := func(a, b int64) int64 { return b - a }
	p1w, p1g := d(p0.p1WallNanos, p1.p1WallNanos), d(p0.p1GpuNanos, p1.p1GpuNanos)
	p1e, p1s := d(p0.p1EncNanos, p1.p1EncNanos), d(p0.p1SubNanos, p1.p1SubNanos)
	idx, st := d(p0.idxCoordNanos, p1.idxCoordNanos), d(p0.stageWallNanos, p1.stageWallNanos)
	p2w, p2g := d(p0.p2WallNanos, p1.p2WallNanos), d(p0.p2GpuNanos, p1.p2GpuNanos)
	p2e, p2s := d(p0.p2EncNanos, p1.p2EncNanos), d(p0.p2SubNanos, p1.p2SubNanos)
	dw := d(p0.denseWallNanos, p1.denseWallNanos)
	rest := wall.Nanoseconds() - p1w - idx - st - p2w - dw
	return fmt.Sprintf("p1 wall %.3f (gpu %.3f, encode %.3f, submit+wait %.3f) | idx %.3f | stage %.3f | p2 wall %.3f (gpu %.3f, encode %.3f, submit+wait %.3f) | dense %.3f | rest %.3f | token %.3f",
		ms(p1w), ms(p1g), ms(p1e), ms(p1s), ms(idx), ms(st), ms(p2w), ms(p2g), ms(p2e), ms(p2s), ms(dw), ms(rest), ms(wall.Nanoseconds()))
}

// TestMXCostMapMetal is MX4's cost map on this backend: at depth 128, a decode of 64 greedy tokens in two arms on one loaded
// model, "on" (shipped: phase 2 committed and not waited) and "sync" (phase 2 waited, so each phase's GPU time is its own),
// order on (warm-up, discarded), then on sync sync on twice. Every arm must generate the same tokens. Then the verify cost:
// speculative rounds of M = K+1 rows drafted by an oracle (the greedy continuation, so every row is accepted) through
// PrefillLast, K in 1, 3, 5 and back. That pass keeps no state to roll back a rejected draft with, so a verify here would
// cost at least what it reads.
func TestMXCostMapMetal(t *testing.T) {
	g := mxMetalLoad(t)
	r := g.r
	const decodeN = 64
	defer func(v bool) { pagedAsyncPhase2On = v }(pagedAsyncPhase2On)
	ids := g.depthPrompt(t, 128)
	sum := sha256.Sum256(fmt.Appendf(nil, "%v", ids))
	fmt.Fprintf(os.Stderr, "[mx4] depth 128: prompt of %d tokens, ids sha256 %x\n", len(ids), sum[:8])
	// settle waits up to 90 s for the load average to fall to the void line, then reports the box and whether the cell is void
	// (the load term, or under 2 GiB reclaimable with this load's memory already taken).
	settle := func() (string, bool) {
		for range 18 {
			if l := mxLoad1(); l >= 0 && l <= mxMetalVoidLoad {
				break
			}
			time.Sleep(5 * time.Second)
		}
		box, l1, recl := mxMacBox()
		return box, l1 > mxMetalVoidLoad || recl < 2<<30
	}
	voidTag := map[bool]string{true: " VOID", false: ""}
	type cell struct {
		arm  string
		wall time.Duration
		gen  []int
	}
	run := func(arm string) cell {
		for try := 0; ; try++ {
			box, void := settle()
			fmt.Fprintf(os.Stderr, "[mx4] %s cell arm=%s start: %s%s\n", time.Now().Format("15:04:05"), arm, box, voidTag[void])
			pagedAsyncPhase2On = arm == "on"
			tok := g.prefill(t, ids)
			s0, h0, pr0 := g.poolTotals()
			p0 := r.PagedProfile()
			c := cell{arm: arm, gen: []int{tok}}
			pos := len(ids)
			w := time.Now()
			for range decodeN {
				lg := r.ForwardEmb(slices.Clone(g.m.EmbedResidentForTest(tok)), pos)
				if lg == nil {
					t.Fatalf("decode at %d: %v", pos, r.takeExecErr())
				}
				tok = argmaxF(lg)
				pos++
				c.gen = append(c.gen, tok)
			}
			c.wall = time.Since(w)
			p1 := r.PagedProfile()
			s1, h1, pr1 := g.poolTotals()
			miss, hit := s1-s0, h1-h0
			fmt.Fprintf(os.Stderr, "[mx4] cell arm=%s: %d tokens %v, %.3f ms/tok (%.3f tok/s), hits %d misses %d (%.2f%% hit, %.2f misses/tok), %d preads%s\n",
				arm, decodeN, c.wall.Round(time.Millisecond), float64(c.wall.Microseconds())/1000/decodeN, decodeN/c.wall.Seconds(),
				hit, miss, 100*float64(hit)/float64(max(1, hit+miss)), float64(miss)/decodeN, pr1-pr0, voidTag[void])
			fmt.Fprintf(os.Stderr, "[mx4] PROF arm=%s ms/tok: %s\n", arm, mxMetalProfLine(p0, p1, decodeN, c.wall))
			if !void || try >= 1 {
				return c
			}
			fmt.Fprintf(os.Stderr, "[mx4] VOID cell arm=%s: listed above, re-run once\n", arm)
		}
	}
	run("on") // warm-up, discarded
	var cells []cell
	for _, arm := range []string{"on", "sync", "sync", "on", "on", "sync", "sync", "on"} {
		cells = append(cells, run(arm))
	}
	for _, c := range cells[1:] {
		if !slices.Equal(c.gen, cells[0].gen) {
			t.Errorf("arm %s generated a different sequence than arm %s", c.arm, cells[0].arm)
		}
	}
	var on, sync []time.Duration
	for _, c := range cells {
		if c.arm == "on" {
			on = append(on, c.wall)
		} else {
			sync = append(sync, c.wall)
		}
	}
	var ratios []string
	for i := range min(len(on), len(sync)) {
		ratios = append(ratios, fmt.Sprintf("%.3f", sync[i].Seconds()/on[i].Seconds()))
	}
	fmt.Fprintf(os.Stderr, "[mx4] sync/on per pair %v\n", ratios)

	ref := cells[0].gen
	pagedAsyncPhase2On = true
	verifyCell := func(K int) {
		box, void := settle()
		fmt.Fprintf(os.Stderr, "[mx4] %s verify K=%d start: %s%s\n", time.Now().Format("15:04:05"), K, box, voidTag[void])
		if first := g.prefill(t, ids); first != ref[0] {
			t.Fatalf("verify K=%d: prefill token %d, reference %d", K, first, ref[0])
		}
		pos, i := len(ids), 0 // ref[i] is the token at pos
		var wall time.Duration
		rounds, rows, off := 0, 0, 0
		s0, h0, _ := g.poolTotals()
		for i+K+1 < len(ref) {
			vin := g.embs(ref[i : i+K+1])
			w := time.Now()
			lg, err := g.a.PrefillLast(context.Background(), vin, pos)
			wall += time.Since(w)
			if err != nil {
				t.Fatalf("verify K=%d at %d: %v", K, pos, err)
			}
			if argmaxF(lg) != ref[i+K+1] {
				off++
			}
			rounds++
			rows += K + 1
			pos += K + 1
			i += K + 1
		}
		s1, h1, _ := g.poolTotals()
		miss, hit := s1-s0, h1-h0
		fmt.Fprintf(os.Stderr, "[mx4] VERIFY K=%d M=%d: %d rounds, %d rows, %.3f ms/round, %.3f ms/row, %.2f misses/round (%.2f%% hit), last row off the reference in %d rounds%s\n",
			K, K+1, rounds, rows, float64(wall.Microseconds())/1000/float64(rounds), float64(wall.Microseconds())/1000/float64(rows),
			float64(miss)/float64(rounds), 100*float64(hit)/float64(max(1, hit+miss)), off, voidTag[void])
	}
	for _, K := range []int{1, 3, 5, 5, 3, 1} {
		verifyCell(K)
	}
	run("on")
}

// MX7 (goinfer-notes, tasks/task-moe-expert-ideas-2026-11.md, § MX7) prices three changes to the expert cache's staging wait.
// GOINFER_MX_TRACE names MX1's route trace (route-trace.json.gz, goinfer-notes measurements/moe-expert-ideas-2026-11/raw).

// mx7Routes reads MX1's route trace: routes[prompt][token][layer] is that decode forward's top-k in rank order.
func mx7Routes(t *testing.T) (routes [][][][]int, k int) {
	t.Helper()
	path := os.Getenv("GOINFER_MX_TRACE")
	if path == "" {
		t.Skip("GOINFER_MX_TRACE names MX1's route-trace.json.gz")
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	zr, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Layers  int `json:"layers"`
		TopK    int `json:"top_k"`
		Prompts []struct {
			RouteTokens int    `json:"route_tokens"`
			RoutesB64   string `json:"routes_b64"`
		} `json:"prompts"`
	}
	if err := json.NewDecoder(zr).Decode(&meta); err != nil {
		t.Fatal(err)
	}
	for _, p := range meta.Prompts {
		raw, err := base64.StdEncoding.DecodeString(p.RoutesB64)
		if err != nil || len(raw) != p.RouteTokens*meta.Layers*meta.TopK {
			t.Fatalf("trace prompt: %d bytes, err %v", len(raw), err)
		}
		pr := make([][][]int, p.RouteTokens)
		for tk := range pr {
			pr[tk] = make([][]int, meta.Layers)
			for l := range pr[tk] {
				row := raw[(tk*meta.Layers+l)*meta.TopK:][:meta.TopK]
				for _, e := range row {
					pr[tk][l] = append(pr[tk][l], int(e))
				}
			}
		}
		routes = append(routes, pr)
	}
	return routes, meta.TopK
}

// mx7Pool is one layer's slot bookkeeping, replayed on the host by the pool's own policy (moecache.ClaimBatch).
type mx7Pool struct {
	slotExpert []int
	where      map[int]int
	lru        []int
}

func newMX7Pool(n int) *mx7Pool {
	p := &mx7Pool{slotExpert: make([]int, n), where: map[int]int{}}
	for i := range p.slotExpert {
		p.slotExpert[i] = -1
	}
	return p
}

func (p *mx7Pool) claim(ids []int) []moecache.BatchMiss {
	c, lru := moecache.ClaimBatch(ids, p.slotExpert, p.where, p.lru)
	p.lru = lru
	for _, ms := range c.Misses {
		p.where[ms.Expert] = ms.Slot
	}
	return c.Misses
}

// mx7Read is one pread of a miss's stage: n bytes at file offset off into dst.
type mx7Read struct {
	dst []byte
	off int64
}

// mx7Dest is where the bench's reads land: nil, the pool's own buffers at the claimed slot; else these 8 slots, reused.
type mx7Dest struct{ guW, dW, guS, dS []byte }

// mx7Spans returns the six reads that stage expert e of layer l into slot s, resolved as buildMoELayer's pread path resolves
// them (the nibbles of gate, up and down; their f16 scales), into the pool's own buffers, or into dst's slot s%8.
func mx7Spans(t *testing.T, g *mxMetalRig, l, e, s int, dst *mx7Dest) []mx7Read {
	pool := g.r.layers[l].moe.pool
	ex := &g.m.Weights().Layers[l].Experts[e]
	b32 := func(b Buffer) []byte {
		d := b.U32s()
		return unsafe.Slice((*byte)(unsafe.Pointer(&d[0])), len(d)*4)
	}
	b16 := func(b Buffer) []byte {
		d := b.U16s()
		return unsafe.Slice((*byte)(unsafe.Pointer(&d[0])), len(d)*2)
	}
	off := func(b []byte) int64 {
		o, ok := g.m.MmapByteOffset(b)
		if !ok {
			t.Fatalf("layer %d expert %d: a span is not in the .giw mapping", l, e)
		}
		return o
	}
	sb := func(s []uint16) []byte { return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), 2*len(s)) }
	gq, _, _, _ := ex.Gate.Int4F16()
	uq, _, _, _ := ex.Up.Int4F16()
	dq, _, _, _ := ex.Down.Int4F16()
	gs, us, ds := ex.Gate.Int4ScalesF16(), ex.Up.Int4ScalesF16(), ex.Down.Int4ScalesF16()
	guW, dW, guS, dS := b32(pool.guW), b32(pool.dW), b16(pool.guS), b16(pool.dS)
	if dst != nil {
		guW, dW, guS, dS, s = dst.guW, dst.dW, dst.guS, dst.dS, s%8
	}
	gu0, d0 := s*pool.nGuW*4, s*pool.nDW*4
	gus0, ds0 := s*pool.nGuS*2, s*pool.nDS*2
	return []mx7Read{
		{guW[gu0:][:len(gq)], off(gq)},
		{guW[gu0+len(gq):][:len(uq)], off(uq)},
		{dW[d0:][:len(dq)], off(dq)},
		{guS[gus0:][:2*len(gs)], off(sb(gs))},
		{guS[gus0+2*len(gs):][:2*len(us)], off(sb(us))},
		{dS[ds0:][:2*len(ds)], off(sb(ds))},
	}
}

// TestMX7ReadBench prices MX7's (c). A miss stream gives each decode token's misses per layer, and each layer's misses are read
// and waited for before the next layer's, as ensureResidentBatch does, with no decode; each layer is preceded by the decode's own
// gap, GOINFER_MX7_GAP_US (by default the MX4 cost map's token less its staging, over its 40 layers), so the reads keep a decode's
// duty cycle. The stream is MX1's routes through this box's cache (GOINFER_MX_TRACE; the pool's own LRU carried across prompts,
// GOINFER_MX7_PROMPTS of them after a warm-up prompt), or, with GOINFER_MX7_ROUTES, the routes TestMX7RoutePredict recorded
// here, replayed GOINFER_MX7_REPS times (one a warm-up) from the pool as that decode began, as the cost map's cells repeat one
// decode. GOINFER_MX7_ARMS lists the arms (default now,c2,c4,c8): "now" is the shipped read, six concurrent preads a miss on the
// model's own fd; "cN" splits every span into N concurrent pieces; "fd" gives every read in a batch its own fd; "nc" reads on
// an F_NOCACHE fd; "ncN" both. Arms alternate by token, A B C D D C B A, the pattern shifted one token a prompt. The reads land in
// 8 reused scratch slots unless GOINFER_MX7_DEST=pool (the pool's own slots; with no GPU work beside it, this tripped the
// tripwire on this process's compressed pages). Each prompt waits up to 90 s for the load average to settle, as the cost map's
// cells do, and a prompt that starts over the void line is listed and not counted.
//
//	GOINFER_HEAVY_TESTS=1 GOINFER_MX_TRACE=<route-trace.json.gz> go test -count=1 -timeout 30m -tags goinfer_testhooks -run '^TestMX7ReadBench$' -v ./backend/metal/
func TestMX7ReadBench(t *testing.T) {
	var routes [][][][]int
	var snap []*mx7Pool
	if path := os.Getenv("GOINFER_MX7_ROUTES"); path != "" {
		b, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		var rec struct {
			Layers int     `json:"layers"`
			TopK   int     `json:"top_k"`
			Real   [][]int `json:"real"`
			Pools  []struct {
				SlotExpert []int `json:"slot_expert"`
				LRU        []int `json:"lru"`
			} `json:"pools"`
		}
		if err := json.Unmarshal(b, &rec); err != nil {
			t.Fatal(err)
		}
		pr := make([][][]int, len(rec.Real))
		for tk, row := range rec.Real {
			for l := range rec.Layers {
				pr[tk] = append(pr[tk], row[l*rec.TopK:(l+1)*rec.TopK])
			}
		}
		reps, _ := strconv.Atoi(mxMetalEnv("GOINFER_MX7_REPS", "9"))
		for range reps {
			routes = append(routes, pr)
		}
		for _, pj := range rec.Pools {
			p := &mx7Pool{slotExpert: pj.SlotExpert, where: map[int]int{}, lru: pj.LRU}
			for s, e := range pj.SlotExpert {
				if e >= 0 {
					p.where[e] = s
				}
			}
			snap = append(snap, p)
		}
	} else {
		routes, _ = mx7Routes(t)
		nP, _ := strconv.Atoi(mxMetalEnv("GOINFER_MX7_PROMPTS", "8"))
		if nP+1 > len(routes) {
			t.Fatalf("%d prompts asked, the trace has %d", nP, len(routes))
		}
		routes = routes[:nP+1]
	}
	g := mxMetalLoad(t)
	r := g.r
	gapUS, _ := strconv.Atoi(mxMetalEnv("GOINFER_MX7_GAP_US", "1463"))
	gap := time.Duration(gapUS) * time.Microsecond
	path := r.moe.giwFile.Name()
	open := func(nocache bool) int {
		f, err := os.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { f.Close() })
		if nocache {
			if _, err := unix.FcntlInt(f.Fd(), unix.F_NOCACHE, 1); err != nil {
				t.Fatal(err)
			}
		}
		return int(f.Fd())
	}
	shipped := int(r.moe.giwFile.Fd())
	var dst *mx7Dest
	if mxMetalEnv("GOINFER_MX7_DEST", "scratch") != "pool" {
		p0 := r.layers[0].moe.pool
		dst = &mx7Dest{make([]byte, 8*p0.nGuW*4), make([]byte, 8*p0.nDW*4), make([]byte, 8*p0.nGuS*2), make([]byte, 8*p0.nDS*2)}
		for _, b := range [][]byte{dst.guW, dst.dW, dst.guS, dst.dS} {
			for i := range b {
				b[i] = 1
			}
		}
	}
	type arm struct {
		name  string
		split int
		fds   []int
	}
	var arms []arm
	for name := range strings.SplitSeq(mxMetalEnv("GOINFER_MX7_ARMS", "now,c2,c4,c8"), ",") {
		a := arm{name: name, split: 1, fds: []int{shipped}}
		rest := name
		switch {
		case name == "now":
			rest = ""
		case strings.HasPrefix(name, "nc"):
			a.fds, rest = []int{open(true)}, name[2:]
		case strings.HasPrefix(name, "fd"):
			a.fds, rest = nil, name[2:]
			for range 48 {
				a.fds = append(a.fds, open(false))
			}
		case strings.HasPrefix(name, "c"):
			rest = name[1:]
		default:
			t.Fatalf("unknown arm %q", name)
		}
		if rest != "" {
			n, err := strconv.Atoi(rest)
			if err != nil || n < 1 {
				t.Fatalf("arm %q", name)
			}
			a.split = n
		}
		arms = append(arms, a)
	}
	if len(arms) != 4 {
		t.Fatalf("four arms, for the A B C D D C B A order; got %d", len(arms))
	}
	order := []int{0, 1, 2, 3, 3, 2, 1, 0}
	type acc struct {
		bytes, misses, batches int64
		wall                   time.Duration
		byN                    [9]struct {
			n    int64
			wall time.Duration
		}
	}
	tot := make([]acc, len(arms))
	var hist [9]int64 // layer batches by miss count, over the counted prompts
	readBatch := func(a arm, l int, ms []moecache.BatchMiss) (int64, time.Duration) {
		pool := r.layers[l].moe.pool
		var bytes int64
		var reads []mx7Read
		for _, m := range ms {
			slot := m.Slot
			if dst != nil {
				slot = m.Index
			}
			for _, sp := range mx7Spans(t, g, l, m.Expert, slot, dst) {
				bytes += int64(len(sp.dst))
				piece := (len(sp.dst) + a.split - 1) / a.split
				piece = (piece + 16383) &^ 16383
				for o := 0; o < len(sp.dst); o += piece {
					n := min(piece, len(sp.dst)-o)
					reads = append(reads, mx7Read{sp.dst[o:][:n], sp.off + int64(o)})
				}
			}
		}
		var wg sync.WaitGroup
		var errs atomic.Int64
		w := time.Now()
		if dst == nil && a.name == "now" {
			for _, m := range ms {
				wg.Go(func() { pool.stageInto(m.Expert, m.Slot) })
			}
		} else {
			for j, rd := range reads {
				fd := a.fds[j%len(a.fds)]
				wg.Go(func() {
					if preadFull(fd, rd.dst, rd.off) != nil {
						errs.Add(1)
					}
				})
			}
		}
		wg.Wait()
		d := time.Since(w)
		if errs.Load() > 0 {
			t.Fatalf("%d preads failed", errs.Load())
		}
		return bytes, d
	}
	pools := make([]*mx7Pool, r.nL)
	for l := range pools {
		pools[l] = newMX7Pool(r.moe.slots)
	}
	for p := range routes {
		for range 18 {
			if l := mxLoad1(); l >= 0 && l <= mxMetalVoidLoad {
				break
			}
			time.Sleep(5 * time.Second)
		}
		if snap != nil {
			for l := range pools {
				pools[l] = snap[l].clone()
			}
		}
		box, l1, recl := mxMacBox()
		void := l1 > mxMetalVoidLoad || recl < 2<<30
		warm := p == 0
		fmt.Fprintf(os.Stderr, "[mx7] %s prompt %d/%d (gap %v a layer) start%s: %s%s\n", time.Now().Format("15:04:05"), p, len(routes)-1, gap,
			map[bool]string{true: " (warm-up, arm now)", false: ""}[warm], box, voidTag(void))
		pt := make([]acc, len(arms))
		for tk, tok := range routes[p] {
			if tk%32 == 0 {
				box, _, _ := mxMacBox()
				fmt.Fprintf(os.Stderr, "[mx7]   %s prompt %d token %d: %s\n", time.Now().Format("15:04:05"), p, tk, box)
			}
			ai := order[(tk+p)%len(order)]
			if warm {
				ai = 0
			}
			for l := range r.nL {
				ms := pools[l].claim(tok[l])
				if !warm && !void {
					hist[len(ms)]++
				}
				time.Sleep(gap)
				if len(ms) == 0 {
					continue
				}
				b, d := readBatch(arms[ai], l, ms)
				a := &pt[ai]
				a.bytes += b
				a.misses += int64(len(ms))
				a.batches++
				a.wall += d
				a.byN[len(ms)].n++
				a.byN[len(ms)].wall += d
			}
		}
		for i, a := range pt {
			if a.misses == 0 {
				continue
			}
			fmt.Fprintf(os.Stderr, "[mx7]   prompt %d arm %-4s: %6d misses, %8.1f MB in %8.1f ms: %.3f GB/s, %.3f ms a miss%s\n", p, arms[i].name,
				a.misses, float64(a.bytes)/1e6, float64(a.wall.Microseconds())/1e3, float64(a.bytes)/a.wall.Seconds()/1e9,
				float64(a.wall.Microseconds())/1e3/float64(a.misses), voidTag(void))
			if warm || void {
				continue
			}
			tt := &tot[i]
			tt.bytes += a.bytes
			tt.misses += a.misses
			tt.batches += a.batches
			tt.wall += a.wall
			for n := range a.byN {
				tt.byN[n].n += a.byN[n].n
				tt.byN[n].wall += a.byN[n].wall
			}
		}
	}
	for i, a := range tot {
		fmt.Fprintf(os.Stderr, "[mx7] TOTAL arm %-4s: %d misses in %d layer batches, %.1f MB in %.1f ms: r = %.3f GB/s, %.3f ms a miss\n",
			arms[i].name, a.misses, a.batches, float64(a.bytes)/1e6, float64(a.wall.Microseconds())/1e3,
			float64(a.bytes)/a.wall.Seconds()/1e9, float64(a.wall.Microseconds())/1e3/float64(max(1, a.misses)))
		var sn []string
		for n := 1; n < len(a.byN); n++ {
			if a.byN[n].n > 0 {
				sn = append(sn, fmt.Sprintf("S(%d)=%.3f ms x%d", n, float64(a.byN[n].wall.Microseconds())/1e3/float64(a.byN[n].n), a.byN[n].n))
			}
		}
		fmt.Fprintf(os.Stderr, "[mx7]   arm %s by misses in the batch: %s\n", arms[i].name, strings.Join(sn, ", "))
	}
	var hs []string
	var all int64
	for _, c := range hist {
		all += c
	}
	for n, c := range hist {
		hs = append(hs, fmt.Sprintf("%d:%.4f", n, float64(c)/float64(max(1, all))))
	}
	fmt.Fprintf(os.Stderr, "[mx7] layer batches by miss count (share of %d): %s\n", all, strings.Join(hs, " "))
}

func voidTag(v bool) string {
	if v {
		return " VOID"
	}
	return ""
}

// prefetch applies expertPool.prefetchAsync's claim policy to a guessed route: an expert neither held nor already claimed takes
// the least recent slot, unless that slot holds another guessed expert, at most len(slots)-1 claims; finishPrefetch then marks
// them held. It returns the experts claimed.
func (p *mx7Pool) prefetch(ids []int) []int {
	want := map[int]bool{}
	for _, e := range ids {
		want[e] = true
	}
	claimed := map[int]bool{}
	var out []int
	for _, e := range ids {
		if _, ok := p.where[e]; ok || claimed[e] || len(out) >= len(p.slotExpert)-1 {
			continue
		}
		s := moecache.PickSlot(p.slotExpert, p.lru)
		if old := p.slotExpert[s]; old >= 0 {
			if want[old] {
				continue
			}
			delete(p.where, old)
		}
		p.slotExpert[s] = e
		p.lru = moecache.TouchSlot(p.lru, s)
		claimed[e] = true
		out = append(out, e)
	}
	for _, e := range out {
		for s, x := range p.slotExpert {
			if x == e {
				p.where[e] = s
			}
		}
	}
	return out
}

func (p *mx7Pool) clone() *mx7Pool {
	return &mx7Pool{slices.Clone(p.slotExpert), maps.Clone(p.where), slices.Clone(p.lru)}
}

// mx7Cell is one decode cell of TestMX7RoutePredict: its tokens, its per-token routes (real and predicted, [token][layer*k]),
// each layer's pool as the decode began, and its profile and stage count.
type mx7Cell struct {
	probe      bool
	gen        []int
	real, pred [][]int
	pools      []*mx7Pool
	p0, p1     pagedProfile
	wall       time.Duration
	stages     int
}

// TestMX7RoutePredict prices MX7's (b): the 35B at depth 128 (the cost map's prompt), decoded greedily in cells off, on, on,
// off, where "on" sets the route probe: each layer's own router also runs on the residual the layer before it left, and both
// routes are recorded. Every cell must generate the same tokens and stage the same misses. From an "on" cell, a host replay
// of its routes through the pool as the decode began (moecache.ClaimBatch, the pool's policy) must reproduce the measured
// stage count; then q, the share of each layer's misses the predicted route names, and the same replay with prefetchAsync's
// policy applied to each predicted route before its layer stages. GOINFER_MX7_DECODE tokens a cell (default 128);
// GOINFER_MX7_OUT, when set, receives the routes, the pools and the per-layer counts as JSON.
//
//	GOINFER_HEAVY_TESTS=1 go test -count=1 -timeout 30m -tags goinfer_testhooks -run '^TestMX7RoutePredict$' -v ./backend/metal/
func TestMX7RoutePredict(t *testing.T) {
	g := mxMetalLoad(t)
	r := g.r
	mo := r.moe
	for l := range r.nL {
		if r.layers[l].moe == nil || r.layers[l].moe.pool == nil {
			t.Fatalf("layer %d is not paged: the probe's layer-to-layer prediction assumes every layer is", l)
		}
	}
	decodeN, _ := strconv.Atoi(mxMetalEnv("GOINFER_MX7_DECODE", "128"))
	ids := g.depthPrompt(t, 128)
	sum := sha256.Sum256(fmt.Appendf(nil, "%v", ids))
	fmt.Fprintf(os.Stderr, "[mx7] depth 128: prompt of %d tokens, ids sha256 %x; %d decode tokens a cell\n", len(ids), sum[:8], decodeN)
	probe := &moeRouteProbe{pred: NewBufferUint32s(r.d, make([]uint32, r.nL*mo.k)), real: make([]int, r.nL*mo.k)}
	defer func() { mo.routeProbe = nil }()
	settle := func() (string, bool) {
		for range 18 {
			if l := mxLoad1(); l >= 0 && l <= mxMetalVoidLoad {
				break
			}
			time.Sleep(5 * time.Second)
		}
		box, l1, recl := mxMacBox()
		return box, l1 > mxMetalVoidLoad || recl < 2<<30
	}
	run := func(on bool) *mx7Cell {
		box, void := settle()
		fmt.Fprintf(os.Stderr, "[mx7] %s cell probe=%v start: %s%s\n", time.Now().Format("15:04:05"), on, box, voidTag(void))
		c := &mx7Cell{probe: on}
		mo.routeProbe = nil
		tok := g.prefill(t, ids)
		for l := range r.nL {
			pl := r.layers[l].moe.pool
			c.pools = append(c.pools, &mx7Pool{slices.Clone(pl.slotExpert), maps.Clone(pl.where), slices.Clone(pl.lru)})
		}
		if on {
			probe.rec = func(real, pred []int) {
				c.real = append(c.real, real)
				c.pred = append(c.pred, pred)
			}
			mo.routeProbe = probe
		}
		s0, _, _ := g.poolTotals()
		c.p0 = r.PagedProfile()
		c.gen = []int{tok}
		pos := len(ids)
		w := time.Now()
		for range decodeN {
			lg := r.ForwardEmb(slices.Clone(g.m.EmbedResidentForTest(tok)), pos)
			if lg == nil {
				t.Fatalf("decode at %d: %v", pos, r.takeExecErr())
			}
			tok = argmaxF(lg)
			pos++
			c.gen = append(c.gen, tok)
		}
		c.wall = time.Since(w)
		mo.routeProbe = nil
		c.p1 = r.PagedProfile()
		s1, _, _ := g.poolTotals()
		c.stages = s1 - s0
		fmt.Fprintf(os.Stderr, "[mx7] cell probe=%v: %d tokens %v, %.3f ms/tok, %d misses (%.2f a token)%s\n", on, decodeN,
			c.wall.Round(time.Millisecond), float64(c.wall.Microseconds())/1000/float64(decodeN), c.stages, float64(c.stages)/float64(decodeN), voidTag(void))
		fmt.Fprintf(os.Stderr, "[mx7] PROF probe=%v ms/tok: %s\n", on, mxMetalProfLine(c.p0, c.p1, decodeN, c.wall))
		return c
	}
	cells := []*mx7Cell{run(false), run(true), run(true), run(false)}
	for _, c := range cells[1:] {
		if !slices.Equal(c.gen, cells[0].gen) || c.stages != cells[0].stages {
			t.Fatalf("a probe=%v cell generated or staged differently from the first cell (stages %d vs %d)", c.probe, c.stages, cells[0].stages)
		}
	}
	if !slices.EqualFunc(cells[1].real, cells[2].real, slices.Equal) || !slices.EqualFunc(cells[1].pred, cells[2].pred, slices.Equal) {
		t.Fatal("the two probe cells recorded different routes")
	}
	c := cells[1]
	k := mo.k
	// Replay A: the pool as it ran. It must reproduce the cell's own stage count.
	type layerRow struct{ N0, N1, P, U, Named int }
	rows := make([][]layerRow, len(c.real)) // [token][layer]
	pa := make([]*mx7Pool, r.nL)
	pb := make([]*mx7Pool, r.nL)
	for l := range r.nL {
		pa[l], pb[l] = c.pools[l].clone(), c.pools[l].clone()
	}
	var m0, named, named0, m0l0 int
	var wrong int // predicted experts neither held nor routed: the reads a wrong guess adds, before eviction effects
	var pB, uB, m1 int
	for tk := range c.real {
		rows[tk] = make([]layerRow, r.nL)
		for l := range r.nL {
			real := c.real[tk][l*k : (l+1)*k]
			pred := c.pred[tk][l*k : (l+1)*k]
			held := func(e int) bool { _, ok := pa[l].where[e]; return ok }
			for _, e := range pred {
				if !held(e) && !slices.Contains(real, e) {
					wrong++
				}
			}
			ms := pa[l].claim(real)
			n := 0
			for _, x := range ms {
				if slices.Contains(pred, x.Expert) {
					n++
				}
			}
			if l == 0 {
				m0l0 += len(ms)
				named0 += n
			} else {
				m0 += len(ms)
				named += n
			}
			// Replay B: prefetchAsync's policy on the predicted route, then the real claim.
			got := pb[l].prefetch(pred)
			msB := pb[l].claim(real)
			u := 0
			for _, e := range got {
				if slices.Contains(real, e) {
					u++
				}
			}
			pB += len(got)
			uB += u
			m1 += len(msB)
			rows[tk][l] = layerRow{N0: len(ms), N1: len(msB), P: len(got), U: u, Named: n}
		}
	}
	nT := len(c.real)
	if m0+m0l0 != c.stages {
		t.Fatalf("replay A staged %d misses, the cell %d: the replay does not reproduce the pool", m0+m0l0, c.stages)
	}
	fmt.Fprintf(os.Stderr, "[mx7] replay A reproduces the cell: %d misses over %d tokens (%.2f a token)\n", c.stages, nT, float64(c.stages)/float64(nT))
	fmt.Fprintf(os.Stderr, "[mx7] q, layers 1-%d predicted from the layer before: %d of %d misses named = %.4f; layer 0 from the embedding: %d of %d = %.4f; all layers %.4f\n",
		r.nL-1, named, m0, float64(named)/float64(max(1, m0)), named0, m0l0, float64(named0)/float64(max(1, m0l0)), float64(named+named0)/float64(max(1, m0+m0l0)))
	fmt.Fprintf(os.Stderr, "[mx7] w, predicted experts neither held nor routed: %.2f a token\n", float64(wrong)/float64(nT))
	fmt.Fprintf(os.Stderr, "[mx7] replay B (prefetchAsync on each predicted route): prefetch reads %.2f a token (used %.2f, wasted %.2f); misses left %.2f a token against %.2f; reads in all %.2f a token; misses the prefetch caused (e) %.2f a token\n",
		float64(pB)/float64(nT), float64(uB)/float64(nT), float64(pB-uB)/float64(nT), float64(m1)/float64(nT), float64(m0+m0l0)/float64(nT),
		float64(pB+m1)/float64(nT), float64(m1-(m0+m0l0-uB))/float64(nT))
	var on, off []float64
	for _, x := range cells {
		v := float64(x.p1.p2GpuNanos-x.p0.p2GpuNanos) / 1e6 / float64(decodeN)
		if x.probe {
			on = append(on, v)
		} else {
			off = append(off, v)
		}
	}
	fmt.Fprintf(os.Stderr, "[mx7] phase 2 GPU ms a token: probe off %v, on %v\n", off, on)
	if out := os.Getenv("GOINFER_MX7_OUT"); out != "" {
		type poolJ struct {
			SlotExpert []int `json:"slot_expert"`
			LRU        []int `json:"lru"`
		}
		var pj []poolJ
		for _, p := range c.pools {
			pj = append(pj, poolJ{p.slotExpert, p.lru})
		}
		b, err := json.Marshal(map[string]any{"layers": r.nL, "top_k": k, "slots": mo.slots, "prompt_sha256": fmt.Sprintf("%x", sum[:8]),
			"gen": c.gen, "real": c.real, "pred": c.pred, "pools": pj, "rows": rows})
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(out, b, 0o644); err != nil {
			t.Fatal(err)
		}
		fmt.Fprintf(os.Stderr, "[mx7] wrote %s (%d bytes)\n", out, len(b))
	}
}

// TestMX8WaitSplit prices MX8 (goinfer-notes, tasks/task-moe-expert-ideas-2026-11.md, § MX8): each paged layer's waited phase 1,
// split with the command buffers' GPU timestamps against the host clock they report in (CLOCK_UPTIME_RAW): launch (the host
// committing the previous layer's phase 2 to the GPU starting it), gap (that phase 2's GPU end to phase 1's GPU start) and tail
// (phase 1's GPU end to the host back from the wait), with phase 1's encode between the two commits. W, the wait less both
// buffers' GPU time, is launch + gap + tail less that encode. The cost map's prompt at depth 128, GOINFER_MX7_DECODE (default 64)
// tokens a cell, four cells; every cell must generate the same tokens.
//
//	GOINFER_HEAVY_TESTS=1 go test -count=1 -timeout 30m -tags goinfer_testhooks -run '^TestMX8WaitSplit$' -v ./backend/metal/
func TestMX8WaitSplit(t *testing.T) {
	g := mxMetalLoad(t)
	r := g.r
	defer func() { r.moe.waitProbe = nil }()
	decodeN, _ := strconv.Atoi(mxMetalEnv("GOINFER_MX7_DECODE", "64"))
	ids := g.depthPrompt(t, 128)
	var ts unix.Timespec
	if err := unix.ClockGettime(unix.CLOCK_UPTIME_RAW, &ts); err != nil {
		t.Fatal(err)
	}
	go0, raw0 := time.Now(), ts.Nano()
	raw := func(x time.Time) float64 { return float64(raw0+x.Sub(go0).Nanoseconds()) / 1e6 } // ms on CLOCK_UPTIME_RAW
	type agg struct {
		n                              int
		launch, gap, tail, enc, w, gpu float64
	}
	var afterStage, afterNone, first agg
	var gen0 []int
	for c, tries := 0, 0; c < 4 && tries < 8; tries++ {
		for range 18 {
			if l := mxLoad1(); l >= 0 && l <= mxMetalVoidLoad {
				break
			}
			time.Sleep(5 * time.Second)
		}
		box, l1, recl := mxMacBox()
		void := l1 > mxMetalVoidLoad || recl < 2<<30
		fmt.Fprintf(os.Stderr, "[mx8] %s cell %d start: %s%s\n", time.Now().Format("15:04:05"), c, box, voidTag(void))
		r.moe.waitProbe = nil
		tok := g.prefill(t, ids)
		var waits []moeWait
		r.moe.waitProbe = func(ws []moeWait) { waits = append(waits, ws...) }
		gen := []int{tok}
		pos := len(ids)
		w0 := time.Now()
		for range decodeN {
			lg := r.ForwardEmb(slices.Clone(g.m.EmbedResidentForTest(tok)), pos)
			if lg == nil {
				t.Fatalf("decode at %d: %v", pos, r.takeExecErr())
			}
			tok = argmaxF(lg)
			pos++
			gen = append(gen, tok)
		}
		wall := time.Since(w0)
		r.moe.waitProbe = nil
		if gen0 == nil {
			gen0 = gen
		} else if !slices.Equal(gen, gen0) {
			t.Fatalf("cell %d generated a different sequence", c)
		}
		if void {
			fmt.Fprintf(os.Stderr, "[mx8] VOID cell %d: listed, not counted, re-run\n", c)
			continue
		}
		c++
		var cs agg
		for _, w := range waits {
			g1s, g1e := w.p1.GPUStart()*1e3, w.p1.GPUEnd()*1e3
			tail := raw(w.p1Wake) - g1e
			if w.p2 == nil {
				first.n++
				first.launch += g1s - raw(w.p1Commit)
				first.tail += tail
				continue
			}
			g2s, g2e := w.p2.GPUStart()*1e3, w.p2.GPUEnd()*1e3
			a := agg{n: 1, launch: g2s - raw(w.p2Commit), gap: g1s - g2e, tail: tail, enc: raw(w.p1Commit) - raw(w.p2Commit),
				gpu: (g1e - g1s) + (g2e - g2s)}
			a.w = raw(w.p1Wake) - raw(w.p1Commit) - a.gpu
			dst := &afterNone
			if w.prevMisses > 0 {
				dst = &afterStage
			}
			for _, d := range []*agg{dst, &cs} {
				d.n++
				d.launch += a.launch
				d.gap += a.gap
				d.tail += a.tail
				d.enc += a.enc
				d.w += a.w
				d.gpu += a.gpu
			}
		}
		n := float64(cs.n)
		fmt.Fprintf(os.Stderr, "[mx8] cell %d: %.3f ms/tok; %d waits after a phase 2, a wait: launch %.4f, gap %.4f, tail %.4f, encode %.4f, W %.4f, GPU %.4f ms\n",
			c-1, float64(wall.Microseconds())/1e3/float64(decodeN), cs.n, cs.launch/n, cs.gap/n, cs.tail/n, cs.enc/n, cs.w/n, cs.gpu/n)
	}
	cells := 4 * float64(decodeN)
	for _, x := range []struct {
		name string
		a    agg
	}{{"after staging", afterStage}, {"after a layer with no miss", afterNone}} {
		n := float64(x.a.n)
		fmt.Fprintf(os.Stderr, "[mx8] waits %s: %.2f a token; launch %.4f, gap %.4f, tail %.4f, encode %.4f, W %.4f, GPU %.4f ms a wait\n",
			x.name, n/cells, x.a.launch/n, x.a.gap/n, x.a.tail/n, x.a.enc/n, x.a.w/n, x.a.gpu/n)
	}
	all := agg{n: afterStage.n + afterNone.n, launch: afterStage.launch + afterNone.launch, gap: afterStage.gap + afterNone.gap,
		tail: afterStage.tail + afterNone.tail, enc: afterStage.enc + afterNone.enc, w: afterStage.w + afterNone.w}
	n := float64(all.n)
	fmt.Fprintf(os.Stderr, "[mx8] all waits after a phase 2: %.2f a token; launch %.4f, gap %.4f, tail %.4f, encode %.4f, W %.4f ms a wait; W a token %.3f ms\n",
		n/cells, all.launch/n, all.gap/n, all.tail/n, all.enc/n, all.w/n, all.w/cells)
	fmt.Fprintf(os.Stderr, "[mx8] the first paged layer's wait: %.2f a token; launch %.4f, tail %.4f ms\n", float64(first.n)/cells, first.launch/float64(max(1, first.n)), first.tail/float64(max(1, first.n)))
}

// TestMX7HitsFirstAB times MX7 (a) (goinfer-notes, tasks/task-moe-expert-ideas-2026-11.md, § MX7): a layer's routed experts
// ahead of its first miss, and the gated shared expert's own compute, committed before the misses are read ("on", the shipped
// decode) against every miss read first ("off", moeResident.stageBeforeHits). At GOINFER_MX7_DEPTH (default 128) tokens of the
// cost map's prompt, GOINFER_MX7_DECODE (default 64) greedy tokens a cell, one warm-up cell, then 10 pairs in the order on off
// off on, repeated. Each cell prefills afresh, so every cell starts from the same pool. Every cell must generate the same tokens
// and stage the same misses; a cell that starts over the void line is listed and re-run once.
//
//	GOINFER_HEAVY_TESTS=1 go test -count=1 -timeout 60m -tags goinfer_testhooks -run '^TestMX7HitsFirstAB$' -v ./backend/metal/
func TestMX7HitsFirstAB(t *testing.T) {
	g := mxMetalLoad(t)
	r := g.r
	defer func() { r.moe.stageBeforeHits = false }()
	depth, _ := strconv.Atoi(mxMetalEnv("GOINFER_MX7_DEPTH", "128"))
	decodeN, _ := strconv.Atoi(mxMetalEnv("GOINFER_MX7_DECODE", "64"))
	ids := g.depthPrompt(t, depth)
	sum := sha256.Sum256(fmt.Appendf(nil, "%v", ids))
	fmt.Fprintf(os.Stderr, "[mx7a] depth %d: prompt of %d tokens, ids sha256 %x; %d decode tokens a cell\n", depth, len(ids), sum[:8], decodeN)
	// settle starts the next cell at once when the load is under the void line. Over it, it waits for the load, reading one word
	// of every page of the expert pools between checks: an idle process's pool pages are what macOS compresses under other
	// memory load, and a cell would page them back in on the clock.
	settle := func() (string, bool) {
		for w := time.Now(); time.Since(w) < 90*time.Second; {
			if l := mxLoad1(); l >= 0 && l <= mxMetalVoidLoad {
				break
			}
			mxWarmPools(r)
			time.Sleep(250 * time.Millisecond)
		}
		box, l1, recl := mxMacBox()
		return box, l1 > mxMetalVoidLoad || recl < 2<<30
	}
	vt := map[bool]string{true: " VOID", false: ""}
	type cell struct {
		arm    string
		wall   time.Duration
		gen    []int
		misses int
		early  int64
	}
	run := func(arm string) cell {
		for try := 0; ; try++ {
			box, void := settle()
			fmt.Fprintf(os.Stderr, "[mx7a] %s cell arm=%s start: %s%s\n", time.Now().Format("15:04:05"), arm, box, vt[void])
			r.moe.stageBeforeHits = arm == "off"
			pf := time.Now()
			tok := g.prefill(t, ids)
			pfw := time.Since(pf)
			s0, _, _ := g.poolTotals()
			p0 := r.PagedProfile()
			c := cell{arm: arm, gen: []int{tok}}
			pos := len(ids)
			w := time.Now()
			for range decodeN {
				lg := r.ForwardEmb(slices.Clone(g.m.EmbedResidentForTest(tok)), pos)
				if lg == nil {
					t.Fatalf("decode at %d: %v", pos, r.takeExecErr())
				}
				tok = argmaxF(lg)
				pos++
				c.gen = append(c.gen, tok)
			}
			c.wall = time.Since(w)
			p1 := r.PagedProfile()
			s1, _, _ := g.poolTotals()
			c.misses, c.early = s1-s0, p1.p2EarlyExps-p0.p2EarlyExps
			fmt.Fprintf(os.Stderr, "[mx7a] cell arm=%s: prefill %v; %d tokens %v, %.3f ms/tok, %d misses, %d early buffers with %d routed experts%s\n",
				arm, pfw.Round(time.Millisecond), decodeN, c.wall.Round(time.Millisecond), float64(c.wall.Microseconds())/1000/float64(decodeN),
				c.misses, p1.p2EarlyBufs-p0.p2EarlyBufs, c.early, vt[void])
			fmt.Fprintf(os.Stderr, "[mx7a] PROF arm=%s ms/tok: %s\n", arm, mxMetalProfLine(p0, p1, decodeN, c.wall))
			endBox, _, _ := mxMacBox()
			fmt.Fprintf(os.Stderr, "[mx7a] %s cell arm=%s end: %s\n", time.Now().Format("15:04:05"), arm, endBox)
			if !void || try >= 1 {
				return c
			}
			fmt.Fprintf(os.Stderr, "[mx7a] VOID cell arm=%s: listed above, re-run once\n", arm)
		}
	}
	run("on") // warm-up, discarded
	order := []string{"on", "off", "off", "on"}
	var cells []cell
	for i := range 20 {
		cells = append(cells, run(order[i%4]))
	}
	for _, c := range cells[1:] {
		if !slices.Equal(c.gen, cells[0].gen) || c.misses != cells[0].misses {
			t.Fatalf("arm %s generated or staged differently from arm %s (misses %d vs %d)", c.arm, cells[0].arm, c.misses, cells[0].misses)
		}
	}
	var ratios []float64
	faster := 0
	for i := 0; i+1 < len(cells); i += 2 {
		on, off := cells[i], cells[i+1]
		if on.arm != "on" {
			on, off = off, on
		}
		ratio := off.wall.Seconds() / on.wall.Seconds()
		ratios = append(ratios, ratio)
		if ratio > 1 {
			faster++
		}
	}
	sorted := slices.Clone(ratios)
	slices.Sort(sorted)
	var rs []string
	for _, x := range ratios {
		rs = append(rs, fmt.Sprintf("%.4f", x))
	}
	fmt.Fprintf(os.Stderr, "[mx7a] depth %d: off/on per pair %s; on faster in %d of %d pairs; median %.4f\n", depth, strings.Join(rs, " "), faster, len(ratios), (sorted[4]+sorted[5])/2)
}

// mxWarmSink keeps mxWarmPools' reads from being optimized away.
var mxWarmSink uint32

// mxWarmPools reads one word of every 16 KiB page of each paged layer's expert pool, so the pages stay active while a harness waits.
func mxWarmPools(r *resident) {
	var x uint32
	for l := range r.layers {
		ml := r.layers[l].moe
		if ml == nil || ml.pool == nil {
			continue
		}
		p := ml.pool
		for _, w := range [][]uint32{p.guW.U32s(), p.dW.U32s()} {
			for i := 0; i < len(w); i += 4096 {
				x += w[i]
			}
		}
		for _, h := range [][]uint16{p.guS.U16s(), p.dS.U16s()} {
			for i := 0; i < len(h); i += 8192 {
				x += uint32(h[i])
			}
		}
	}
	mxWarmSink += x
}
