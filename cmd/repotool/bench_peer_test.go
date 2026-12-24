package main

import (
	"bytes"
	"encoding/binary"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// ---- ABBA (test_bench_peer_abba.py) -----------------------------------------------------------

func TestBenchPeer_ABBA(t *testing.T) {
	base := []bpPlanItem{
		{Phase: "A", Engine: "goinfer", Backend: "cuda", Model: "1.5B", Depth: 128, Config: "greedy"},
		{Phase: "A", Engine: "ollama", Backend: "cuda", Model: "1.5B", Depth: 128, Config: "greedy"},
		{Phase: "A", Engine: "llamacpp", Backend: "cuda", Model: "1.5B", Depth: 128, Config: "greedy"},
	}
	t.Run("off keeps plan and adds no block", func(t *testing.T) {
		got := bpABBAPlan(base, 0)
		if len(got) != 3 {
			t.Fatalf("len = %d, want 3", len(got))
		}
		for _, p := range got {
			if p.Block != nil {
				t.Fatalf("expected nil block, got %d", *p.Block)
			}
		}
	})
	t.Run("quads mirror and group", func(t *testing.T) {
		got := bpABBAPlan(base, 2)
		if len(got) != 12 {
			t.Fatalf("len = %d, want 12", len(got))
		}
		wantEngs := []string{"goinfer", "ollama", "llamacpp", "llamacpp", "ollama", "goinfer",
			"goinfer", "ollama", "llamacpp", "llamacpp", "ollama", "goinfer"}
		wantBlocks := []int{0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3}
		seen := map[bpCellKey]bool{}
		for i, p := range got {
			if p.Engine != wantEngs[i] || p.Block == nil || *p.Block != wantBlocks[i] {
				t.Fatalf("item %d = (%s, %v), want (%s, %d)", i, p.Engine, p.Block, wantEngs[i], wantBlocks[i])
			}
			if seen[p.Key()] {
				t.Fatalf("duplicate key %+v", p.Key())
			}
			seen[p.Key()] = true
		}
	})
	t.Run("unpaired phases pass through", func(t *testing.T) {
		withD := append(append([]bpPlanItem(nil), base...), bpPlanItem{Phase: "D", Engine: "goinfer", Backend: "embed", Model: "embed", Depth: 128, Config: "greedy"})
		got := bpABBAPlan(withD, 1)
		last := got[len(got)-1]
		if last.Phase != "D" || last.Block != nil {
			t.Fatalf("last = %+v, want phase D with nil block", last)
		}
	})
}

// ---- Bench disk (test_bench_peer_benchdisk.py) ------------------------------------------------

func TestBenchPeer_BenchDisk(t *testing.T) {
	models := map[string][2]string{
		"1.5B": {"/home/u/models/q15.gguf", "q15"},
		"M35":  {"/srv/models/m35.gguf", "m35"},
		"M26":  {"/home/u/models/m26.gguf", "m26"},
	}
	moe := map[string]string{
		"M26": "/Volumes/archive/m26.giw",
	}
	t.Run("unselected archive model does not block", func(t *testing.T) {
		paths := bpSelectedBenchPaths([]string{"1.5B"}, false, "/srv/models/vision", models, moe)
		if err := bpCheckBenchDisk(paths); err != nil {
			t.Fatalf("unexpected refusal: %v", err)
		}
	})
	t.Run("selected archive model refuses", func(t *testing.T) {
		paths := bpSelectedBenchPaths([]string{"M35"}, false, "", models, moe)
		if err := bpCheckBenchDisk(paths); err == nil {
			t.Fatalf("expected refusal for /srv/models")
		}
	})
	t.Run("selected moe own bundle checked", func(t *testing.T) {
		paths := bpSelectedBenchPaths([]string{"M26"}, false, "", models, moe)
		if err := bpCheckBenchDisk(paths); err == nil {
			t.Fatalf("expected refusal for /Volumes/archive")
		}
	})
	t.Run("vision checkpoint checked when phase E is on", func(t *testing.T) {
		paths := bpSelectedBenchPaths([]string{"1.5B"}, true, "/srv/models/gemma-3-4b-it", models, moe)
		if err := bpCheckBenchDisk(paths); err == nil {
			t.Fatalf("expected refusal for archive vision checkpoint")
		}
	})
}

// ---- Decode path (test_bench_peer_decodepath.py) ----------------------------------------------

func TestBenchPeer_DecodePath(t *testing.T) {
	dir := t.TempDir()
	logPath := filepath.Join(dir, "serve.log")
	first := "boot\ndecode path: cuda-resident (q4k)\n"
	second := "reload\ndecode path: cpu (int8int8) - requested metal -> running on cpu\n"
	if err := os.WriteFile(logPath, []byte(first+second), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := bpDecodePathSince(logPath, 0); !strings.HasPrefix(got, "cpu (int8int8)") {
		t.Fatalf("bpDecodePathSince(0) = %q", got)
	}
	if got := bpDecodePathSince(logPath, int64(len(first))); !strings.HasPrefix(got, "cpu (int8int8)") {
		t.Fatalf("bpDecodePathSince(offset) = %q", got)
	}
	if got := bpDecodePathSince(filepath.Join(dir, "missing.log"), 0); got != "" {
		t.Fatalf("missing log = %q, want empty", got)
	}
	if msg := bpDecodePathMismatch("cpu (int8int8) - requested metal -> running on cpu", "metal"); msg == "" {
		t.Fatalf("expected GPU cell on CPU to be refused")
	}
	if msg := bpDecodePathMismatch("metal-resident (int8int8)", "metal"); msg != "" {
		t.Fatalf("unexpected refusal for resident metal: %s", msg)
	}
	if msg := bpDecodePathMismatch("cpu (int4)", "cpu"); msg != "" {
		t.Fatalf("unexpected refusal for cpu cell: %s", msg)
	}
}

// ---- Phases & plan validation (test_bench_peer_phases.py) -------------------------------------

func TestBenchPeer_PhasesAndPlans(t *testing.T) {
	serve := map[string]string{"cpu": "/a", "cuda": "/b", "webgpu": "/c", "metal": "/d"}

	p, err := bpPlanPhases("")
	if err != nil || !p["A"] || !p["B"] {
		t.Fatalf("unset phases = %v, %v", p, err)
	}
	p, err = bpPlanPhases("b")
	if err != nil || p["A"] || !p["B"] {
		t.Fatalf("b only = %v, %v", p, err)
	}
	if _, err := bpPlanPhases(","); err == nil {
		t.Fatalf("expected error on empty phase list")
	}
	if _, err := bpPlanPhases("Z"); err == nil {
		t.Fatalf("expected error on unknown phase")
	}

	// Phase A only never reads depth backend.
	if db, err := bpDepthBackend(map[string]bool{"A": true}, []int{512}, []string{"cpu"}, true, "bogus", serve); err != nil || db != "" {
		t.Fatalf("phase A only = %q, %v", db, err)
	}
	// Phase B refuses unknown backend.
	if _, err := bpDepthBackend(map[string]bool{"B": true}, []int{512}, []string{"cuda"}, true, "bogus", serve); err == nil {
		t.Fatalf("expected error on unknown depth backend")
	}
	// Phase B alone refuses backend excluded by BENCH_BACKENDS.
	if _, err := bpDepthBackend(map[string]bool{"B": true}, []int{512}, []string{"metal"}, true, "cuda", serve); err == nil {
		t.Fatalf("expected error when depth backend not in BENCH_BACKENDS")
	}
	// Phase B alone without BENCH_BACKENDS defaults to cuda.
	if db, err := bpDepthBackend(map[string]bool{"B": true}, []int{512}, []string{"cpu", "cuda", "webgpu"}, false, "", serve); err != nil || db != "cuda" {
		t.Fatalf("default depth backend = %q, %v", db, err)
	}

	// Prompt sets & missing prompts.
	if got := bpPromptTexts(bpPromptEntry{Text: "hello"}); len(got) != 1 || got[0] != "hello" {
		t.Fatalf("single text = %v", got)
	}
	if got := bpPromptTexts(bpPromptEntry{Texts: []string{"a", "b"}}); len(got) != 2 || got[1] != "b" {
		t.Fatalf("texts = %v", got)
	}
	plan := []bpPlanItem{{Phase: "A", Engine: "goinfer", Backend: "cuda", Model: "Q9", Depth: 128, Config: "greedy"}}
	if err := bpMissingPrompts(plan, map[string]bpPromptEntry{"Q9:512": {Text: "x", Tokens: 512}}, "prompts.json"); err == nil {
		t.Fatalf("expected missing prompt refusal")
	}
	if err := bpMissingPrompts(plan, map[string]bpPromptEntry{"Q9:128": {Text: "x", Tokens: 128}}, "prompts.json"); err != nil {
		t.Fatalf("unexpected missing prompt error: %v", err)
	}
}

// ---- Preflight & free-mem override (test_bench_peer_preflight.py & phases.py) -----------------

func TestBenchPeer_PreflightAndFreeMem(t *testing.T) {
	swapKind := "test"
	cfg := &bpConfig{IdleGate: "instant", BusyCap: 10, BusyWindowS: 1, Probes: bpProbes{Mem: func(string) bpMemSource {
		return bpMemSource{HostKind: "test", SwapKind: swapKind,
			Tree:     func(root int) []bpProc { return []bpProc{{PID: root, Name: "self"}} },
			HostPeak: func(int) (int64, int64, bool) { return 1024, 0, true }}
	}}}
	t.Setenv("BENCH_IDLE_WAIT", "5")
	t.Setenv("BENCH_ALLOW_NO_FREE_MEM", "")

	avail := 8192.0
	calls := 0
	var out bytes.Buffer
	err := bpPreflight(cfg, nil, func() (*float64, []bpActiveWorkload) {
		calls++
		b := 25.0
		if calls >= 2 {
			b = 4.0
		}
		return &b, nil
	}, func() []float64 { return []float64{0.1, 0.1, 0.1} },
		func() *float64 { return &avail },
		func() []string { return nil },
		func(time.Duration) {}, &out)
	if err != nil || calls != 2 {
		t.Fatalf("preflight wait-then-pass: err=%v calls=%d", err, calls)
	}

	// A machine that cannot read a process's own swap is refused before any cell is timed.
	swapKind = ""
	quiet := 1.0
	err = bpPreflight(cfg, nil, func() (*float64, []bpActiveWorkload) { return &quiet, nil },
		func() []float64 { return []float64{0.1} }, func() *float64 { return &avail },
		func() []string { return nil }, func(time.Duration) {}, &out)
	if err == nil || !strings.Contains(err.Error(), "REFUSED: no per-process swap reading") {
		t.Fatalf("no per-process swap reading: err=%v, want a refusal", err)
	}
	swapKind = "test"

	// Timed workload blocks even at low busy.
	t.Setenv("BENCH_IDLE_WAIT", "0")
	low := 1.0
	err = bpPreflight(cfg, nil, func() (*float64, []bpActiveWorkload) {
		return &low, []bpActiveWorkload{{PID: 99, Name: "ollama", CPU: 0.5}}
	}, func() []float64 { return []float64{0.1} },
		func() *float64 { return &avail },
		func() []string { return nil },
		func(time.Duration) {}, &out)
	if err == nil || !strings.Contains(err.Error(), "timed workloads active") {
		t.Fatalf("expected refusal for active workload, got %v", err)
	}

	// Free-mem check: refuses without override, passes and records with override.
	used, err := bpCheckFreeMem(cfg, func() *float64 { return nil }, "", &out)
	if err == nil || used {
		t.Fatalf("expected refusal with nil avail and no override")
	}
	used, err = bpCheckFreeMem(cfg, func() *float64 { return nil }, "1", &out)
	if err != nil || !used || !cfg.FreeMemOverrideUsed {
		t.Fatalf("expected override to pass and record, err=%v used=%v", err, used)
	}
	used, err = bpCheckFreeMem(cfg, func() *float64 { return &avail }, "1", &out)
	if err != nil || used || cfg.FreeMemOverrideUsed {
		t.Fatalf("reading present must not record override: err=%v used=%v", err, used)
	}
}

// ---- Sampling & quant matching (test_bench_peer_sampling.py) ----------------------------------

func writeMinimalGGUF(t *testing.T, path string, fileType uint32) {
	t.Helper()
	var buf bytes.Buffer
	buf.WriteString("GGUF")
	_ = binary.Write(&buf, binary.LittleEndian, uint32(3))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(0))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(1))
	key := "general.file_type"
	_ = binary.Write(&buf, binary.LittleEndian, uint64(len(key)))
	buf.WriteString(key)
	_ = binary.Write(&buf, binary.LittleEndian, uint32(4)) // uint32
	_ = binary.Write(&buf, binary.LittleEndian, fileType)
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestBenchPeer_SamplingAndQuant(t *testing.T) {
	for name, scfg := range bpConfigs {
		gp := bpGoinferPayload("hi", scfg, 64)
		op := bpOllamaPayload("q15", "hi", scfg, "cuda", 64, 4096)
		lp := bpLlamacppPayload("hi", scfg, 64)
		mp := bpMlxPayload("/m", "hi", scfg, 64)
		oopts := op["options"].(map[string]any)

		if bpIsSampled(scfg) {
			for _, field := range []string{"temperature", "top_p", "top_k"} {
				if gp[field] == nil || oopts[field] == nil || lp[field] == nil || mp[field] == nil {
					t.Fatalf("config %s missing %s on an arm", name, field)
				}
			}
			if oopts["min_p"] != 0.0 || lp["min_p"] != 0.0 {
				t.Fatalf("config %s missing min_p=0.0 on ollama/llamacpp", name)
			}
		}
		if scfg.Unseeded {
			if gp["seed"] != nil || oopts["seed"] != nil || lp["seed"] != nil || mp["seed"] != nil {
				t.Fatalf("unseeded config %s must not send seed", name)
			}
			if bpMlxServerPath(mp) != "batch" {
				t.Fatalf("unseeded mlx path = %s, want batch", bpMlxServerPath(mp))
			}
		} else {
			if gp["seed"] == nil || oopts["seed"] == nil || lp["seed"] == nil || mp["seed"] == nil {
				t.Fatalf("config %s must send seed to every arm", name)
			}
			if bpMlxServerPath(mp) != "single-request" {
				t.Fatalf("seeded mlx path = %s, want single-request", bpMlxServerPath(mp))
			}
		}
	}

	// Quant matching via GGUF header.
	dir := t.TempDir()
	gguf := filepath.Join(dir, "m.gguf")
	writeMinimalGGUF(t, gguf, 15) // Q4_K_M -> 4-bit
	if ft, ok := bpGGUFFileType(gguf); !ok || ft != 15 {
		t.Fatalf("bpGGUFFileType = (%d, %v), want (15, true)", ft, ok)
	}
	cfg := &bpConfig{
		Models:        map[string][2]string{"m": {gguf, "mtag"}},
		QuantOverride: map[string]string{"m": "int8"},
	}
	if why := bpQuantMismatch("m", []string{"goinfer", "llamacpp"}, "", cfg); why == "" {
		t.Fatalf("expected 8-bit vs 4-bit mismatch")
	}
	cfg.QuantOverride["m"] = "int4"
	if why := bpQuantMismatch("m", []string{"goinfer", "llamacpp"}, "", cfg); why != "" {
		t.Fatalf("unexpected mismatch for 4-bit vs 4-bit: %s", why)
	}
	if got := bpDecodePathQuant("cuda-resident (q4k)"); got != "q4k" {
		t.Fatalf("bpDecodePathQuant = %q, want q4k", got)
	}
}

// ---- Heavy-load & swap void (test_bench_peer_heavy.py & swap.py) ------------------------------

func TestBenchPeer_HeavyAndSwapVoid(t *testing.T) {
	cfg := &bpConfig{}
	var out bytes.Buffer
	// Load above half the cores voids.
	if why := bpHeavyVoid(cfg, map[string]any{"loadavg": []float64{5.0}, "ncores": 8, "available_mb": 16000.0}, 4000, &out); why == "" {
		t.Fatalf("expected heavy load void")
	}
	// A set load cap replaces half of the logical CPUs, which counts SMT threads as cores.
	smt := map[string]any{"loadavg": []float64{9.0}, "ncores": 32, "available_mb": 16000.0}
	if why := bpHeavyVoid(cfg, smt, 4000, &out); why != "" {
		t.Fatalf("load 9 under half of 32 CPUs voided: %s", why)
	}
	if why := bpHeavyVoid(&bpConfig{LoadCap: 8}, smt, 4000, &out); !strings.Contains(why, "above the cap 8") {
		t.Fatalf("load 9 over -load-cap 8 = %q, want a void", why)
	}
	// Available memory under need voids.
	if why := bpHeavyVoid(cfg, map[string]any{"loadavg": []float64{0.5}, "ncores": 8, "available_mb": 2000.0}, 4000, &out); why == "" {
		t.Fatalf("expected low memory void")
	}

	// startClean retries in place and lists void starts.
	attempts := 0
	sc, err := bpStartClean(cfg, func() map[string]any {
		attempts++
		if attempts == 1 {
			return map[string]any{"loadavg": []float64{6.0}, "ncores": 8, "available_mb": 16000.0}
		}
		return map[string]any{"loadavg": []float64{0.2}, "ncores": 8, "available_mb": 16000.0}
	}, 4000, func() bpCellResult { return bpCellResult{Rates: []float64{42.0}} },
		func(time.Duration) {}, 60, 10, &out)
	if err != nil || len(sc.VoidStarts) != 1 || len(sc.Cell.Rates) != 1 {
		t.Fatalf("startClean = %+v, err=%v", sc, err)
	}

	// SwapWatch records system growth and voids nothing with it, and parses vm_stat.
	readings := []*float64{ptrFloat(100.0), ptrFloat(100.016), ptrFloat(100.016)}
	idx := 0
	w := newBPSwapWatch(func() *float64 {
		v := readings[idx]
		if idx+1 < len(readings) {
			idx++
		}
		return v
	}, func() (*float64, *float64) { return ptrFloat(10), ptrFloat(20) }, map[string]string{})
	w.PollOnce()
	stats := w.Stop()
	if stats["swap_void"] != nil || stats["swap_growth_mb"] != 0.016 {
		t.Fatalf("system swap growth: %v; want 0.016 MB recorded and no void", stats)
	}

	vmText := "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nSwapins: 64.\nSwapouts: 128.\n"
	si, so := bpParseVMStat(vmText)
	if si == nil || so == nil || *si != 1.0 || *so != 2.0 {
		t.Fatalf("bpParseVMStat = (%v, %v), want (1.0, 2.0)", si, so)
	}

	// runWithSwapVoids stops after N voids in a row.
	_, voids, err := bpRunWithSwapVoids(3, func() (bpStartCleanResult, error) {
		return bpStartCleanResult{Cell: bpCellResult{Counts: map[string]any{"swap": map[string]any{"swap_void": "swap grew"}}}}, nil
	}, &out)
	if err == nil || len(voids) != 3 {
		t.Fatalf("expected stop after 3 swap voids, got err=%v len=%d", err, len(voids))
	}

	// fit_need learning and lower-bound flag.
	fn := map[string]int{}
	bpLearnFitNeed(fn, "1.5B", "fit: model needs 1.5 GiB KV (weights 2.5 GiB, total 4.0 GiB)")
	if mb, src, ok := bpFitNeed("1.5B", "", fn, nil); !ok || mb != 4096 || src != "fit banner" || bpNeedIsLowerBound(src) {
		t.Fatalf("bpFitNeed = (%d, %q, %v)", mb, src, ok)
	}
	if !bpNeedIsLowerBound("file size") {
		t.Fatalf("file size must be flagged as lower bound")
	}
}

// ---- Vision fresh_image (test_bench_peer_vision.py) -------------------------------------------

func TestBenchPeer_VisionFreshImage(t *testing.T) {
	dir := t.TempDir()
	base := filepath.Join(dir, "base.png")
	im := image.NewNRGBA(image.Rect(0, 0, 16, 16))
	for y := 0; y < 16; y++ {
		for x := 0; x < 16; x++ {
			im.SetNRGBA(x, y, color.NRGBA{R: 120, G: 80, B: 40, A: 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, im); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(base, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	b0, err := bpFreshImage(base, 0)
	if err != nil {
		t.Fatal(err)
	}
	b1, err := bpFreshImage(base, 1)
	if err != nil {
		t.Fatal(err)
	}
	b0Again, err := bpFreshImage(base, 0)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Equal(b0, b1) {
		t.Fatalf("fresh_image(0) and fresh_image(1) must differ in bytes")
	}
	if !bytes.Equal(b0, b0Again) {
		t.Fatalf("fresh_image(0) must be repeatable")
	}
}

// ---- Prefill marginal fit (bench_peer_prefill.py) ---------------------------------------------

func TestBenchPeerPrefill_MarginalFit(t *testing.T) {
	if got := bppUniq(7); got != "Session 0007. " {
		t.Fatalf("bppUniq(7) = %q", got)
	}
	// Linear data with positive overhead: y = 0.2 + 0.001*x => 1000 tok/s, +200 ms overhead.
	lin := bppFitMarginal([]bppMarginalPoint{
		{Tokens: 500, TTFT: 0.7},
		{Tokens: 1000, TTFT: 1.2},
		{Tokens: 2000, TTFT: 2.2},
	})
	if lin == nil || lin["marginal_tok_s"] != 1000.0 || lin["LINEAR_FIT_INVALID"] != nil {
		t.Fatalf("linear fit = %v", lin)
	}
	// Convex (superlinear) data produces negative intercept -> LINEAR_FIT_INVALID.
	conv := bppFitMarginal([]bppMarginalPoint{
		{Tokens: 500, TTFT: 0.1},
		{Tokens: 1000, TTFT: 0.4},
		{Tokens: 2000, TTFT: 2.0},
	})
	if conv == nil || conv["LINEAR_FIT_INVALID"] == nil {
		t.Fatalf("expected LINEAR_FIT_INVALID on superlinear data, got %v", conv)
	}
}

func ptrFloat(v float64) *float64 { return &v }
