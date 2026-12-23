//go:build !windows

package main

import (
	"bytes"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestBPSHelpers(t *testing.T) {
	got, err := bpsParseIntList("3900, 128, 3900, 512")
	if err != nil {
		t.Fatalf("bpsParseIntList: %v", err)
	}
	want := []int{128, 512, 3900}
	if !slices.Equal(got, want) {
		t.Fatalf("bpsParseIntList = %v, want %v", got, want)
	}
	if none, err := bpsParseIntList("none"); err != nil || len(none) != 0 {
		t.Fatalf("bpsParseIntList(none) = %v, %v", none, err)
	}

	sub := bpsParseModelSubset("", []string{"0.5B", "1.5B"})
	if !sub["0.5B"] || sub["1.5B"] {
		t.Fatalf("default subset = %v, want only 0.5B", sub)
	}
	all := bpsParseModelSubset("all", []string{"0.5B", "1.5B"})
	if !all["0.5B"] || !all["1.5B"] {
		t.Fatalf("all subset = %v", all)
	}

	p95 := bpsPercentile([]float64{10, 20, 30, 40, 50, 60, 70, 80, 90, 100}, 0.95)
	if p95 != 100 {
		t.Fatalf("p95 = %v, want 100", p95)
	}
}

func TestBPApplyCellEndCheck_SwapScopeProcess(t *testing.T) {
	start := map[string]any{
		"swap_mb": 100.0, "swapin_mb": 0.0, "swapout_mb": 0.0,
		"ncores": 8, "available_mb": 32000.0,
	}
	end := map[string]any{
		"swap_mb": 350.0, "swapin_mb": 0.0, "swapout_mb": 250.0,
		"loadavg": []float64{0.5}, "available_mb": 31000.0,
	}
	mkRes := func(procSwap float64) bpStartCleanResult {
		return bpStartCleanResult{
			Machine: map[string]any{
				"swap_mb": start["swap_mb"], "swapin_mb": start["swapin_mb"], "swapout_mb": start["swapout_mb"],
				"ncores": start["ncores"], "available_mb": start["available_mb"],
			},
			Cell: bpCellResult{
				Counts: map[string]any{
					"swap": map[string]any{"swap_peak_mb": 350.0},
					"mem":  map[string]any{"server_swap_peak_mib": procSwap},
				},
			},
		}
	}

	// Under system scope, system swap growth (+250 MB) voids the cell.
	cfgSys := &bpConfig{SwapScope: "system"}
	outSys := bpApplyCellEndCheck(cfgSys, mkRes(0), 1024, func() map[string]any { return end }, map[string]string{}, io.Discard)
	if why, _ := outSys.Cell.Counts["swap"].(map[string]any)["swap_void"].(string); why == "" {
		t.Fatalf("expected system swap scope to void on +250 MB system swap growth")
	}

	// Under process scope, server VmSwap == 0 is NOT void even when system swap grew.
	cfgProc := &bpConfig{SwapScope: "process"}
	outProc := bpApplyCellEndCheck(cfgProc, mkRes(0), 1024, func() map[string]any { return end }, map[string]string{}, io.Discard)
	if why, _ := outProc.Cell.Counts["swap"].(map[string]any)["swap_void"].(string); why != "" {
		t.Fatalf("expected process swap scope to ignore system swap when server_swap_peak_mib == 0, got %q", why)
	}

	// Under process scope, server VmSwap > 0 DOES void the cell.
	outProcBad := bpApplyCellEndCheck(cfgProc, mkRes(12.5), 1024, func() map[string]any { return end }, map[string]string{}, io.Discard)
	if why, _ := outProcBad.Cell.Counts["swap"].(map[string]any)["swap_void"].(string); !strings.Contains(why, "server VmSwap") {
		t.Fatalf("expected process swap scope to void when server_swap_peak_mib > 0, got %q", why)
	}
}

func TestBenchPeerSuite_UnifiedSessionAndGrade(t *testing.T) {
	t.Setenv("BENCH_MAX_LOADAVG", "999")
	dir := t.TempDir()
	logPath := filepath.Join(dir, "fake.jsonl")
	cfg := bpFakeConfig(t, logPath, "BP_FAKE_PROMPT_TOKENS=128")
	cfg.IdleGate = "load"
	cfg.SwapScope = "process"
	cfg.ContinueOnVoid = true
	cfg.AllowNoIdentity = true
	cfg.NGen = 6
	cfg.NComp = 2
	cfg.StopSettle = 0
	cfg.Probes.Machine = func() map[string]any {
		return map[string]any{
			"loadavg": []float64{0.2, 0.2, 0.2}, "available_mb": 32000.0, "ncores": 8,
			"swap_mb": 0.0, "swapin_mb": 0.0, "swapout_mb": 0.0,
		}
	}

	promptsFile := filepath.Join(dir, "prompts.json")
	promptsDoc := map[string]bpPromptEntry{
		"m:128":  {Text: strings.Repeat("word ", 128), Tokens: 128, Format: "essay-v2"},
		"m:512":  {Text: strings.Repeat("word ", 128), Tokens: 128, Format: "essay-v2"},
		"m:3900": {Text: strings.Repeat("word ", 128), Tokens: 128, Format: "essay-v2"},
	}
	pb, _ := json.Marshal(promptsDoc)
	if err := os.WriteFile(promptsFile, pb, 0o644); err != nil {
		t.Fatal(err)
	}
	cfg.PromptsPath = promptsFile

	opts := bpsOpts{
		Backend:           "metal",
		Models:            []string{"m"},
		Engines:           []string{"goinfer", "llamacpp"},
		PrefillDepths:     []int{512, 3900},
		DecodeDepths:      []int{128, 3900},
		Ctx:               4096,
		Runs:              2,
		NComp:             2,
		SampledNComp:      2,
		NGen:              6,
		PrefillN:          2,
		SampledConfig:     "temp0.8_topk40_topp0.9",
		SampledModels:     map[string]bool{"m": true},
		Concurrency:       2,
		ConcurrencyModels: map[string]bool{"m": true},
		MultiTurn:         true,
		VerifyNoCacheOnce: true,
		CacheBar:          0.80,
		RequireScaling:    false,
	}

	outDir := filepath.Join(dir, "out")
	rc, err := bpsRun(cfg, &bpActiveProc{}, opts, outDir)
	if rc != 0 || err != nil {
		t.Fatalf("bpsRun rc=%d err=%v", rc, err)
	}

	// Verify only 2 server starts occurred (1 goinfer + 1 llamacpp) for all 6 phases.
	rawLog, err := os.ReadFile(logPath)
	if err != nil {
		t.Fatal(err)
	}
	startCount := 0
	for line := range strings.SplitSeq(strings.TrimSpace(string(rawLog)), "\n") {
		var rec map[string]any
		_ = json.Unmarshal([]byte(line), &rec)
		if _, hasBody := rec["body"]; !hasBody {
			startCount++
		}
	}
	if startCount != 2 {
		t.Fatalf("expected 2 server starts (1 per engine), got %d", startCount)
	}

	// Verify suite-summary.json exists and reports server_starts=2.
	var summary map[string]any
	sb, err := os.ReadFile(filepath.Join(outDir, "suite-summary.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(sb, &summary); err != nil {
		t.Fatal(err)
	}
	if summary["server_starts"] != float64(2) {
		t.Fatalf("summary server_starts = %v, want 2", summary["server_starts"])
	}

	// Grade the output directory using bench-peer-grade and verify decode, sampled, concurrency, and prefill rows.
	var gradeBuf bytes.Buffer
	if err := bpgGrade([]string{outDir}, &gradeBuf); err != nil {
		t.Fatalf("bpgGrade: %v", err)
	}
	gradeText := gradeBuf.String()
	for _, wantSub := range []string{
		"## out/decode.json",
		"## out/prefill.json",
		`"config":"greedy"`,
		`"config":"temp0.8_topk40_topp0.9"`,
		`"config":"greedy_c2"`,
		`"concurrency":2`,
		`"e2e_ratio":`,
		`"cold_start_ms_g":`,
		`"cache_speedup_g":`,
		`"p95_ms_g":`,
	} {
		if !strings.Contains(gradeText, wantSub) {
			t.Errorf("grade output missing %s\nfull output:\n%s", wantSub, gradeText)
		}
	}
}

func TestBenchPeerSuite_PreflightOnly(t *testing.T) {
	t.Setenv("BENCH_MAX_LOADAVG", "999")
	dir := t.TempDir()
	logPath := filepath.Join(dir, "fake.jsonl")
	cfg := bpFakeConfig(t, logPath, "BP_FAKE_PROMPT_TOKENS=128")
	cfg.IdleGate = "load"
	cfg.AllowNoIdentity = true
	cfg.StopSettle = 0

	promptsFile := filepath.Join(dir, "prompts.json")
	pb, _ := json.Marshal(map[string]bpPromptEntry{
		"m:128": {Text: strings.Repeat("word ", 128), Tokens: 128, Format: "essay-v2"},
	})
	if err := os.WriteFile(promptsFile, pb, 0o644); err != nil {
		t.Fatal(err)
	}
	cfg.PromptsPath = promptsFile

	outDir := filepath.Join(dir, "out")
	rc, err := bpsRun(cfg, &bpActiveProc{}, bpsOpts{
		Backend:       "metal",
		Models:        []string{"m"},
		Engines:       []string{"goinfer", "llamacpp"},
		DecodeDepths:  []int{128},
		Ctx:           4096,
		Runs:          1,
		NComp:         1,
		NGen:          4,
		PreflightOnly: true,
	}, outDir)
	if rc != 0 || err != nil {
		t.Fatalf("preflight-only rc=%d err=%v", rc, err)
	}
	if _, err := os.Stat(filepath.Join(outDir, "decode.json")); !os.IsNotExist(err) {
		t.Fatalf("preflight-only should not write decode.json")
	}
}

// TestBenchPeerSuite_gpuAppsProbe runs the suite's preflight while the nvidia-smi on PATH reports two compute processes.
// The fake configuration answers for the card itself, so that run passes. A run is refused before any server starts when
// two processes hold the card, whether the probe reports them or, with no probe as in a real run, nvidia-smi does. The
// provenance record lists the processes the preflight counted.
func TestBenchPeerSuite_gpuAppsProbe(t *testing.T) {
	t.Setenv("BENCH_MAX_LOADAVG", "999")
	bin := t.TempDir()
	smi := "#!/bin/sh\ncase \"$*\" in *--query-compute-apps*) echo '2109, 22 MiB'; echo '1779, 6900 MiB' ;; esac\n"
	if err := os.WriteFile(filepath.Join(bin, "nvidia-smi"), []byte(smi), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", bin+string(os.PathListSeparator)+os.Getenv("PATH"))
	probed := []string{"11, 22 MiB", "12, 6900 MiB"}

	for _, tc := range []struct {
		name  string
		probe func(*bpProbes)
		apps  []string
	}{
		{"fakeConfig", func(*bpProbes) {}, nil},
		{"probeReportsTwo", func(p *bpProbes) { p.GPUApps = func() []string { return probed } }, probed},
		{"noProbeReadsNvidiaSmi", func(p *bpProbes) { p.GPUApps = nil }, []string{"2109, 22 MiB", "1779, 6900 MiB"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			logPath := filepath.Join(dir, "fake.jsonl")
			cfg := bpFakeConfig(t, logPath, "BP_FAKE_PROMPT_TOKENS=128")
			cfg.IdleGate = "load"
			cfg.AllowNoIdentity = true
			tc.probe(&cfg.Probes)
			cfg.PromptsPath = filepath.Join(dir, "prompts.json")
			pb, _ := json.Marshal(map[string]bpPromptEntry{
				"m:128": {Text: strings.Repeat("word ", 128), Tokens: 128, Format: "essay-v2"},
			})
			if err := os.WriteFile(cfg.PromptsPath, pb, 0o644); err != nil {
				t.Fatal(err)
			}

			if got, _ := bpProvenance(cfg, dir)["gpu_compute_apps_at_start"].([]string); !slices.Equal(got, tc.apps) {
				t.Errorf("gpu_compute_apps_at_start = %q, want %q", got, tc.apps)
			}
			rc, err := bpsRun(cfg, &bpActiveProc{}, bpsOpts{
				Backend: "metal", Models: []string{"m"}, Engines: []string{"goinfer"}, DecodeDepths: []int{128},
				Ctx: 4096, Runs: 1, NComp: 1, NGen: 4, PreflightOnly: true,
			}, filepath.Join(dir, "out"))
			if len(tc.apps) == 0 {
				if rc != 0 || err != nil {
					t.Fatalf("bpsRun rc=%d err=%v, want the preflight to pass", rc, err)
				}
				return
			}
			want := "REFUSED: 2 compute processes already hold the GPU (1 = the compositor, expected):\n  " + strings.Join(tc.apps, "\n  ")
			if rc != 1 || err == nil || err.Error() != want {
				t.Fatalf("bpsRun rc=%d err=%v, want rc 1 and %q", rc, err, want)
			}
			if _, err := os.Stat(logPath); !os.IsNotExist(err) {
				t.Errorf("the refused run started a server (stat %s: %v)", logPath, err)
			}
		})
	}
}

// TestBenchPeerSuite_voidedSessionGradesVoid runs the suite at its defaults (no BENCH_SWAP_VOID_STOP, so a void is
// recorded rather than re-run) against fake engines, voids each session through an injected probe, and grades what the
// suite wrote: every decode and first-token record must carry the void, and every graded row must read VOID. The clean
// case is the control: the same session with no void grades rows that are not VOID. A peer whose server cannot start
// must still appear, as an error record and an error arm that grade VOID, rather than drop out of the files. Under
// process scope the server's own swap decides: system swap growth during the session or by its end is recorded and voids
// nothing, a server that swapped voids, and a server whose swap was not read falls back to system swap.
func TestBenchPeerSuite_voidedSessionGradesVoid(t *testing.T) {
	for _, k := range []string{"BENCH_SWAP_VOID_STOP", "BENCH_SWAP_VOID_MB", "BENCH_SWAPIN_VOID_MB", "BENCH_SWAPOUT_VOID_MB", "BENCH_SWAP_KILL_MB"} {
		t.Setenv(k, "")
	}
	t.Setenv("BENCH_MAX_LOADAVG", "999")
	machine := func(swapMB float64) map[string]any {
		return map[string]any{
			"loadavg": []float64{0.2, 0.2, 0.2}, "available_mb": 32000.0, "ncores": 8,
			"swap_mb": swapMB, "swapin_mb": 0.0, "swapout_mb": 0.0,
		}
	}
	cleanMachine := func() map[string]any { return machine(0) }
	zero := 0.0
	cleanSwap := func() *bpSwapWatch {
		return newBPSwapWatch(func() *float64 { return &zero }, func() (*float64, *float64) { return &zero, &zero }, map[string]string{})
	}
	// growingSwap reads 0 MB at the session's start and 500 MB at every later reading: the in-session swap watch voids.
	growingSwap := func() *bpSwapWatch {
		reads := 0
		return newBPSwapWatch(func() *float64 {
			reads++
			v := 0.0
			if reads > 1 {
				v = 500
			}
			return &v
		}, func() (*float64, *float64) { return &zero, &zero }, map[string]string{})
	}
	// endSwap reads 0 MB of system swap at each cell's start and 500 MB at its end: the end-of-cell check voids.
	endSwap := func() func() map[string]any {
		calls := 0
		return func() map[string]any {
			calls++
			if calls%2 == 0 {
				return machine(500)
			}
			return machine(0)
		}
	}

	// serverMem reads every server as one process with the given swap; hasSwap false is a machine that cannot read it.
	serverMem := func(swapKB int64, hasSwap bool) func(string) bpMemSource {
		return func(string) bpMemSource {
			return bpMemSource{HostKind: bpMemHostLinux, HasSwap: hasSwap,
				Tree:     func(root int) []bpProc { return []bpProc{{PID: root, Name: "server"}} },
				HostPeak: func(int) (int64, int64, bool) { return 1024, swapKB, true }}
		}
	}

	cases := []struct {
		name     string
		swap     func() *bpSwapWatch
		machine  func() map[string]any
		wantVoid string
		// peerFails replaces the peer's server with one that cannot start: its session writes no records of its own.
		peerFails bool
		// mem, when set, runs the case under process scope with this per-process reading; nil is system scope.
		mem func(string) bpMemSource
	}{
		{"clean", cleanSwap, cleanMachine, "", false, nil},
		{"swapDuringSession", growingSwap, cleanMachine, "swap grew +500.0 MB", false, nil},
		{"endOfCellCheck", cleanSwap, endSwap(), "swap grew +500.0 MB", false, nil},
		{"peerServerFails", cleanSwap, cleanMachine, "", true, nil},
		{"processScopeSystemSwapDuringSession", growingSwap, cleanMachine, "", false, serverMem(0, true)},
		{"processScopeSystemSwapAtEnd", cleanSwap, endSwap(), "", false, serverMem(0, true)},
		{"processScopeServerSwapped", cleanSwap, cleanMachine, "server VmSwap grew to 12.0 MiB", false, serverMem(12<<10, true)},
		{"processScopeServerSwapUnread", growingSwap, cleanMachine, "swap grew +500.0 MB", false, serverMem(0, false)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			cfg := bpFakeConfig(t, filepath.Join(dir, "fake.jsonl"), "BP_FAKE_PROMPT_TOKENS=128")
			cfg.IdleGate = "load"
			cfg.SwapScope = "system"
			cfg.ContinueOnVoid = true
			cfg.AllowNoIdentity = true
			cfg.StopSettle = 0
			cfg.Probes.Swap = tc.swap
			cfg.Probes.Machine = tc.machine
			if tc.mem != nil {
				cfg.SwapScope, cfg.Probes.Mem = "process", tc.mem
			}
			if tc.peerFails {
				cfg.Llamacpp = filepath.Join(dir, "no-such-llama-server")
			}

			promptsFile := filepath.Join(dir, "prompts.json")
			pb, _ := json.Marshal(map[string]bpPromptEntry{
				"m:128": {Text: strings.Repeat("word ", 128), Tokens: 128, Format: "essay-v2"},
				"m:512": {Text: strings.Repeat("word ", 128), Tokens: 128, Format: "essay-v2"},
			})
			if err := os.WriteFile(promptsFile, pb, 0o644); err != nil {
				t.Fatal(err)
			}
			cfg.PromptsPath = promptsFile

			outDir := filepath.Join(dir, "out")
			rc, err := bpsRun(cfg, &bpActiveProc{}, bpsOpts{
				Backend: "metal", Models: []string{"m"}, Engines: []string{"goinfer", "llamacpp"},
				PrefillDepths: []int{512}, DecodeDepths: []int{128},
				Ctx: 4096, Runs: 2, NComp: 2, NGen: 6, PrefillN: 2,
			}, outDir)
			if rc != 0 || err != nil {
				t.Fatalf("bpsRun rc=%d err=%v; a void is recorded and the run continues", rc, err)
			}

			var decode []map[string]any
			db, err := os.ReadFile(filepath.Join(outDir, "decode.json"))
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(db, &decode); err != nil {
				t.Fatal(err)
			}
			engines := map[string]bool{}
			for _, r := range decode[1:] {
				engines[r["engine"].(string)] = true
				if tc.peerFails && r["engine"] == "llamacpp" {
					if e, _ := r["error"].(string); e == "" {
						t.Errorf("failed peer session's decode record has no error: %v", r)
					}
					continue
				}
				swapRec := bpgObj(bpgObj(r["counts"])["swap"])
				sv, _ := swapRec["swap_void"].(string)
				if tc.name == "processScopeSystemSwapDuringSession" && swapRec["swap_growth_mb"] != 500.0 {
					t.Errorf("decode record %v/%v: swap_growth_mb %v, want the system growth kept as context", r["engine"], r["depth"], swapRec["swap_growth_mb"])
				}
				if tc.wantVoid == "" && sv != "" {
					t.Errorf("decode record %v/%v: swap_void %q on a clean session", r["engine"], r["depth"], sv)
				}
				if tc.wantVoid != "" && !strings.Contains(sv, tc.wantVoid) {
					t.Errorf("decode record %v/%v: counts.swap.swap_void = %q, want it to contain %q", r["engine"], r["depth"], sv, tc.wantVoid)
				}
			}
			if !engines["goinfer"] || !engines["llamacpp"] {
				t.Fatalf("decode records for engines %v, want goinfer and llamacpp", engines)
			}

			var prefill map[string]any
			fb, err := os.ReadFile(filepath.Join(outDir, "prefill.json"))
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(fb, &prefill); err != nil {
				t.Fatal(err)
			}
			for _, c := range prefill["cells"].([]any) {
				for _, eng := range []string{"goinfer", "llamacpp"} {
					arm := bpgObj(bpgObj(c)[eng])
					if tc.peerFails && eng == "llamacpp" {
						if e, _ := arm["error"].(string); e == "" {
							t.Errorf("failed peer session's first-token arm has no error: %v", arm)
						}
						continue
					}
					sv, _ := bpgObj(arm["swap"])["swap_void"].(string)
					if tc.wantVoid == "" && sv != "" {
						t.Errorf("first-token arm %s: swap_void %q on a clean session", eng, sv)
					}
					if tc.wantVoid != "" && !strings.Contains(sv, tc.wantVoid) {
						t.Errorf("first-token arm %s: swap.swap_void = %q, want it to contain %q", eng, sv, tc.wantVoid)
					}
				}
			}

			var gradeBuf bytes.Buffer
			if err := bpgGrade([]string{outDir}, &gradeBuf); err != nil {
				t.Fatalf("bpgGrade: %v", err)
			}
			graded := map[string]int{}
			file := ""
			for line := range strings.SplitSeq(strings.TrimSpace(gradeBuf.String()), "\n") {
				if f, ok := strings.CutPrefix(line, "## "); ok {
					file = f
					continue
				}
				var row map[string]any
				if err := json.Unmarshal([]byte(line), &row); err != nil {
					t.Fatalf("grade line %q: %v", line, err)
				}
				outcome, _ := row["outcome"].(string)
				if outcome == "" {
					continue
				}
				graded[file]++
				if wantVoid := tc.wantVoid != "" || tc.peerFails; (outcome == "VOID") != wantVoid {
					t.Errorf("%s: graded outcome %s, want VOID=%v: %s", file, outcome, wantVoid, line)
				}
			}
			if graded["out/decode.json"] == 0 || graded["out/prefill.json"] == 0 {
				t.Fatalf("graded rows per file %v, want decode and first-token rows\n%s", graded, gradeBuf.String())
			}
		})
	}
}
