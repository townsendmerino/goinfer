//go:build !windows

package main

import (
	"bytes"
	"encoding/json"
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

// TestBPApplyCellEndCheck_onlyServerSwapVoids: with 250 MB of system swap growth over the cell, a server that swapped
// nothing keeps its cell and the growth is printed; any swap of its own voids, and so does a cell that recorded none. A
// cell that failed before its memory was read stays an error, not a void.
func TestBPApplyCellEndCheck_onlyServerSwapVoids(t *testing.T) {
	start := map[string]any{
		"swap_mb": 100.0, "swapin_mb": 0.0, "swapout_mb": 0.0,
		"ncores": 8, "available_mb": 32000.0,
	}
	end := map[string]any{
		"swap_mb": 350.0, "swapin_mb": 0.0, "swapout_mb": 250.0,
		"loadavg": []float64{0.5}, "available_mb": 31000.0,
	}
	mkRes := func(mem map[string]any, cellErr string) bpStartCleanResult {
		counts := map[string]any{"swap": map[string]any{"swap_peak_mb": 350.0}}
		if mem != nil {
			counts["mem"] = mem
		}
		return bpStartCleanResult{
			Machine: map[string]any{
				"swap_mb": start["swap_mb"], "swapin_mb": start["swapin_mb"], "swapout_mb": start["swapout_mb"],
				"ncores": start["ncores"], "available_mb": start["available_mb"],
			},
			Cell: bpCellResult{Err: cellErr, Counts: counts},
		}
	}

	for _, tc := range []struct {
		name    string
		mem     map[string]any
		cellErr string
		want    string // "" is no void
	}{
		{"server swapped nothing", map[string]any{"server_swap_peak_mib": 0.0}, "", ""},
		{"server swapped", map[string]any{"server_swap_peak_mib": 12.5}, "", "the server swapped 12.5 MiB"},
		{"server swapped one page", map[string]any{"server_swap_peak_mib": 16.0 / 1024}, "", "the server swapped 0.01562 MiB"},
		{"server swap unread", map[string]any{"server_swap_peak_mib": nil, "server_swap_error": "no reading here"}, "", "server swap unreadable (no reading here)"},
		{"no memory record", nil, "", "server swap unreadable (the cell has no memory record)"},
		{"failed before its memory was read", nil, "server did not come up", ""},
		{"failed after its server swapped", map[string]any{"server_swap_peak_mib": 12.5}, "request failed", "the server swapped 12.5 MiB"},
	} {
		var out bytes.Buffer
		res := bpApplyCellEndCheck(&bpConfig{}, mkRes(tc.mem, tc.cellErr), 1024, func() map[string]any { return end }, map[string]string{}, &out)
		why, _ := res.Cell.Counts["swap"].(map[string]any)["swap_void"].(string)
		if (tc.want == "") != (why == "") || !strings.Contains(why, tc.want) {
			t.Errorf("%s: void %q, want %q", tc.name, why, tc.want)
		}
		if !strings.Contains(out.String(), "# system swap (recorded, never a void): grew +250.0 MB, swap-ins +0 MB, swap-outs +250.0 MB") {
			t.Errorf("%s: printed %q, want the system readings", tc.name, out.String())
		}
	}
}

// TestBPCheckSwapScope: the server's own swap is the only scope, and "system" is refused with the rule rather than taken as
// a typing error.
func TestBPCheckSwapScope(t *testing.T) {
	if err := bpCheckSwapScope("-swap-scope", bpSwapScope); err != nil || bpSwapScope != "process" {
		t.Errorf("scope %q: %v, want process accepted", bpSwapScope, err)
	}
	if err := bpCheckSwapScope("-swap-scope", "system"); err == nil || !strings.Contains(err.Error(), "system swap never voids a cell") {
		t.Errorf("system: %v, want a refusal that states the rule", err)
	}
	if err := bpCheckSwapScope("BENCH_SWAP_SCOPE", "sytem"); err == nil || !strings.Contains(err.Error(), `BENCH_SWAP_SCOPE: "sytem" is not process`) {
		t.Errorf("a misspelling: %v", err)
	}
	t.Setenv("BENCH_SWAP_SCOPE", "system")
	if _, err := bpLoadConfig(filepath.Join(t.TempDir(), "out.json")); err == nil || !strings.Contains(err.Error(), "BENCH_SWAP_SCOPE: system swap never voids a cell") {
		t.Errorf("BENCH_SWAP_SCOPE=system: %v, want a refusal", err)
	}
}

func TestBenchPeerSuite_UnifiedSessionAndGrade(t *testing.T) {
	t.Setenv("BENCH_MAX_LOADAVG", "999")
	dir := t.TempDir()
	logPath := filepath.Join(dir, "fake.jsonl")
	cfg := bpFakeConfig(t, logPath, "BP_FAKE_PROMPT_TOKENS=128")
	cfg.IdleGate = "load"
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
// must still appear, as an error record and an error arm that grade VOID, rather than drop out of the files. The server's own
// swap decides: system swap growth during the session or by its end is recorded and voids nothing, a server that swapped
// voids, and so does one whose swap was not read.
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
	// growingSwap reads 0 MB of system swap at the session's start and 500 MB at every later reading.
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
	// endSwap reads 0 MB of system swap at each cell's start and 500 MB at its end.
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

	// serverMem reads every server as one process holding swapKB of swap, -1 being a server it cannot read. The harness's own
	// process always reads 0, so the preflight passes.
	serverMem := func(swapKB int64) func(string) bpMemSource {
		return func(string) bpMemSource {
			return bpMemSource{HostKind: bpMemHostLinux, SwapKind: "test reading",
				Tree: func(root int) []bpProc { return []bpProc{{PID: root, Name: "server"}} },
				HostPeak: func(pid int) (int64, int64, bool) {
					if pid == os.Getpid() {
						return 1024, 0, true
					}
					return 1024, swapKB, true
				}}
		}
	}

	cases := []struct {
		name     string
		swap     func() *bpSwapWatch
		machine  func() map[string]any
		wantVoid string
		// peerFails replaces the peer's server with one that cannot start: its session writes no records of its own.
		peerFails bool
		mem       func(string) bpMemSource
	}{
		{"clean", cleanSwap, cleanMachine, "", false, serverMem(0)},
		{"peerServerFails", cleanSwap, cleanMachine, "", true, serverMem(0)},
		{"systemSwapDuringSession", growingSwap, cleanMachine, "", false, serverMem(0)},
		{"systemSwapAtEnd", cleanSwap, endSwap(), "", false, serverMem(0)},
		{"serverSwapped", cleanSwap, cleanMachine, "the server swapped 12.0 MiB", false, serverMem(12 << 10)},
		{"serverSwapUnread", cleanSwap, cleanMachine, "server swap unreadable (process ", false, serverMem(-1)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			cfg := bpFakeConfig(t, filepath.Join(dir, "fake.jsonl"), "BP_FAKE_PROMPT_TOKENS=128")
			cfg.IdleGate = "load"
			cfg.ContinueOnVoid = true
			cfg.AllowNoIdentity = true
			cfg.StopSettle = 0
			cfg.Probes.Swap = tc.swap
			cfg.Probes.Machine = tc.machine
			cfg.Probes.Mem = tc.mem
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
				if tc.name == "systemSwapDuringSession" && swapRec["swap_growth_mb"] != 500.0 {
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
