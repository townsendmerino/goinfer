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
