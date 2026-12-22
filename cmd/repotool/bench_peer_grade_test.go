package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

const bpgNovember = "docs/measurements/peer-reanchor-2026-11-19/results"

// bpgRowName names a graded row the way a reader finds it in the record.
func bpgRowName(r map[string]any) string {
	if _, firstToken := r["K"]; firstToken {
		return fmt.Sprintf("%v first token at %v vs %v: %v", r["model"], r["K"], r["peer"], r["outcome"])
	}
	return fmt.Sprintf("%v %v depth %v %v vs %v: %v", r["backend"], r["model"], r["depth"], r["config"], r["peer"], r["outcome"])
}

// TestBenchPeerGrade_reproducesNovemberRows grades the committed result files of the 2026-11-19 re-anchor and requires
// every row the November grader committed, value for value and key for key, in its order. Each subtest is one result
// file and logs the rows it reproduced.
func TestBenchPeerGrade_reproducesNovemberRows(t *testing.T) {
	root := clFindRepoRoot()
	want, err := os.ReadFile(filepath.Join(root, bpgNovember, "grade-2026-11-20.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	var got bytes.Buffer
	if err := bpgGrade([]string{filepath.Join(root, bpgNovember, "cuda"), filepath.Join(root, bpgNovember, "cpu")}, &got); err != nil {
		t.Fatal(err)
	}
	wantLines := strings.Split(strings.TrimSpace(string(want)), "\n")
	gotLines := strings.Split(strings.TrimSpace(got.String()), "\n")
	if len(gotLines) != len(wantLines) {
		t.Fatalf("graded %d lines, the committed file has %d", len(gotLines), len(wantLines))
	}
	files, rows := 0, 0
	outcomes := map[string]int{}
	var sub *testing.T
	check := func(i int) {
		w, g := wantLines[i], gotLines[i]
		var wr, gr map[string]any
		if err := json.Unmarshal([]byte(w), &wr); err != nil {
			sub.Fatalf("committed line %d: %v", i+1, err)
		}
		if err := json.Unmarshal([]byte(g), &gr); err != nil {
			sub.Fatalf("graded line %d: %v", i+1, err)
		}
		name := bpgRowName(wr)
		if !reflect.DeepEqual(gr, wr) {
			sub.Errorf("line %d, %s:\n got %s\nwant %s", i+1, name, g, w)
			return
		}
		if gk, wk := bpgKeyOrder(g), bpgKeyOrder(w); !reflect.DeepEqual(gk, wk) {
			sub.Errorf("line %d, %s: keys %v, want %v", i+1, name, gk, wk)
		}
		rows++
		outcomes[wr["outcome"].(string)]++
		sub.Logf("reproduced: %s", name)
	}
	for i := 0; i < len(wantLines); {
		header := wantLines[i]
		if !strings.HasPrefix(header, "## ") || gotLines[i] != header {
			t.Fatalf("line %d: got %q, want the file header %q", i+1, gotLines[i], header)
		}
		files++
		j := i + 1
		t.Run(strings.TrimPrefix(header, "## "), func(st *testing.T) {
			sub = st
			for ; j < len(wantLines) && !strings.HasPrefix(wantLines[j], "## "); j++ {
				check(j)
			}
		})
		for ; j < len(wantLines) && !strings.HasPrefix(wantLines[j], "## "); j++ {
		}
		i = j
	}
	wantOutcomes := map[string]int{"AHEAD": 44, "BEHIND": 18, "LEVEL": 5, "VOID": 3, "AMBIGUOUS-HIGH": 4}
	if files != 9 || rows != 74 || !reflect.DeepEqual(outcomes, wantOutcomes) {
		t.Errorf("reproduced %d rows of %d files with outcomes %v; want 74 rows of 9 files with %v", rows, files, outcomes, wantOutcomes)
	}
}

// bpgKeyOrder is a JSON object's top-level keys in the order they appear.
func bpgKeyOrder(line string) []string {
	dec := json.NewDecoder(strings.NewReader(line))
	var keys []string
	depth := 0
	for {
		tok, err := dec.Token()
		if err != nil {
			return keys
		}
		switch v := tok.(type) {
		case json.Delim:
			if v == '{' || v == '[' {
				depth++
			} else {
				depth--
			}
		case string:
			if depth == 1 {
				keys = append(keys, v)
				var skip json.RawMessage
				if err := dec.Decode(&skip); err != nil {
					return keys
				}
			}
		}
	}
}

func TestBenchPeerGrade_memoryLabel(t *testing.T) {
	for _, c := range []struct {
		name          string
		goinfer, peer []float64
		want          string
	}{
		{"every run over 5% lower", []float64{900, 910, 905}, []float64{1000, 1000, 1000}, "LOWER"},
		{"every run over 5% higher", []float64{1100, 1060, 1200}, []float64{1000, 1000, 1000}, "HIGHER"},
		{"one run inside 5%", []float64{900, 960, 905}, []float64{1000, 1000, 1000}, "LEVEL"},
		{"runs on both sides", []float64{900, 1100, 900}, []float64{1000, 1000, 1000}, "LEVEL"},
		{"exactly 5% lower", []float64{950}, []float64{1000}, "LEVEL"},
		{"exactly 5% higher", []float64{1050}, []float64{1000}, "LEVEL"},
		{"no runs", nil, nil, "MISSING"},
	} {
		if got := bpgMemLabel(c.goinfer, c.peer); got != c.want {
			t.Errorf("%s: %s, want %s", c.name, got, c.want)
		}
	}
}

// bpgCell is one decode record as the harness writes it.
func bpgCell(engine string, runs []float64, mem map[string]any, extra map[string]any) map[string]any {
	c := map[string]any{
		"engine": engine, "backend": "cuda", "model": "1.5B", "depth": 128, "config": "greedy", "runs": runs,
		"machine": map[string]any{"loadavg": []float64{0.5, 0.4, 0.3}, "available_mb": 60000},
		"counts": map[string]any{
			"tokens": 1536, "token_gate": map[string]any{"verdict": "ok"}, "decode_path": "cuda-resident (int4)",
			"swap": map[string]any{"swap_void": nil}, "mem": mem,
		},
	}
	for k, v := range extra {
		if k == "swap_void" {
			c["counts"].(map[string]any)["swap"] = map[string]any{"swap_void": v}
		} else {
			c[k] = v
		}
	}
	return c
}

func bpgMem(hostRuns []float64, deviceRuns []float64) map[string]any {
	m := map[string]any{"host_kind": bpMemHostLinux, "host_peak_mib": hostRuns[len(hostRuns)-1], "host_peak_mib_runs": hostRuns, "device_kind": nil, "device_peak_mib": nil}
	if deviceRuns != nil {
		m["device_kind"], m["device_peak_mib"], m["device_peak_mib_runs"] = bpMemDeviceCUDA, deviceRuns[len(deviceRuns)-1], deviceRuns
	}
	return m
}

// bpgGradeDecode writes cells as a decode result file and grades it; the rows come back keyed by peer.
func bpgGradeDecode(t *testing.T, cells ...map[string]any) map[string]map[string]any {
	t.Helper()
	recs := append([]map[string]any{{"kind": "provenance", "gpu": map[string]any{"driver": "620.70.06"}, "ctx_pin": 0}}, cells...)
	return bpgGradeDoc(t, recs)
}

func bpgGradeDoc(t *testing.T, doc any) map[string]map[string]any {
	t.Helper()
	path := filepath.Join(t.TempDir(), "a.json")
	b, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := bpgGrade([]string{path}, &out); err != nil {
		t.Fatal(err)
	}
	rows := map[string]map[string]any{}
	for _, line := range strings.Split(strings.TrimSpace(out.String()), "\n")[1:] {
		var r map[string]any
		if err := json.Unmarshal([]byte(line), &r); err != nil {
			t.Fatalf("row %q: %v", line, err)
		}
		rows[fmt.Sprint(r["peer"])] = r
	}
	return rows
}

func bpgLabel(row map[string]any, kind string) any {
	m, _ := row[kind].(map[string]any)
	return m["label"]
}

// TestBenchPeerGrade_memoryRows grades decode cells that carry the harness's memory record: the host and the device
// figure each get their own label from every run, a row void for speed is void for memory, and an arm whose reading
// failed is MISSING, not LEVEL.
func TestBenchPeerGrade_memoryRows(t *testing.T) {
	g := bpgCell("goinfer", []float64{200, 201, 202}, bpgMem([]float64{900, 900, 905}, []float64{3000, 3100, 3100}), nil)
	rows := bpgGradeDecode(t, g,
		bpgCell("ollama", []float64{100, 100, 100}, bpgMem([]float64{1500, 1500, 1500}, []float64{2500, 2500, 2500}), nil),
		bpgCell("llamacpp", []float64{100, 100, 100}, bpgMem([]float64{905, 1500, 1500}, []float64{3050, 3100, 3100}), nil))
	if r := rows["ollama"]; r["outcome"] != "AHEAD" || bpgLabel(r, "mem_host") != "LOWER" || bpgLabel(r, "mem_device") != "HIGHER" {
		t.Errorf("vs ollama: %v; want AHEAD with host memory LOWER and device memory HIGHER", r)
	}
	host, _ := rows["ollama"]["mem_host"].(map[string]any)
	if host["goinfer_mib"] != 905.0 || host["peer_mib"] != 1500.0 || !reflect.DeepEqual(host["pairs"], []any{0.6, 0.6, 0.603}) {
		t.Errorf("mem_host = %v, want each engine's MiB and the three pairs", host)
	}
	if r := rows["llamacpp"]; bpgLabel(r, "mem_host") != "LEVEL" || bpgLabel(r, "mem_device") != "LEVEL" {
		t.Errorf("vs llama.cpp: host %v device %v; want LEVEL for both (one run inside 5%%)", bpgLabel(r, "mem_host"), bpgLabel(r, "mem_device"))
	}

	rows = bpgGradeDecode(t, g, bpgCell("ollama", []float64{100, 100, 100}, bpgMem([]float64{1500, 1500, 1500}, []float64{2500, 2500, 2500}),
		map[string]any{"swap_void": "swap grew 300 MB during the cell"}))
	if r := rows["ollama"]; r["outcome"] != "VOID" || bpgLabel(r, "mem_host") != "VOID" || bpgLabel(r, "mem_device") != "VOID" {
		t.Errorf("a cell void for speed: outcome %v, host %v, device %v; want VOID for all three", r["outcome"], bpgLabel(r, "mem_host"), bpgLabel(r, "mem_device"))
	}

	failed := bpgMem([]float64{1500, 1500, 1500}, nil)
	failed["device_kind"], failed["device_error"] = bpMemDeviceCUDA, "nvidia-smi: no per-process memory in \"1779, [N/A]\""
	rows = bpgGradeDecode(t, g, bpgCell("ollama", []float64{100, 100, 100}, failed, nil))
	device, _ := rows["ollama"]["mem_device"].(map[string]any)
	if why, _ := device["why"].(string); device["label"] != "MISSING" || !strings.Contains(why, "[N/A]") || device["peer_mib"] != nil ||
		len(device["pairs"].([]any)) != 0 || bpgLabel(rows["ollama"], "mem_host") != "LOWER" {
		t.Errorf("a failed device reading: %v; want MISSING with the error and no figure for that arm, and the host label still given", device)
	}

	lost := bpgMem([]float64{1500, 1500, 1500}, nil)
	lost["host_peak_mib"], lost["host_peak_mib_runs"] = nil, []any{nil, nil, nil}
	lost["host_error"], lost["host_lower_bound_mib"] = "exited before the last read, after being part of a run: 4242 ollama (1400 MiB at its last read)", 1500.0
	rows = bpgGradeDecode(t, g, bpgCell("ollama", []float64{100, 100, 100}, lost, nil))
	host, _ = rows["ollama"]["mem_host"].(map[string]any)
	if why, _ := host["why"].(string); host["label"] != "MISSING" || !strings.Contains(why, "4242 ollama") || host["peer_mib"] != nil {
		t.Errorf("a peer whose runner exited before the last read: %v; want MISSING naming the process and no figure", host)
	}

	zero := bpgMem([]float64{1500, 1500, 1500}, []float64{0, 0, 0})
	for _, c := range []struct {
		name          string
		goinfer, peer map[string]any
	}{
		{"the peer's device reading is zero", g["counts"].(map[string]any)["mem"].(map[string]any), zero},
		{"goinfer's device reading is zero", zero, bpgMem([]float64{1500, 1500, 1500}, []float64{2500, 2500, 2500})},
	} {
		rows = bpgGradeDecode(t, bpgCell("goinfer", []float64{200, 201, 202}, c.goinfer, nil), bpgCell("ollama", []float64{100, 100, 100}, c.peer, nil))
		device, _ = rows["ollama"]["mem_device"].(map[string]any)
		if why, _ := device["why"].(string); rows["ollama"]["outcome"] != "AHEAD" || device["label"] != "MISSING" || !strings.Contains(why, "reading of zero") {
			t.Errorf("%s: outcome %v, mem_device %v; want the row graded and the device comparison MISSING for a zero", c.name, rows["ollama"]["outcome"], device)
		}
	}

	rows = bpgGradeDecode(t, bpgCell("goinfer", []float64{200, 201, 202}, nil, nil), bpgCell("ollama", []float64{100, 100, 100}, nil, nil))
	if _, has := rows["ollama"]["mem_host"]; has {
		t.Errorf("a file with no memory record got a memory row: %v", rows["ollama"])
	}
}

// TestBenchPeerGrade_bridgeAndBlocks: the old Ollama beside the current one is reported with its pairs and not graded,
// a cell without it gets no row for it, and a cell run as A B B A blocks pairs its runs inside each block, by index.
func TestBenchPeerGrade_bridgeAndBlocks(t *testing.T) {
	block := func(engine string, n int, runs ...float64) map[string]any {
		return bpgCell(engine, runs, nil, map[string]any{"block": n})
	}
	rows := bpgGradeDecode(t,
		block("goinfer", 0, 200, 202), block("ollama", 0, 100, 100), block("ollama", 1, 100, 100), block("goinfer", 1, 204, 206),
		block("ollama_old", 1, 51, 51), block("ollama_old", 0, 50, 50),
		bpgCell("goinfer", []float64{300}, nil, map[string]any{"depth": 3900}), bpgCell("ollama", []float64{100}, nil, map[string]any{"depth": 3900}))
	if r := rows["ollama"]; r["depth"] != 3900.0 {
		t.Fatalf("rows keyed by peer keep the last cell: %v", r)
	}
	if _, has := rows["ollama_old"]; !has || rows["ollama_old"]["depth"] != 128.0 {
		t.Fatalf("the cell without the old Ollama got a row for it, or the one with it got none: %v", rows["ollama_old"])
	}
	old := rows["ollama_old"]
	if old["outcome"] != "REPORTED" || !reflect.DeepEqual(old["pairs"], []any{4.0, 4.04, 4.0, 4.039}) {
		t.Errorf("bridge row = %v; want REPORTED, with each block's goinfer runs over the same block's old-Ollama runs", old)
	}
}

// TestBenchPeerGrade_voids: a block one arm did not run voids the row instead of shifting the pairs, as does a later
// block decoded on the CPU; a run of zero, arms the harness marked as different quant classes, and a first-token session
// the harness refused are VOID with the reason, and grading goes on to the rows after them.
func TestBenchPeerGrade_voids(t *testing.T) {
	block := func(engine string, n int, extra map[string]any, runs ...float64) map[string]any {
		c := bpgCell(engine, runs, nil, map[string]any{"block": n})
		maps.Copy(c, extra)
		return c
	}
	noRuns := block("ollama", 1, map[string]any{"error": "server did not come up"})
	rows := bpgGradeDecode(t, block("goinfer", 0, nil, 200, 202), block("ollama", 0, nil, 100, 100), block("goinfer", 1, nil, 204, 206), noRuns)
	if r := rows["ollama"]; r["outcome"] != "VOID" || r["why"] != "block 1: ollama has no runs" || !reflect.DeepEqual(r["pairs"], []any{2.0, 2.02}) {
		t.Errorf("a block the peer did not run: %v; want VOID naming the block, with only block 0 paired", r)
	}

	cpuBlock := block("goinfer", 1, nil, 204, 206)
	cpuBlock["counts"].(map[string]any)["decode_path"] = "cpu (int4)"
	rows = bpgGradeDecode(t, block("goinfer", 0, nil, 200, 202), block("ollama", 0, nil, 100, 100), cpuBlock, block("ollama", 1, nil, 100, 100))
	if r := rows["ollama"]; r["outcome"] != "VOID" {
		t.Errorf("a second block decoded on the CPU: outcome %v, want VOID", r["outcome"])
	}

	rows = bpgGradeDecode(t,
		bpgCell("goinfer", []float64{200, 201, 202}, nil, nil), bpgCell("ollama", []float64{100, 0, 100}, nil, nil),
		bpgCell("llamacpp", []float64{100, 100, 100}, nil, nil))
	if r := rows["ollama"]; r["outcome"] != "VOID" || r["why"] != "ollama: a reading of zero" {
		t.Errorf("a peer run of zero: %v; want VOID with the reason", r)
	}
	if r := rows["llamacpp"]; r["outcome"] != "AHEAD" {
		t.Errorf("the row after a void one: %v; want it graded", r)
	}

	rows = bpgGradeDecode(t,
		bpgCell("goinfer", []float64{200, 201, 202}, nil, map[string]any{"quant_matched": false, "quant_class": "8-bit"}),
		bpgCell("ollama", []float64{100, 100, 100}, nil, map[string]any{"quant_class": "4-bit"}))
	if r := rows["ollama"]; r["outcome"] != "VOID" || r["why"] != "quant classes differ: goinfer 8-bit, ollama 4-bit" {
		t.Errorf("arms of different quant classes: %v; want VOID with the classes", r)
	}

	arm := func(ms []float64, class string) map[string]any {
		return map[string]any{"ttft_ms_all": ms, "ttft_ms_median": ms[0], "quant_class": class, "quant_matched": true}
	}
	doc := map[string]any{
		"header": map[string]any{"backend": "cuda"},
		"cells": []map[string]any{{"model": "1.5B", "depth": 512,
			"goinfer": arm([]float64{100, 100}, "4-bit"), "ollama": arm([]float64{200, 200}, "4-bit"), "llamacpp": arm([]float64{200, 200}, "8-bit")}},
	}
	rows = bpgGradeDoc(t, doc)
	if rows["ollama"]["outcome"] != "AHEAD" || rows["llamacpp"]["outcome"] != "VOID" || rows["llamacpp"]["why"] != "quant classes differ: goinfer 4-bit, llamacpp 8-bit" {
		t.Errorf("first token, llama.cpp of another class: ollama %v, llamacpp %v; want AHEAD and VOID with the classes", rows["ollama"], rows["llamacpp"])
	}
	doc["refused"] = "REFUSING: goinfer 1.5B TTFT barely moved across depths"
	rows = bpgGradeDoc(t, doc)
	for _, peer := range []string{"ollama", "llamacpp"} {
		if why, _ := rows[peer]["why"].(string); rows[peer]["outcome"] != "VOID" || !strings.Contains(why, "the harness refused the session: REFUSING: goinfer 1.5B") || rows[peer]["pairs"] != nil {
			t.Errorf("a refused session, vs %s: %v; want VOID with the refusal and no pairs", peer, rows[peer])
		}
	}
}

// TestBenchPeerGrade_firstToken grades a first-token file with every peer: the ratio is the peer's time over goinfer's,
// llama.cpp and mlx-lm get rows as Ollama does, and a void token gate, a failed arm or a GPU cell decoded on the CPU is
// VOID with its memory.
func TestBenchPeerGrade_firstToken(t *testing.T) {
	arm := func(ms []float64, hostRuns []float64, extra map[string]any) map[string]any {
		a := map[string]any{
			"ttft_ms_all": ms, "ttft_ms_median": ms[len(ms)/2], "prompt_tokens": 520,
			"token_gate": map[string]any{"verdict": "ok"}, "swap": map[string]any{"swap_void": nil}, "mem": bpgMem(hostRuns, nil),
		}
		maps.Copy(a, extra)
		return a
	}
	fast, slow := []float64{100, 101, 100, 102, 100, 101}, []float64{200, 202, 200, 204, 200, 202}
	lowMem, highMem := []float64{800, 800, 800, 800, 800, 800}, []float64{1000, 1000, 1000, 1000, 1000, 1000}
	doc := map[string]any{
		"header": map[string]any{"backend": "cuda"},
		"cells": []map[string]any{{
			"model": "1.5B", "depth": 512, "calibrated_tokens": 512,
			"goinfer":    arm(fast, lowMem, map[string]any{"decode_path": "cuda-resident (int4)"}),
			"ollama":     arm(slow, highMem, nil),
			"llamacpp":   arm(fast, highMem, map[string]any{"token_gate": map[string]any{"verdict": "void", "reason": "engine reported no prompt-token count"}}),
			"mlx":        map[string]any{"error": "server did not come up: out of memory"},
			"ollama_old": arm(slow, highMem, nil),
		}},
	}
	rows := bpgGradeDoc(t, doc)
	if r := rows["ollama"]; r["outcome"] != "AHEAD" || r["median"] != 2.0 || r["n"] != 6.0 || bpgLabel(r, "mem_host") != "LOWER" {
		t.Errorf("vs ollama: %v; want AHEAD at a median of 2 over 6 requests with host memory LOWER", r)
	}
	if r := rows["llamacpp"]; r["outcome"] != "VOID" || bpgLabel(r, "mem_host") != "VOID" || !reflect.DeepEqual(r["token_gates"], []any{"ok", "void"}) {
		t.Errorf("vs llama.cpp with a void token gate: %v; want VOID for speed and memory", r)
	}
	if r := rows["mlx"]; r["outcome"] != "VOID" || r["why"] != "mlx: server did not come up: out of memory" {
		t.Errorf("vs an mlx arm that failed: %v; want VOID with the arm's error", r)
	}
	if r := rows["ollama_old"]; r["outcome"] != "REPORTED" {
		t.Errorf("vs the old Ollama: outcome %v, want REPORTED", r["outcome"])
	}

	doc["cells"].([]map[string]any)[0]["goinfer"] = arm(fast, lowMem, map[string]any{"decode_path": "cpu (int4)"})
	if r := bpgGradeDoc(t, doc)["ollama"]; r["outcome"] != "VOID" {
		t.Errorf("a cuda cell goinfer decoded on the CPU: outcome %v, want VOID", r)
	}
}

func TestBenchPeerGrade_coldStartAndMultiTurn(t *testing.T) {
	// Blocked decode records with cold_start_ms across two A B B A blocks.
	mkRec := func(engine string, block int, rate, coldMS float64, swapVoid any) map[string]any {
		return map[string]any{
			"engine": engine, "backend": "metal", "model": "1.5B", "depth": 128, "config": "greedy",
			"block": block, "runs": []float64{rate},
			"counts": map[string]any{
				"tokens": 64, "token_gate": map[string]any{"verdict": "ok"},
				"decode_path": "metal-resident (int4)", "swap": map[string]any{"swap_void": swapVoid},
				"cold_start_ms": coldMS,
			},
			"machine": map[string]any{"loadavg": []float64{1.0}, "available_mb": 8000},
		}
	}
	recs := []map[string]any{
		{"kind": "provenance", "ctx_pin": 4096},
		mkRec("goinfer", 0, 100, 500, nil),
		mkRec("ollama", 0, 90, 1000, nil),
		mkRec("goinfer", 1, 100, 520, nil),
		mkRec("ollama", 1, 90, 1040, nil),
	}
	recsJSON, err := json.Marshal(recs)
	if err != nil {
		t.Fatal(err)
	}
	var parsed []map[string]any
	if err := json.Unmarshal(recsJSON, &parsed); err != nil {
		t.Fatal(err)
	}
	rows := bpgDecode("suite.json", parsed)
	if len(rows) != 1 {
		t.Fatalf("got %d rows, want 1", len(rows))
	}
	raw, err := json.Marshal(rows[0])
	if err != nil {
		t.Fatal(err)
	}
	var got map[string]any
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatal(err)
	}
	if got["cold_start_ms_g"] != 510.0 || got["cold_start_ms_p"] != 1020.0 || got["cold_start_ratio"] != 2.0 || got["cold_start_label"] != "AHEAD" {
		t.Errorf("cold start decode grading: got %v", got)
	}
	if !reflect.DeepEqual(got["cold_start_pairs"], []any{2.0, 2.0}) {
		t.Errorf("cold_start_pairs = %v, want [2 2]", got["cold_start_pairs"])
	}

	// First-token cell with cold_start_ms and multi_turn.
	arm := func(ms []float64, coldMS, mtCold, mtWarm float64, extra map[string]any) map[string]any {
		a := map[string]any{
			"ttft_ms_all": ms, "ttft_ms_median": ms[0], "prompt_tokens": 512,
			"token_gate": map[string]any{"verdict": "ok"}, "swap": map[string]any{"swap_void": nil},
			"cold_start_ms": coldMS,
			"cache_speedup": mtCold / mtWarm,
			"multi_turn":    map[string]any{"cold_ms": mtCold, "warm_ms": mtWarm, "speedup": mtCold / mtWarm},
		}
		maps.Copy(a, extra)
		return a
	}
	fast := []float64{100, 100, 100, 100, 100, 100}
	doc := map[string]any{
		"header": map[string]any{"backend": "cpu"},
		"cells": []map[string]any{{
			"model": "G20", "depth": 512,
			"goinfer": arm(fast, 1200, 6800, 340, map[string]any{"decode_path": "cpu (int4)"}),
			"ollama":  arm(fast, 1800, 3600, 360, nil),
		}},
	}
	ftRows := bpgGradeDoc(t, doc)
	r := ftRows["ollama"]
	if r["cold_start_ratio"] != 1.5 || r["cold_start_label"] != "AHEAD" {
		t.Errorf("first-token cold_start: got %v", r)
	}
	mt, _ := r["multi_turn"].(map[string]any)
	if mt == nil || mt["goinfer_warm_ms"] != 340.0 || mt["peer_warm_ms"] != 360.0 || mt["warm_ratio"] != 1.059 || mt["label"] != "AHEAD" {
		t.Errorf("multi_turn grading: got %v", mt)
	}
	// Void propagates to cold_start_label and multi_turn.label.
	doc["cells"].([]map[string]any)[0]["goinfer"].(map[string]any)["swap"] = map[string]any{"swap_void": "swapped"}
	rv := bpgGradeDoc(t, doc)["ollama"]
	if rv["cold_start_label"] != "VOID" || rv["multi_turn"].(map[string]any)["label"] != "VOID" {
		t.Errorf("void propagation: cold_start_label=%v multi_turn=%v", rv["cold_start_label"], rv["multi_turn"])
	}
}
