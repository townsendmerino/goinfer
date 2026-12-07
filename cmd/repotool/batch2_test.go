package main

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestEvaluatePRCovered(t *testing.T) {
	const (
		sha     = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
		parent1 = "1111111111111111111111111111111111111111"
		parent2 = "2222222222222222222222222222222222222222"
		tree    = "3333333333333333333333333333333333333333"
	)
	gitOK := func(args ...string) (string, error) {
		if args[0] == "rev-list" {
			return sha + " " + parent1 + " " + parent2, nil
		}
		return tree, nil
	}
	mergedAt := "2026-12-06T00:00:00Z"
	apiOK := func(path string) ([]byte, error) {
		if strings.HasPrefix(path, "commits/") {
			return json.Marshal([]prCoveredPull{{
				Number: 42, MergedAt: &mergedAt, MergeCommitSHA: sha,
				Head: struct {
					SHA string `json:"sha"`
				}{SHA: parent2},
			}})
		}
		return json.Marshal(struct {
			WorkflowRuns []prCoveredRun `json:"workflow_runs"`
		}{WorkflowRuns: []prCoveredRun{{
			ID: 99, HeadSHA: parent2, Status: "completed", Conclusion: "success", CreatedAt: "2026-12-06T00:00:00Z",
		}}})
	}
	dlOK := func(runID int64) (string, bool) {
		return "docs_only=false\nbackend_only=false\ntree=" + tree + "\n", true
	}

	ok, reason := evaluatePRCovered(sha, "refs/heads/main", "push", gitOK, apiOK, dlOK)
	if !ok {
		t.Fatalf("expected covered=true, got false (%s)", reason)
	}
	ok, _ = evaluatePRCovered(sha, "refs/heads/other", "push", gitOK, apiOK, dlOK)
	if ok {
		t.Fatalf("non-main ref must not be covered")
	}
	ok, _ = evaluatePRCovered(sha, "refs/heads/main", "push", gitOK, apiOK, func(int64) (string, bool) {
		return "docs_only=true\ntree=" + tree + "\n", true
	})
	if ok {
		t.Fatalf("docs_only=true run must not cover full matrix")
	}
	ok, _ = evaluatePRCovered(sha, "refs/heads/main", "push", gitOK, apiOK, func(int64) (string, bool) {
		return "docs_only=false\ntree=deadbeef\n", true
	})
	if ok {
		t.Fatalf("mismatched tree must not be covered")
	}
}

func TestCIFlakes_parsingAndRecords(t *testing.T) {
	testJSON := `{"Action":"fail","Package":"p/a","Test":"TestTwo"}` + "\n" +
		`{"Action":"fail","Package":"p/a","Test":"TestOne/sub"}` + "\n" +
		`{"Action":"fail","Package":"p/b"}` + "\n"
	got := failedTestsFromTestJSON(testJSON)
	want := []string{"TestOne/sub", "TestTwo", "p/b (package)"}
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("failedTestsFromTestJSON = %v, want %v", got, want)
	}

	logWithFails := "2026-11-27T04:04:58.8168616Z \x1b[31m--- FAIL: TestServe_x (0.1s)\x1b[0m\n" +
		"2026-11-27T04:04:58.8168616Z --- FAIL: TestServe_y/case_2 (0.2s)\n"
	ts, tail := failedTestsFromLog(logWithFails)
	if strings.Join(ts, ",") != "TestServe_x,TestServe_y/case_2" || tail != "" {
		t.Fatalf("failedTestsFromLog = (%v, %q)", ts, tail)
	}

	runs := []flakesRun{{ID: 10, RunAttempt: 2, HeadSHA: "abcdef123456", Event: "push", HeadBranch: "main"}}
	jobs := map[[2]int64][]flakesJob{
		{10, 1}: {{ID: 1, Name: "lint", Conclusion: "failure"}},
		{10, 2}: {{ID: 2, Name: "lint", Conclusion: "success"}},
	}
	recs := flakesBuildRecords(runs, jobs, func(flakesRun, flakesJob) ([]string, string) {
		return []string{"TestFlaky"}, ""
	})
	if len(recs) != 1 || recs[0].RerunPassed == nil || !*recs[0].RerunPassed {
		t.Fatalf("unexpected records: %+v", recs)
	}
	md := flakesMarkdown(recs, "2026-12-06T00:00:00Z")
	if !strings.Contains(md, "TestFlaky") || !strings.Contains(md, "| yes |") {
		t.Fatalf("unexpected markdown:\n%s", md)
	}
}

func TestCommentCensus_markersAndTreeIDs(t *testing.T) {
	src := "package p\n\n" +
		"//go:build linux\n\n" +
		"// Foo handles M-35 and F32 weights.\n" +
		"func Foo() string {\n" +
		"\treturn `// M-99 inside raw string`\n" +
		"}\n"
	ids := ccTreeIDs(src)
	if len(ids) != 1 || ids[0].id != "M-35" {
		t.Fatalf("ccTreeIDs = %+v, want only M-35 (F32 is allowlisted, M-99 is in raw string)", ids)
	}

	ms := ccMarkers("// fixed on 2026-10-01 in deadbeef1 for M-35 (12.5 ms) at foo.go:42")
	kinds := make(map[string]bool)
	for _, m := range ms {
		kinds[m.kind] = true
	}
	for _, want := range []string{"date", "commit id", "tracker id", "figure with a unit", "file.go:NNN"} {
		if !kinds[want] {
			t.Errorf("ccMarkers missing kind %q in %+v", want, ms)
		}
	}
}
