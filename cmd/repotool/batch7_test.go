package main

import (
	"bytes"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

func TestTouched_everyEntryMatchesTree(t *testing.T) {
	root := ccRepoRoot()
	probs := tsProblems(root, tsScans)
	if len(probs) > 0 {
		t.Fatalf("tsScans has %d stale entries:\n%s", len(probs), strings.Join(probs, "\n"))
	}
	for name, why := range tsExcluded {
		if name == "" || why == "" {
			t.Fatalf("empty entry in tsExcluded: %q -> %q", name, why)
		}
	}
}

func TestTouched_everyScriptTestIsInWorkflowOrLocalOnly(t *testing.T) {
	root := ccRepoRoot()
	c := &touchedCtx{root: root, scans: tsScans, out: &bytes.Buffer{}, errOut: &bytes.Buffer{}}
	covered := make(map[string]bool)
	for _, wf := range c.workflowTests() {
		covered[wf] = true
	}
	for loc := range touchedLocalOnly {
		covered[loc] = true
	}
	entries, err := os.ReadDir(filepath.Join(root, "scripts"))
	if err != nil {
		t.Fatal(err)
	}
	var unlisted []string
	for _, e := range entries {
		if touchedTestScriptRe.MatchString(e.Name()) {
			rel := "scripts/" + e.Name()
			if !covered[rel] {
				unlisted = append(unlisted, rel)
			}
		}
	}
	if len(unlisted) > 0 {
		t.Fatalf("script tests neither in .github/workflows nor touchedLocalOnly: %v", unlisted)
	}
}

func TestTouched_lintStepsMatchCI(t *testing.T) {
	root := ccRepoRoot()
	ciRaw, err := os.ReadFile(filepath.Join(root, ".github", "workflows", "ci.yml"))
	if err != nil {
		t.Fatal(err)
	}
	ci := string(ciRaw)
	for _, ls := range touchedLintSteps {
		cmd := strings.Join(ls.argv, " ")
		if !strings.Contains(ci, cmd) {
			t.Fatalf("lint step %q command %q not found in .github/workflows/ci.yml", ls.name, cmd)
		}
	}
}

func TestTouched_summaryAndVerdict(t *testing.T) {
	head, line, rc := touchedSummary(0, []string{"gofmt", "build root", "test foo"}, nil)
	if rc != 0 || !strings.Contains(head, "green") || !strings.HasPrefix(line, "VERDICT: PASS — touched:") {
		t.Fatalf("pass: rc=%d head=%q line=%q", rc, head, line)
	}
	head, line, rc = touchedSummary(1, []string{"gofmt", "build root"}, []string{"metal"})
	if rc != 1 || !strings.Contains(head, "RED") || !strings.HasPrefix(line, "VERDICT: FAIL — touched:") || !strings.Contains(line, "metal") {
		t.Fatalf("fail: rc=%d head=%q line=%q", rc, head, line)
	}
	head, line, rc = touchedSummary(0, []string{"gofmt"}, []string{"build root"})
	if rc != 2 || !strings.Contains(head, "NOTHING JUDGED") || !strings.HasPrefix(line, "VERDICT: INCONCLUSIVE — touched:") {
		t.Fatalf("inconclusive: rc=%d head=%q line=%q", rc, head, line)
	}
}

func TestTouched_notesChanges(t *testing.T) {
	base, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	repo := filepath.Join(base, "goinfer")
	notes := filepath.Join(base, "goinfer-notes")
	tdInitGit(t, repo)
	tdInitGit(t, notes)
	writeTestFile(t, notes, "tasks/task-a.md", "one\n")
	writeTestFile(t, notes, "queues/QUEUE.md", "one\n")
	writeTestFile(t, notes, "plans/plan-x.md", "one\n")
	tdCommitAll(t, notes, "init")

	if got := tsNotesChanges(repo); len(got) != 0 {
		t.Fatalf("clean notes should yield empty changes, got %v", got)
	}
	writeTestFile(t, notes, "tasks/task-a.md", "one\ntwo\n")
	writeTestFile(t, notes, "plans/plan-new.md", "x\n")
	got := tsNotesChanges(repo)
	if !got["docs/tasks/task-a.md"] || !got["docs/plan-new.md"] {
		t.Fatalf("notes changes = %v", got)
	}
}

func TestTouched_workflowPathsAndNamedIn(t *testing.T) {
	dir := t.TempDir()
	wf := "on:\n  pull_request:\n    paths:\n      - 'apps/site/**'\n      - 'docs/*.md'\n      - '!docs/ignored.md'\n"
	writeTestFile(t, dir, ".github/workflows/site.yml", wf)
	pats := tsWorkflowPaths(dir, ".github/workflows/site.yml")
	if !tsPathFilter(pats, "apps/site/a/b.go") || !tsPathFilter(pats, "docs/foo.md") || tsPathFilter(pats, "docs/ignored.md") || tsPathFilter(pats, "decoder/x.go") {
		t.Fatalf("workflow path filter mismatch")
	}

	writeTestFile(t, dir, "apps/site/different/01.md", "See https://github.com/org/repo/blob/main/scripts/foo.py and docs/bar.md.\n")
	named := tsNamedPaths(dir, "apps/site/different/*.md")
	if !named["scripts/foo.py"] || !named["docs/bar.md"] || named["scripts/foo.py.extra"] {
		t.Fatalf("named = %v", named)
	}
}

func TestTouched_planAndScriptTests(t *testing.T) {
	root := ccRepoRoot()
	c := &touchedCtx{root: root, scans: tsScans, out: &bytes.Buffer{}, errOut: &bytes.Buffer{}}

	// Changing internal/testgate/testgate.go should select cmd/repotool TestCUDADeviceSuite.
	sel := tsSelect(map[string]bool{"internal/testgate/testgate.go": true}, root, tsScans)
	found := false
	for _, name := range sel["cmd/repotool"] {
		if name == "TestCUDADeviceSuite" {
			found = true
		}
	}
	if !found {
		t.Fatalf("expected TestCUDADeviceSuite for internal/testgate/testgate.go, got %v", sel["cmd/repotool"])
	}

	// Changing a doc file under docs/capability-matrix.json selects pull + decoder scans.
	tests, _ := c.plan(map[string]bool{"docs/capability-matrix.json": true}, nil, nil)
	if tests[touchedPkgKey{mod: "", dir: "pull"}] == "" {
		t.Fatalf("expected pull scan test for docs/capability-matrix.json, got %v", tests)
	}

	// Changing scripts/timing_lock.py selects scripts/test_timing_lock.py and scripts/test_day_loaders.py.
	st := c.scriptTests(map[string]bool{"scripts/timing_lock.py": true})
	if st["scripts/test_timing_lock.py"] == "" || st["scripts/test_day_loaders.py"] == "" {
		t.Fatalf("expected timing_lock tests, got %v", st)
	}

	// Helper sanity checks.
	if !touchedNamesFile("run scripts/foo.py now", "foo.py") || touchedNamesFile("run test_foo.py", "foo.py") {
		t.Fatal("touchedNamesFile boundary check failed")
	}
	if !touchedImportsModule("import os, timing_lock\n", "timing_lock") || !touchedImportsModule("from timing_lock import hold\n", "timing_lock") || touchedImportsModule("# timing_lock\n", "timing_lock") {
		t.Fatal("touchedImportsModule check failed")
	}
	if !regexp.MustCompile(`^VERDICT: `).MatchString(touchedVerdict("PASS", "ok")) {
		t.Fatal("verdict prefix mismatch")
	}
}
