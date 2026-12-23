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
	c := &touchedCtx{root: root, scans: tsScans, out: &bytes.Buffer{}, errOut: &bytes.Buffer{}}
	for pkg, pinned := range touchedPinnedTests {
		declared := make(map[string]bool)
		entries, err := os.ReadDir(filepath.Join(root, filepath.FromSlash(pkg)))
		if err != nil {
			t.Fatalf("read pinned package %s: %v", pkg, err)
		}
		for _, e := range entries {
			if strings.HasSuffix(e.Name(), "_test.go") {
				for n := range c.testNames(pkg + "/" + e.Name()) {
					declared[n] = true
				}
			}
		}
		for _, name := range pinned {
			if !declared[name] {
				t.Fatalf("touchedPinnedTests[%q] names %q, which is not declared in %s", pkg, name, pkg)
			}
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

	// Changing a leaf package that triggers the 150-test cap in decoder must still include
	// every pinned guard/oracle test, and must run qualityscan with -tags quality_scan.
	var cuts []touchedCut
	leafTests, _ := c.plan(map[string]bool{"internal/runtime/families/arch.go": true}, nil, &cuts)
	decSel := leafTests[touchedPkgKey{mod: "", dir: "decoder"}]
	if decSel == "" {
		t.Fatalf("expected decoder tests for internal/runtime/families/arch.go")
	}
	decRe := regexp.MustCompile(decSel)
	for _, pinned := range touchedPinnedTests["decoder"] {
		if !decRe.MatchString(pinned) {
			t.Fatalf("pinned decoder test %q dropped from selection (cuts=%d)", pinned, len(cuts))
		}
	}
	qsKey := touchedPkgKey{mod: "", dir: "internal/guard/qualityscan"}
	if _, ok := leafTests[qsKey]; !ok {
		t.Fatalf("expected internal/guard/qualityscan to be scheduled for Go changes, got %v", leafTests)
	}
	if got := touchedPkgTags["internal/guard/qualityscan"]; got != "quality_scan" {
		t.Fatalf("touchedPkgTags[internal/guard/qualityscan] = %q, want quality_scan", got)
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

	// backend/webgpu/internal/kernels holds multi-GB GPU fit tests (e.g.
	// TestDecodeRunnerW4A8_7B_fit) gated on !testing.Short(); touched must treat it as a
	// slow package so edits narrow to sibling/scan tests and pass -short.
	kTests, _ := c.plan(map[string]bool{"backend/webgpu/internal/kernels/gemv.go": true}, nil, nil)
	kKey := touchedPkgKey{mod: "backend/webgpu", dir: "backend/webgpu/internal/kernels"}
	kSel, ok := kTests[kKey]
	if !ok {
		t.Fatalf("expected backend/webgpu/internal/kernels tests for gemv.go, got %v", kTests)
	}
	if kSel == "" {
		t.Fatalf("backend/webgpu/internal/kernels selected whole package; must be in touchedSlow so -short applies and tests narrow")
	}
	if !touchedSlow["backend/webgpu/internal/kernels"] {
		t.Fatalf("backend/webgpu/internal/kernels missing from touchedSlow")
	}
	kRe := regexp.MustCompile(kSel)
	if !kRe.MatchString("TestGEMV_parity") || kRe.MatchString("TestDecodeRunnerW4A8_7B_fit") {
		t.Fatalf("unexpected kernels selection %q", kSel)
	}
}

func TestTouched_runJobsPriorityAndConcurrency(t *testing.T) {
	// Single worker verifies strict priority ordering and stability within a tier.
	var order []string
	jobs := []touchedJob{
		{priority: 3, fn: func() int { order = append(order, "p3a"); return 0 }},
		{priority: 1, fn: func() int { order = append(order, "p1a"); return 1 }},
		{priority: 0, fn: func() int { order = append(order, "p0"); return 0 }},
		{priority: 1, fn: func() int { order = append(order, "p1b"); return 0 }},
		{priority: 3, fn: func() int { order = append(order, "p3b"); return 1 }},
	}
	if bad := runTouchedJobs(jobs, 1); bad != 2 {
		t.Fatalf("bad = %d, want 2", bad)
	}
	want := "p0,p1a,p1b,p3a,p3b"
	if got := strings.Join(order, ","); got != want {
		t.Fatalf("order = %q, want %q", got, want)
	}

	// Multiple workers run concurrently without dropping jobs or corrupting touchedCtx output.
	var buf bytes.Buffer
	c := &touchedCtx{out: &buf}
	var skips []string
	var parJobs []touchedJob
	for range 12 {
		parJobs = append(parJobs, touchedJob{
			priority: 2,
			fn: func() int {
				c.testStep("pkg", func() (bool, string) { return true, "ok\n" }, &skips)
				return 0
			},
		})
	}
	if bad := runTouchedJobs(parJobs, 4); bad != 0 {
		t.Fatalf("parallel bad = %d, want 0", bad)
	}
	if len(c.ran) != 12 {
		t.Fatalf("ran = %d, want 12", len(c.ran))
	}
	if lines := strings.Count(buf.String(), "\n"); lines != 12 {
		t.Fatalf("output lines = %d, want 12", lines)
	}
}

func TestTouched_classifyModuleBatches(t *testing.T) {
	root := ccRepoRoot()
	c := &touchedCtx{root: root, out: &bytes.Buffer{}, errOut: &bytes.Buffer{}}
	genv := c.goEnv()
	if genv.goos == "" || genv.hostOS == "" {
		t.Fatalf("goEnv returned empty OS: %+v", genv)
	}
	relOf := func(d string) string {
		if d == "" {
			return "."
		}
		return "./" + d
	}
	keys := []touchedPkgKey{
		{mod: "", dir: "cmd/repotool"},
		{mod: "", dir: "internal/guard/qualityscan"},
	}
	res := c.classifyModuleBatches("", []string{"./cmd/repotool"}, keys, relOf, "goinfer_testhooks", []string{"-tags", "goinfer_testhooks"}, nil)
	if got := res["goinfer_testhooks"]["cmd/repotool"]; got != "ok" {
		t.Fatalf("default batch cmd/repotool = %q, want ok", got)
	}
	if got := res["quality_scan"]["internal/guard/qualityscan"]; got != "ok" {
		t.Fatalf("quality_scan batch internal/guard/qualityscan = %q, want ok", got)
	}
}
