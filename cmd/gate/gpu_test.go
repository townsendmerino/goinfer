package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// The GPU gate's distinctive machinery is GROUP ACCOUNTING and a THREE-STATE verdict. Both exist
// because a tally computed from what emitted can never detect what did not, and because "the code is
// broken" and "the evidence is broken" are different answers a reader needs told apart.

func newTestGate(w *strings.Builder, backend string, expect ...string) *gpuGate {
	return &gpuGate{w: w, backend: backend, expect: expect, emitted: map[string]bool{}}
}

// A declared group that emits NO verdict is itself a failure. This is the generalisation of the
// per-block guard: a block that dies mid-way emits nothing, and "ran 3" and "ran 4" are both
// plausible-looking numbers, so only reconciling against the DECLARED set makes silence detectable.
func TestGPU_declaredGroupThatEmitsNothingIsAFailure(t *testing.T) {
	var buf strings.Builder
	g := newTestGate(&buf, "none", "alpha", "beta")
	g.grp("alpha")
	g.ok("alpha ran")
	g.ran++
	// beta never emits — the block "died".
	rc := g.verdict()
	out := buf.String()
	if rc != 1 {
		t.Fatalf("rc=%d, want 1 — a group that produced no verdict must fail the gate\n%s", rc, out)
	}
	if !strings.Contains(out, "declared but emitted NO verdict: beta") {
		t.Errorf("the silent group is not named:\n%s", out)
	}
	if !strings.Contains(out, "2 declared -> 1 reported") {
		t.Errorf("the declared/reported counts are not stated together:\n%s", out)
	}
}

// The other direction: a group that emits but was never declared means the tally has stopped
// describing the gate.
func TestGPU_undeclaredGroupThatEmitsIsAFailure(t *testing.T) {
	var buf strings.Builder
	g := newTestGate(&buf, "none", "alpha")
	g.grp("alpha")
	g.ok("alpha ran")
	g.ran++
	g.grp("surprise")
	g.ok("where did this come from")
	if rc := g.verdict(); rc != 1 {
		t.Fatalf("rc=%d, want 1\n%s", rc, buf.String())
	}
	if !strings.Contains(buf.String(), "emitted but not declared: surprise") {
		t.Errorf("the undeclared group is not named:\n%s", buf.String())
	}
}

// THREE STATES, NOT TWO. A dirty tree with every check green is INCONCLUSIVE, not PASS: the verdict
// names a commit, and an uncommitted edit means it does not describe what that commit contains.
// Collapsing that into PASS is how a verdict reading "PASS at <sha>" gets pasted into a tag message
// for a tree that is not <sha>.
func TestGPU_verdictHasThreeStates(t *testing.T) {
	mk := func(dirty bool, fails int, ran int) (int, string) {
		var buf strings.Builder
		g := newTestGate(&buf, "none", "alpha")
		g.dirty, g.commit, g.ran = dirty, "abc1234", ran
		g.grp("alpha")
		if fails > 0 {
			for range fails {
				g.bad("something broke")
			}
		} else {
			g.ok("fine")
		}
		return g.verdict(), buf.String()
	}

	if rc, out := mk(false, 0, 1); rc != 0 || !strings.Contains(out, "— none on") || !strings.Contains(out, "Paste this block for the tag") {
		t.Errorf("clean+green should PASS with rc 0: rc=%d\n%s", rc, out)
	}
	rc, out := mk(true, 0, 1)
	if rc != 1 || !strings.Contains(out, "INCONCLUSIVE") {
		t.Errorf("dirty+green should be INCONCLUSIVE with rc 1: rc=%d\n%s", rc, out)
	}
	if strings.Contains(out, "Paste this block for the tag") {
		t.Errorf("a dirty tree reported a PASS verdict:\n%s", out)
	}
	if rc, out := mk(false, 1, 1); rc != 1 || !strings.Contains(out, "Do not tag") {
		t.Errorf("a failing check should FAIL with rc 1: rc=%d\n%s", rc, out)
	}
	// NO GATE: nothing ran at all. Distinct from a pass, and it must not read as one.
	if rc, out := mk(false, 0, 0); rc != 1 || !strings.Contains(out, "NO GATE") {
		t.Errorf("zero checks run should be NO GATE with rc 1: rc=%d\n%s", rc, out)
	}
}

// A `-run` pattern matching nothing exits 0 and prints "ok" — so renaming a test away silently
// deletes a check while the gate stays green. ranCount() is how that is detected, and it must count
// TOP-LEVEL results only.
func TestGPU_zeroMatchedTestsIsDetectable(t *testing.T) {
	empty := newResults()
	if empty.RanCount() != 0 {
		t.Fatalf("an empty stream reports %d tests", empty.RanCount())
	}
	r := newResults()
	r.Cur = "c"
	r.Add(testEvent{Action: "pass", Package: "p", Test: "TestA"})
	r.Add(testEvent{Action: "pass", Package: "p", Test: "TestA/sub"})
	if got := r.RanCount(); got != 1 {
		t.Fatalf("ranCount = %d, want 1 — subtests must not inflate it", got)
	}
}

// The drain group is DERIVED FROM A MARKER, never listed. A hand-kept -run list would be a constant
// restating a property, which is the drift shape this repo keeps finding — and a derivation that
// silently finds nothing is worse than a list, so zero is a failure the caller checks.
func TestGPU_drainGroupIsDerivedFromTheMarker(t *testing.T) {
	got := drainingTests()
	if len(got) == 0 {
		t.Skip("no drainsDevice() marker in cuda/ on this checkout — nothing to derive")
	}
	for _, name := range got {
		if !strings.HasPrefix(name, "Test") {
			t.Errorf("derived a non-test name: %q", name)
		}
	}
	// The derivation must be a set: a test calling the marker twice must appear once.
	seen := map[string]bool{}
	for _, n := range got {
		if seen[n] {
			t.Errorf("duplicate in the derived drain group: %s", n)
		}
		seen[n] = true
	}
}

// A group that fails and explains nothing is the silence-reads-as-health shape one level up in the
// tooling: a run killed by a signal, an OOM or a timeout emits neither "--- FAIL" nor a "file.go:N:"
// line, so the filter matches nothing and the explanation is empty for exactly the failures that are
// hardest to reproduce.
func TestGPU_detailFallsBackToTheRawTail(t *testing.T) {
	var buf strings.Builder
	g := &gpuGate{w: &buf}
	g.detail("signal: killed\nFAIL\tgithub.com/x/cuda\t612.004s\n", failLineRe)
	out := buf.String()
	if !strings.Contains(out, "NO ASSERTION LINE MATCHED") {
		t.Fatalf("no fallback for an assertion-less failure:\n%s", out)
	}
	if !strings.Contains(out, "signal: killed") {
		t.Errorf("the fallback did not carry the evidence:\n%s", out)
	}

	buf.Reset()
	g.detail("--- FAIL: TestX (1.00s)\n    x_test.go:9: cosine 0.31\n", failLineRe)
	if o := buf.String(); strings.Contains(o, "NO ASSERTION LINE MATCHED") || !strings.Contains(o, "cosine 0.31") {
		t.Errorf("a real assertion line was not used:\n%s", o)
	}
}

// A cosine of EXACTLY zero is an all-zero buffer — what a failed allocation leaves behind — and the parity group's note must
// state the READING the runner recorded without naming a mechanism, since the obvious one is disproven.
func TestGPU_vramNoteFiresOnlyOnExactZeroCosine(t *testing.T) {
	failed := cellResult{RC: 1}
	v := gradeCUDAParity(failed, "--- FAIL: TestX (1.00s)\n    x_test.go:9: cosine 0.998000 vs golden\n", "7000 MiB")
	if strings.Contains(strings.Join(v.Lines, "\n"), "all-zero buffer") {
		t.Errorf("fired on a non-zero cosine:\n%s", strings.Join(v.Lines, "\n"))
	}
	v = gradeCUDAParity(failed, "--- FAIL: TestX (1.00s)\n    x_test.go:9: cosine 0.000000\n", "7000 MiB")
	out := strings.Join(v.Lines, "\n")
	if !strings.Contains(out, "all-zero buffer") || !strings.Contains(out, "A12") || !strings.Contains(out, "right now: 7000 MiB") {
		t.Fatalf("the note does not state the recorded reading or point at the entry:\n%s", out)
	}
	if strings.Contains(strings.ToLower(out), "retention") {
		t.Errorf("the note names a mechanism the gate cannot see:\n%s", out)
	}
	if v := gradeCUDAParity(failed, "    x_test.go:9: cosine 0.000000\n", ""); !strings.Contains(strings.Join(v.Lines, "\n"), "right now: unknown") {
		t.Errorf("an unread reading does not say unknown:\n%s", strings.Join(v.Lines, "\n"))
	}
}

// `repotool ci-checks` packs a multi-line step with \n escapes, which the shell expanded via printf '%b'.
func TestGPU_unescapeCIMatchesPrintfB(t *testing.T) {
	got := unescapeCI(`unformatted=$(gofmt -l .)\nif [ -n "$unformatted" ]; then\n  exit 1\nfi`)
	if strings.Count(got, "\n") != 3 {
		t.Fatalf("newlines not expanded: %q", got)
	}
	if strings.Contains(got, `\n`) {
		t.Errorf("literal escape survived: %q", got)
	}
}

// A skip is not a pass, and the notes block is what carries that into the verdict. Every skip must
// appear there — a gate that skips silently is the failure this whole file guards against.
func TestGPU_everySkipReachesTheNotesBlock(t *testing.T) {
	var buf strings.Builder
	g := newTestGate(&buf, "none", "alpha")
	g.dirty, g.commit, g.ran = false, "abc1234", 1
	g.grp("alpha")
	g.skip("the thing that did not run")
	rc := g.verdict()
	out := buf.String()
	if rc != 0 {
		t.Fatalf("a skip alone should not fail the gate: rc=%d\n%s", rc, out)
	}
	if !strings.Contains(out, "a skip is not a pass") || !strings.Contains(out, "the thing that did not run") {
		t.Fatalf("the skip did not reach the notes block:\n%s", out)
	}
}

// The PTX check reads each artifact's OWN recorded toolchain. A single-toolchain rebuild reports a
// false FAIL on every file from another era, which is what made this check unpassable for two minor
// versions — so the version must come from the file, never from the box's default.
func TestGPU_ptxVersionComesFromTheArtifact(t *testing.T) {
	dir := t.TempDir()
	p := dir + "/x.ptx"
	if err := writeFile(p, "//\n// Cuda compilation tools, release 12.6, V12.6.85\n//\n"); err != nil {
		t.Fatal(err)
	}
	if got := recordedNVRTC(p); got != "12.6.85" {
		t.Fatalf("recordedNVRTC = %q, want 12.6.85", got)
	}
	if err := writeFile(p, "// no provenance header\n"); err != nil {
		t.Fatal(err)
	}
	if got := recordedNVRTC(p); got != "" {
		t.Fatalf("recordedNVRTC = %q, want empty for an unversioned artifact", got)
	}
}

// The detail of a failed Metal cell must name the crash, not the passing t.Log lines: failLineRe
// matches every `file.go:N:` line a t.Log emits, and detail()'s own crash fallback must still fire
// when that filter matches. This pins both halves against the shape of the run that exposed it.
func TestGPU_detailNamesTheCrashingTest(t *testing.T) {
	// Abbreviated from a real captured run: passing t.Log lines, then the crash.
	out := `=== RUN   TestAttention_GQA
    attention_test.go:132: GQA online-softmax attention on Metal GPU vs CPU: cosine=1.0000000 — PARITY
--- PASS: TestAttention_GQA (0.30s)
=== RUN   TestSAQVFusion_correctnessAndThroughput
SIGSEGV: segmentation violation
PC=0x1803d3c60 m=0 sigcode=2 addr=0x10
signal arrived during cgo execution

goroutine 2523 gp=0x303cfba82780 m=0 mp=0x1008af6a0 [syscall]:
github.com/ebitengine/purego/objc.ID.Send(...)
github.com/townsendmerino/aikit/gpu.(*Encoder).End(0x303d7f73a840)
github.com/townsendmerino/goinfer/metal.TestSAQVFusion_correctnessAndThroughput(0x303d8c1ba248)
	/x/metal/sa_qv_fusion_test.go:173 +0xc5c
r14     0x8000000000000000
r15     0x1ed2965b8
fault   0x10
FAIL	github.com/townsendmerino/goinfer/metal	119.290s
`
	var buf strings.Builder
	g := &gpuGate{w: &buf}
	g.detail(out, failLineRe)
	got := buf.String()

	if !strings.Contains(got, "PROCESS DIED") {
		t.Errorf("a signal death was not reported as one:\n%s", got)
	}
	if !strings.Contains(got, "TestSAQVFusion_correctnessAndThroughput") {
		t.Errorf("the detail does not NAME the test that died — the whole point:\n%s", got)
	}
	if strings.Contains(got, "PARITY") || strings.Contains(got, "cosine=1.0000000") {
		t.Errorf("passing t.Log lines were reported as failure detail:\n%s", got)
	}
	if strings.Contains(got, "r14") || strings.Contains(got, "0x8000000000000000") {
		t.Errorf("the excerpt ran into the register dump instead of stopping at it:\n%s", got)
	}
}

// Assertion lines still belong to the failure they came from — and only to it.
func TestGPU_detailKeepsFailingAssertionsAndDropsPassingLogs(t *testing.T) {
	out := `=== RUN   TestGood
    good_test.go:11: cosine=1.0000000 all fine
--- PASS: TestGood (0.10s)
=== RUN   TestBad
    bad_test.go:42: cosine 0.31 vs golden
--- FAIL: TestBad (0.20s)
FAIL	github.com/x/metal	1.000s
`
	var buf strings.Builder
	g := &gpuGate{w: &buf}
	g.detail(out, failLineRe)
	got := buf.String()

	if !strings.Contains(got, "--- FAIL: TestBad") {
		t.Errorf("the FAIL header is missing:\n%s", got)
	}
	if strings.Contains(got, "all fine") {
		t.Errorf("a passing test's log was reported as failure detail:\n%s", got)
	}
	if strings.Contains(got, "NO ASSERTION LINE MATCHED") {
		t.Errorf("a real test failure took the crash/unknown path:\n%s", got)
	}
}

// A filtered cell whose -run matches nothing is not a pass: zero tests ran, so it proves nothing,
// and the aggregate ran==0 check cannot see it once any other cell has run. Same shape as the
// unreachable gate in TestRealckptCellCanReachEveryGate.
func TestGPUGate_emptyFilteredCellIsNotAPass(t *testing.T) {
	var buf bytes.Buffer
	g := &gpuGate{w: &buf, logDir: t.TempDir()}
	// A pattern that cannot match anything in ./cmd/gate/ — the rename case, exactly.
	g.run(cell{Name: "phantom", Pkgs: []string{"./"}, Run: "TestNoSuchTestNameExists_xyzzy"}, false)

	if len(g.emptyCells) != 1 {
		t.Fatalf("emptyCells = %v, want the phantom cell recorded", g.emptyCells)
	}
	if out := buf.String(); !strings.Contains(out, "MATCHED NO TESTS") {
		t.Errorf("an empty cell must say so loudly; got:\n%s", out)
	}
}

// The guard must not fire on a cell that legitimately ran something, and must not fire on an
// UNFILTERED cell either (an empty -run means "everything", so emptiness there is a different bug).
//
// Driven through the results directly rather than by running a real cell: pointing a cell at "./"
// from inside cmd/gate makes `go test` re-run this very suite, which re-runs the cell, recursively.
func TestGPUGate_populatedAndUnfilteredCellsAreNotFlagged(t *testing.T) {
	var buf bytes.Buffer
	g := &gpuGate{w: &buf, logDir: t.TempDir()}

	populated := newResults()
	populated.Add(testEvent{Action: "run", Package: "p", Test: "TestSomething"})
	populated.Add(testEvent{Action: "pass", Package: "p", Test: "TestSomething"})
	g.noteIfEmpty(cell{Name: "real", Run: "TestSomething"}, populated)

	g.noteIfEmpty(cell{Name: "unfiltered", Run: ""}, newResults())

	if len(g.emptyCells) != 0 {
		t.Errorf("flagged a populated or unfiltered cell: %v", g.emptyCells)
	}
	if s := buf.String(); strings.Contains(s, "MATCHED NO TESTS") {
		t.Errorf("printed the empty-cell warning wrongly:\n%s", s)
	}

	// And the real case still fires.
	g.noteIfEmpty(cell{Name: "phantom", Run: "TestGone"}, newResults())
	if len(g.emptyCells) != 1 {
		t.Errorf("a filtered cell with no results must be flagged, got %v", g.emptyCells)
	}
}

// TestClassifyAdapterProbe_distinguishesNoAdapterFromProbeFailure pins the other half of V-21:
// a regex miss on the found-adapter line used to mean "no adapter" regardless of WHY it missed —
// a genuine "TestAdapterProbe ran and found nothing" (which prints its own explicit
// "ADAPTER_PROBE: none" line) looked identical to a build break of ./gpu/, a panic, or anything
// else that kept the subprocess from ever reaching either print.
func TestClassifyAdapterProbe_distinguishesNoAdapterFromProbeFailure(t *testing.T) {
	for name, tc := range map[string]struct {
		out          string
		wantPresent  bool
		wantBackend  string
		wantNoteText string // "" = no note expected
	}{
		"found an adapter": {
			out:         "=== RUN   TestAdapterProbe\nADAPTER_PROBE: backend=vulkan software=false\n--- PASS: TestAdapterProbe (0.01s)\n",
			wantPresent: true, wantBackend: "vulkan",
		},
		"genuinely no adapter (the test ran and said so)": {
			out:          "=== RUN   TestAdapterProbe\nADAPTER_PROBE: none (no adapter found)\n--- SKIP: TestAdapterProbe (0.00s)\n",
			wantPresent:  false,
			wantNoteText: "", // no note — this IS the hardware case
		},
		"build break (V-21): neither line ever printed": {
			out:          "# github.com/townsendmerino/goinfer/gpu\ngpu/adapter_probe_test.go:9:2: undefined: someSymbol\nFAIL\tgithub.com/townsendmerino/goinfer/gpu [build failed]\n",
			wantPresent:  false,
			wantNoteText: "not \"no hardware\"",
		},
	} {
		t.Run(name, func(t *testing.T) {
			present, backend, note := classifyAdapterProbe([]byte(tc.out), nil)
			if present != tc.wantPresent {
				t.Errorf("present = %v, want %v", present, tc.wantPresent)
			}
			if backend != tc.wantBackend {
				t.Errorf("backend = %q, want %q", backend, tc.wantBackend)
			}
			if tc.wantNoteText == "" && note != "" {
				t.Errorf("unexpected note for %q: %q", name, note)
			}
			if tc.wantNoteText != "" && !strings.Contains(note, tc.wantNoteText) {
				t.Errorf("note = %q, want it to contain %q (V-21)", note, tc.wantNoteText)
			}
		})
	}
}

// The fresh-process group is derived from needsFreshProcess() the same way the drain group is derived from
// drainsDevice(). Run from the repo root so the derivation has a cuda/ to read: from cmd/gate it finds
// nothing, which is why the drain test above skips on every run and this one must not.
func TestGPU_isolatedGroupIsDerivedFromTheMarker(t *testing.T) {
	t.Chdir(filepath.Join("..", ".."))
	iso, drain := isolatedTests(), drainingTests()
	if len(drain) == 0 {
		t.Fatal("drain derivation found nothing from the repo root — the scan itself is broken")
	}
	for _, want := range []string{"TestPrefillLongPrompt", "TestGemma4_26B_cache_B"} {
		if !slices.Contains(iso, want) {
			t.Errorf("fresh-process group %v is missing %s, which carries the marker", iso, want)
		}
	}
	for _, n := range iso {
		if slices.Contains(drain, n) {
			t.Errorf("%s is in both the drain and the fresh-process group — it would run twice or not at all", n)
		}
	}
}

// withGoBin reproduces CI's PATH: GOPATH/bin first, the rest unchanged, and a PATH added if there was none.
func TestGPU_withGoBinPrependsGOPATHBin(t *testing.T) {
	out, err := exec.Command("go", "env", "GOPATH").Output()
	if err != nil {
		t.Skipf("go env GOPATH: %v", err)
	}
	bin := filepath.Join(strings.Split(strings.TrimSpace(string(out)), string(os.PathListSeparator))[0], "bin")
	got := withGoBin([]string{"HOME=/h", "PATH=/usr/bin:/bin"})
	if want := "PATH=" + bin + string(os.PathListSeparator) + "/usr/bin:/bin"; !slices.Contains(got, want) {
		t.Errorf("withGoBin = %v, want an entry %q", got, want)
	}
	if !slices.Contains(got, "HOME=/h") {
		t.Errorf("withGoBin dropped an unrelated variable: %v", got)
	}
	if got := withGoBin([]string{"HOME=/h"}); !slices.Contains(got, "PATH="+bin) {
		t.Errorf("no PATH in the input: got %v, want PATH=%s added", got, bin)
	}
}

// The build script's execute bit is read only where the OS has one. On Windows every file's mode has none, and a check there
// ended the PTX group with "missing" before it reached the count that says nothing was verified.
func TestPTXScriptDecline_executeBitOnlyWhereTheOSHasOne(t *testing.T) {
	st, err := os.Stat(filepath.Join("..", "..", "backend", "cuda", "build_ptx.sh"))
	if err != nil {
		t.Fatalf("cuda/build_ptx.sh: %v", err)
	}
	noExec := modeInfo{FileInfo: st, mode: 0o666}
	for _, tc := range []struct {
		name    string
		st      os.FileInfo
		statErr error
		goos    string
		want    string
	}{
		{"windows, a present script with no execute bit", noExec, nil, "windows", ""},
		{"linux, the same mode", noExec, nil, "linux", "is not executable"},
		{"linux, executable", modeInfo{FileInfo: st, mode: 0o755}, nil, "linux", ""},
		{"absent, on either", nil, os.ErrNotExist, "windows", "is missing"},
		{"absent, on linux", nil, os.ErrNotExist, "linux", "is missing"},
	} {
		if got := ptxScriptDecline(tc.st, tc.statErr, tc.goos); got != tc.want {
			t.Errorf("%s: ptxScriptDecline = %q, want %q", tc.name, got, tc.want)
		}
	}
}

// modeInfo is a FileInfo with its mode replaced, so a test can state the mode an OS would report.
type modeInfo struct {
	os.FileInfo
	mode os.FileMode
}

func (m modeInfo) Mode() os.FileMode { return m.mode }

// `gate ptx` with no NVRTC verifies nothing, and that is red: a run that could not rebuild a file must not read as one
// that found it identical. GOINFER_NVRTC_DIRS is an override, so an empty directory makes "no toolchain" reachable on a
// box that has one.
func TestGatePTX_nothingVerifiedIsRed(t *testing.T) {
	t.Chdir(filepath.Join("..", ".."))
	if _, err := os.Stat(filepath.Join("backend", "cuda", "build_ptx.sh")); err != nil {
		t.Fatalf("cuda/build_ptx.sh is not where the gate looks for it: %v", err)
	}
	t.Setenv("GOINFER_NVRTC_DIRS", t.TempDir())
	var out bytes.Buffer
	if rc := runPTX(&out, ""); rc != 1 {
		t.Errorf("gate ptx with no NVRTC exited %d, want 1\n%s", rc, out.String())
	}
	all, _ := filepath.Glob(filepath.Join("backend", "cuda", "testdata", "*.ptx"))
	if want := fmt.Sprintf("zero of %d artifacts verified", len(all)); len(all) == 0 || !strings.Contains(out.String(), want) {
		t.Errorf("gate ptx did not count every committed .ptx (%d of them, the f16-KV and softcap twins included), want %q in:\n%s", len(all), want, out.String())
	}
}

// The split's reconciliation must name a listed test that produced no result, and one that produced a result in
// two processes; a clean split names neither.
func TestGPU_mainTierReconcileFindsMissingAndDoubled(t *testing.T) {
	half := func(cell string, tests ...string) *results {
		r := newResults()
		for _, n := range tests {
			k := testKey{Cell: cell, Pkg: "cuda", Test: n}
			r.Order = append(r.Order, k)
			r.Final[k] = "pass"
		}
		sub := testKey{Cell: cell, Pkg: "cuda", Test: "TestAlpha/sub"}
		r.Order = append(r.Order, sub)
		r.Final[sub] = "pass"
		return r
	}
	listed := []string{"TestAlpha", "TestBeta", "TestMiddle", "TestZeta"}
	missing, doubled := reconcileGroups(listed, []*results{half("a", "TestAlpha", "TestBeta"), half("b", "TestMiddle", "TestZeta")})
	if len(missing) != 0 || len(doubled) != 0 {
		t.Fatalf("clean split: missing %v, doubled %v", missing, doubled)
	}
	missing, doubled = reconcileGroups(listed, []*results{half("a", "TestAlpha", "TestBeta", "TestMiddle"), half("b", "TestMiddle")})
	if !slices.Equal(missing, []string{"TestZeta"}) || !slices.Equal(doubled, []string{"TestMiddle"}) {
		t.Fatalf("got missing %v, doubled %v; want [TestZeta], [TestMiddle]", missing, doubled)
	}
}

// A probe that never answered fails group W; the opt-out and a genuine "no adapter" skip it (V-21,
// docs/code-notes/cmd-gate.md#detectWebGPU). Each case grades the group alone, then the whole gate.
func TestGPU_webgpuProbeThatNeverAnsweredFailsTheGroup(t *testing.T) {
	probe := func(out string, err error) webgpuProbe {
		present, backend, note := classifyAdapterProbe([]byte(out), err)
		return webgpuProbe{present: present, backend: backend, failed: note}
	}
	for name, tc := range map[string]struct {
		p                  webgpuProbe
		wantFail, wantSkip int
		wantRC             int
	}{
		"the probe fails to build": {
			p: probe("# github.com/townsendmerino/goinfer/gpu/internal/kernels\ngpu/internal/kernels/attn_keys_rows_test.go:128:37: undefined: b2i\n"+
				"FAIL\tgithub.com/townsendmerino/goinfer/gpu/internal/kernels [build failed]\n", fmt.Errorf("exit status 1")),
			wantFail: 1, wantRC: 1,
		},
		"the probe exits non-zero before it answers": {
			p:        probe("=== RUN   TestAdapterProbe\npanic: wgpu: instance creation failed\nexit status 2\nFAIL\tgithub.com/townsendmerino/goinfer/gpu/internal/kernels\t0.1s\n", fmt.Errorf("exit status 1")),
			wantFail: 1, wantRC: 1,
		},
		"GOINFER_GATE_SKIP_WEBGPU opts out": {
			p:        webgpuProbe{optOut: true},
			wantSkip: 1, wantRC: 0,
		},
		"the probe ran and found no adapter": {
			p:        probe("=== RUN   TestAdapterProbe\nADAPTER_PROBE: none (no adapter found)\n--- SKIP: TestAdapterProbe (0.00s)\n", nil),
			wantSkip: 1, wantRC: 0,
		},
	} {
		t.Run(name, func(t *testing.T) {
			var buf strings.Builder
			g := newTestGate(&buf, "none", "seam", "webgpu")
			g.grp("seam")
			g.ok("seam ran")
			g.ran++
			g.runIn.WebGPU = tc.p.record()
			if err := g.webgpuGroup(liveInputs{g}); err != nil {
				t.Fatal(err)
			}
			if g.fail != tc.wantFail || g.skipped != tc.wantSkip {
				t.Fatalf("group W: fail=%d skip=%d, want fail=%d skip=%d\n%s", g.fail, g.skipped, tc.wantFail, tc.wantSkip, buf.String())
			}
			if rc := g.verdict(); rc != tc.wantRC {
				t.Errorf("gate rc=%d, want %d\n%s", rc, tc.wantRC, buf.String())
			}
		})
	}
}

// NVRTC V12.9.86 emits a different PTX text for tower_base.cu depending on the absolute directory it is compiled in
// (docs/measurements/sb12-cuda-gate-gpu-2026-10-29/ptx-tower-base-path/read.txt), so `gate ptx` read FAIL in some worktrees and PASS in
// others. build_ptx.sh compiles from one fixed directory; the same sources built from differently named directories must agree, and
// agree with the committed file. Skips without the V12.9.86 toolchain.
func TestBuildPTX_towerBaseDoesNotDependOnTheCheckoutDirectory(t *testing.T) {
	t.Chdir(filepath.Join("..", ".."))
	ent, ok := probeNVRTC()["12.9.86"]
	if !ok {
		t.Skip("no NVRTC V12.9.86 here")
	}
	src := filepath.Join("backend", "cuda")
	committed, err := os.ReadFile(filepath.Join(src, "testdata", "tower_base.ptx"))
	if err != nil {
		t.Fatal(err)
	}
	headers, _ := filepath.Glob(filepath.Join(src, "*.cuh"))
	files := append([]string{"build_ptx.sh", "tower_base.cu"}, headers...)
	root := t.TempDir()
	nvrtcBin := filepath.Join(root, "nvrtc-compile")
	build := exec.Command("go", "build", "-o", nvrtcBin, "./cmd/nvrtc-compile")
	build.Dir = src
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("build nvrtc-compile: %v\n%s", err, out)
	}
	for _, name := range []string{"a", "bb", "ccc", "x/y/z", "goinfer-nvrtc-a", "checkout-with-a-longer-name"} {
		dir := filepath.Join(root, name, "backend", "cuda")
		if err := os.MkdirAll(filepath.Join(dir, "testdata"), 0o755); err != nil {
			t.Fatal(err)
		}
		for _, f := range files {
			b, err := os.ReadFile(filepath.Join(src, filepath.Base(f)))
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, filepath.Base(f)), b, 0o755); err != nil {
				t.Fatal(err)
			}
		}
		cmd := exec.Command("./build_ptx.sh", "tower_base")
		cmd.Dir = dir
		cmd.Env = append(os.Environ(), "NVRTC_LIB="+ent[0], "CUDA_INC="+ent[1], "NVRTC_COMPILE_BIN="+nvrtcBin)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("build_ptx.sh in %s: %v\n%s", name, err, out)
		}
		got, err := os.ReadFile(filepath.Join(dir, "testdata", "tower_base.ptx"))
		if err != nil {
			t.Fatal(err)
		}
		if string(got) != string(committed) {
			t.Errorf("tower_base.ptx built from a checkout in %q differs from the committed file (%d bytes, want %d)", name, len(got), len(committed))
		}
	}
}

// A measurement (testgate.RequireMeasure) skips in every gate cell, so a fresh-process marker on one would make the heavy tier
// start a process only to skip it, and its ISOLATED-RUN token would never print.
func TestGPU_noMeasurementTakesAFreshProcess(t *testing.T) {
	t.Chdir(filepath.Join("..", ".."))
	measure := markedTests("testgate.RequireMeasure(t)")
	if len(measure) == 0 {
		t.Fatal("no test calls testgate.RequireMeasure from the repo root: the scan itself is broken")
	}
	for _, n := range isolatedTests() {
		if slices.Contains(measure, n) {
			t.Errorf("%s calls testgate.RequireMeasure and carries needsFreshProcess: drop the marker", n)
		}
	}
}

// The verdict block writes the record, with the verdict word, the counts and the tree ids; the heavy skip and a dirty tree are in it.
func TestGPURecord_theVerdictWritesTheRecord(t *testing.T) {
	for _, tc := range []struct {
		name         string
		fail         int
		dirty, heavy bool
		want         string
	}{
		{"pass", 0, false, false, "PASS"},
		{"fail", 1, false, false, "FAIL"},
		{"dirty", 0, true, false, "INCONCLUSIVE"},
		{"heavy skipped still a PASS verdict, flagged", 0, false, true, "PASS"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			var out bytes.Buffer
			g := &gpuGate{w: &out, backend: "cuda", commit: "abc", dirty: tc.dirty, heavySkipped: tc.heavy, recordDir: dir, gpuName: "test gpu",
				expect: []string{"seam"}, emitted: map[string]bool{"seam": true}, pass: 3, fail: tc.fail, ran: 3}
			g.verdict()
			ents, _ := os.ReadDir(dir)
			if len(ents) != 1 {
				t.Fatalf("%d record files written, want 1 (output: %s)", len(ents), out.String())
			}
			b, _ := os.ReadFile(filepath.Join(dir, ents[0].Name()))
			var r gpuRecord
			if err := json.Unmarshal(b, &r); err != nil {
				t.Fatal(err)
			}
			if r.Verdict != tc.want || r.Dirty != tc.dirty || r.HeavySkipped != tc.heavy || r.Groups.Pass != 3 || r.Backend != "cuda" || len(r.Commit) != 40 {
				t.Errorf("record = %+v, want verdict %s dirty %v heavy %v", r, tc.want, tc.dirty, tc.heavy)
			}
			if len(r.Trees) != len(gpuQualifyingTrees) {
				t.Errorf("trees = %v, want an id for each of %v", r.Trees, gpuQualifyingTrees)
			}
		})
	}
}

// With no record directory the run writes nothing.
func TestGPURecord_noDirectoryWritesNothing(t *testing.T) {
	var out bytes.Buffer
	g := &gpuGate{w: &out, backend: "cuda", expect: []string{"seam"}, emitted: map[string]bool{"seam": true}, pass: 1, ran: 1}
	g.verdict()
	if strings.Contains(out.String(), "record:") || strings.Contains(out.String(), "RECORD NOT WRITTEN") {
		t.Errorf("a run with no record directory mentioned a record: %s", out.String())
	}
}
