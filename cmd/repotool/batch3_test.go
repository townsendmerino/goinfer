package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

// fakeGHIssue is the JSON record stored by the stateful fake gh helper.
type fakeGHIssue struct {
	Number int    `json:"number"`
	Title  string `json:"title"`
	Body   string `json:"body"`
	State  string `json:"state"`
}

// TestFakeGHHelper is invoked as a subprocess by wrapper scripts in Batch 3 tests
// so tests exercise the real ghClient subprocess path without requiring Python or gh.
func TestFakeGHHelper(t *testing.T) {
	if os.Getenv("REPOTOOL_FAKE_GH") != "1" {
		return
	}
	// Strip everything up to "--" in os.Args.
	var args []string
	for i, a := range os.Args {
		if a == "--" {
			args = os.Args[i+1:]
			break
		}
	}
	if os.Getenv("FAKE_GH_FAIL") == "1" {
		fmt.Fprintln(os.Stderr, "boom")
		os.Exit(1)
	}
	dbPath := os.Getenv("FAKE_GH_DB")
	callsPath := os.Getenv("FAKE_GH_CALLS")
	if callsPath != "" {
		f, err := os.OpenFile(callsPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err == nil {
			b, _ := json.Marshal(args)
			_, _ = f.Write(append(b, '\n'))
			_ = f.Close()
		}
	}
	var st []fakeGHIssue
	if raw, err := os.ReadFile(dbPath); err == nil && len(bytes.TrimSpace(raw)) > 0 {
		_ = json.Unmarshal(raw, &st)
	}
	val := func(flag string) string {
		for i := 0; i < len(args)-1; i++ {
			if args[i] == flag {
				return args[i+1]
			}
		}
		return ""
	}
	if len(args) >= 2 && args[0] == "issue" {
		switch args[1] {
		case "list":
			q := val("--search")
			if parts := strings.Split(q, `"`); len(parts) >= 2 {
				q = parts[1]
			}
			var out []fakeGHIssue
			for _, iss := range st {
				if strings.Contains(iss.Title, q) && iss.State == "open" {
					out = append(out, iss)
				}
			}
			if out == nil {
				out = []fakeGHIssue{}
			}
			b, _ := json.Marshal(out)
			fmt.Println(string(b))
		case "create":
			body, _ := os.ReadFile(val("--body-file"))
			st = append(st, fakeGHIssue{
				Number: 100 + len(st),
				Title:  val("--title"),
				Body:   string(body),
				State:  "open",
			})
		case "edit":
			n, _ := strconv.Atoi(args[2])
			body, _ := os.ReadFile(val("--body-file"))
			for i := range st {
				if st[i].Number == n {
					st[i].Body = string(body)
				}
			}
		case "close":
			n, _ := strconv.Atoi(args[2])
			for i := range st {
				if st[i].Number == n {
					st[i].State = "closed"
				}
			}
		case "comment":
			n, _ := strconv.Atoi(args[2])
			body, _ := os.ReadFile(val("--body-file"))
			for i := range st {
				if st[i].Number == n {
					st[i].Body += "\n" + string(body)
				}
			}
		}
	}
	b, _ := json.Marshal(st)
	_ = os.WriteFile(dbPath, b, 0o644)
	os.Exit(0)
}

type fakeGH struct {
	t         *testing.T
	dir       string
	ghBin     string
	dbPath    string
	callsPath string
}

var (
	fakeGHProxyOnce sync.Once
	fakeGHProxyPath string
	fakeGHProxyErr  error
)

func buildFakeGHProxy(t *testing.T) string {
	t.Helper()
	fakeGHProxyOnce.Do(func() {
		exe, err := os.Executable()
		if err != nil {
			fakeGHProxyErr = err
			return
		}
		dir, err := os.MkdirTemp("", "repotool-fakegh-*")
		if err != nil {
			fakeGHProxyErr = err
			return
		}
		src := fmt.Sprintf(`package main
import (
	"os"
	"os/exec"
)
func main() {
	args := append([]string{"-test.run=^TestFakeGHHelper$", "--"}, os.Args[1:]...)
	cmd := exec.Command(%q, args...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			os.Exit(ee.ExitCode())
		}
		os.Exit(1)
	}
}
`, exe)
		srcPath := filepath.Join(dir, "main.go")
		if err := os.WriteFile(srcPath, []byte(src), 0o644); err != nil {
			fakeGHProxyErr = err
			return
		}
		binName := "fake-gh"
		if runtime.GOOS == "windows" {
			binName += ".exe"
		}
		outPath := filepath.Join(dir, binName)
		cmd := exec.Command("go", "build", "-o", outPath, srcPath)
		if out, err := cmd.CombinedOutput(); err != nil {
			fakeGHProxyErr = fmt.Errorf("build fake-gh proxy: %v\n%s", err, out)
			return
		}
		fakeGHProxyPath = outPath
	})
	if fakeGHProxyErr != nil {
		t.Fatal(fakeGHProxyErr)
	}
	return fakeGHProxyPath
}

func newFakeGH(t *testing.T, initial []fakeGHIssue) *fakeGH {
	t.Helper()
	dir := t.TempDir()
	dbPath := filepath.Join(dir, "db.json")
	callsPath := filepath.Join(dir, "calls.jsonl")
	if initial == nil {
		initial = []fakeGHIssue{}
	}
	b, err := json.Marshal(initial)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dbPath, b, 0o644); err != nil {
		t.Fatal(err)
	}
	ghBin := buildFakeGHProxy(t)
	t.Setenv("REPOTOOL_FAKE_GH", "1")
	t.Setenv("FAKE_GH_DB", dbPath)
	t.Setenv("FAKE_GH_CALLS", callsPath)
	t.Setenv("FAKE_GH_FAIL", "0")
	return &fakeGH{t: t, dir: dir, ghBin: ghBin, dbPath: dbPath, callsPath: callsPath}
}

func (f *fakeGH) setFailing() {
	f.t.Helper()
	f.t.Setenv("FAKE_GH_FAIL", "1")
}

func (f *fakeGH) issues() []fakeGHIssue {
	f.t.Helper()
	raw, err := os.ReadFile(f.dbPath)
	if err != nil {
		f.t.Fatal(err)
	}
	var out []fakeGHIssue
	if err := json.Unmarshal(raw, &out); err != nil {
		f.t.Fatal(err)
	}
	return out
}

func (f *fakeGH) staleIssues() []fakeGHIssue {
	var out []fakeGHIssue
	for _, iss := range f.issues() {
		if strings.HasPrefix(iss.Title, hbStalePrefix) {
			out = append(out, iss)
		}
	}
	return out
}

func (f *fakeGH) calls() [][]string {
	f.t.Helper()
	raw, err := os.ReadFile(f.callsPath)
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		f.t.Fatal(err)
	}
	var out [][]string
	for _, line := range strings.Split(strings.TrimSpace(string(raw)), "\n") {
		if line == "" {
			continue
		}
		var row []string
		if err := json.Unmarshal([]byte(line), &row); err != nil {
			f.t.Fatal(err)
		}
		out = append(out, row)
	}
	return out
}

func (f *fakeGH) mutating() [][]string {
	var out [][]string
	for _, c := range f.calls() {
		if len(c) >= 2 && c[0] == "issue" && c[1] == "list" {
			continue
		}
		out = append(out, c)
	}
	return out
}

func (f *fakeGH) runIssue(lines []string, sha string, extra ...string) (int, string) {
	f.t.Helper()
	vl := filepath.Join(f.dir, "verdict.log")
	if err := os.WriteFile(vl, []byte(strings.Join(lines, "\n")+"\n"), 0o644); err != nil {
		f.t.Fatal(err)
	}
	args := append([]string{"--verdict-log", vl, "--sha", sha, "--gh", f.ghBin}, extra...)
	var buf bytes.Buffer
	rc := runCUDADeviceSuiteIssueWith(args, &buf, cdiParseVerdict)
	return rc, buf.String()
}

func (f *fakeGH) runHeartbeat(now string, extra ...string) (int, string) {
	f.t.Helper()
	hasExpect := false
	for _, a := range extra {
		if a == "--expect" {
			hasExpect = true
			break
		}
	}
	args := []string{"--now", now, "--gh", f.ghBin}
	if !hasExpect {
		args = append(args, "--expect", "nobara")
	}
	args = append(args, extra...)
	var buf bytes.Buffer
	rc := runDeviceSuiteHeartbeatWith(args, &buf, hbJudge)
	return rc, buf.String()
}

func statusIssue(box, completed string, num int) fakeGHIssue {
	return fakeGHIssue{
		Number: num,
		Title:  hbStatusPrefix + box,
		Body:   fmt.Sprintf("completed: %s\nbox: %s\nverdict: GREEN\n", completed, box),
		State:  "open",
	}
}

var (
	sampleRedLog = []string{
		"cuda-device-suite: 90 passed, 1 failed, 0 device skips, 3 other skips, 1 failed package(s)",
		"FAILED TESTS (1):",
		"  github.com/townsendmerino/goinfer/cuda.TestBroken",
		"VERDICT: RED",
	}
	sampleGreenLog = []string{
		"cuda-device-suite: 91 passed, 0 failed, 0 device skips, 3 other skips, 0 failed package(s)",
		"VERDICT: GREEN",
	}
)

func TestCUDADeviceSuiteIssue(t *testing.T) {
	t.Run("redWithNoOpenIssueOpensOneTitledWithTheSha", func(t *testing.T) {
		f := newFakeGH(t, nil)
		rc, out := f.runIssue(append([]string{"go: some output /home/francis/x"}, sampleRedLog...), "def5678")
		if rc != 0 {
			t.Fatalf("rc=%d out=%s", rc, out)
		}
		iss := f.issues()
		if len(iss) != 1 {
			t.Fatalf("expected 1 issue, got %d", len(iss))
		}
		if iss[0].Title != "cuda-device-suite red on def5678" {
			t.Fatalf("title = %q", iss[0].Title)
		}
		if !strings.Contains(iss[0].Body, "cuda.TestBroken") {
			t.Fatalf("missing test name in body: %s", iss[0].Body)
		}
		if strings.Contains(iss[0].Body, "/home/francis") {
			t.Fatalf("home path not scrubbed: %s", iss[0].Body)
		}
		if !strings.Contains(iss[0].Body, "VERDICT: RED") {
			t.Fatalf("missing VERDICT: RED in body")
		}
	})

	t.Run("redWithAnOpenIssueCommentsOnTheNewestAndOpensNothing", func(t *testing.T) {
		f := newFakeGH(t, []fakeGHIssue{
			{Number: 41, Title: "cuda-device-suite red on abc0001", State: "open"},
			{Number: 44, Title: "cuda-device-suite red on abc0001", State: "open"},
		})
		rc, out := f.runIssue(sampleRedLog, "def5678")
		if rc != 0 {
			t.Fatalf("rc=%d out=%s", rc, out)
		}
		m := f.mutating()
		if len(m) != 1 || m[0][0] != "issue" || m[0][1] != "comment" || m[0][2] != "44" {
			t.Fatalf("mutating = %v", m)
		}
		for _, iss := range f.issues() {
			if iss.Number == 44 && !strings.Contains(iss.Body, "cuda.TestBroken") {
				t.Fatalf("missing test name in comment body: %s", iss.Body)
			}
		}
	})

	t.Run("greenClosesTheOpenIssueWithAComment", func(t *testing.T) {
		f := newFakeGH(t, []fakeGHIssue{
			{Number: 44, Title: "cuda-device-suite red on abc0001", State: "open"},
		})
		rc, _ := f.runIssue(sampleGreenLog, "def5678")
		if rc != 0 {
			t.Fatalf("rc=%d", rc)
		}
		m := f.mutating()
		if len(m) != 1 || m[0][0] != "issue" || m[0][1] != "close" || m[0][2] != "44" {
			t.Fatalf("mutating = %v", m)
		}
		joined := strings.Join(m[0], " ")
		if !strings.Contains(joined, "--comment") || !strings.Contains(joined, "def5678") {
			t.Fatalf("expected --comment with sha, got %v", m[0])
		}
	})

	t.Run("greenWithNothingOpenDoesNothing", func(t *testing.T) {
		f := newFakeGH(t, nil)
		rc, _ := f.runIssue(sampleGreenLog, "def5678")
		if rc != 0 || len(f.mutating()) != 0 {
			t.Fatalf("rc=%d mutating=%v", rc, f.mutating())
		}
	})

	t.Run("noVerdictTouchesNothingAndExitsTwo", func(t *testing.T) {
		f := newFakeGH(t, []fakeGHIssue{
			{Number: 44, Title: "cuda-device-suite red on abc0001", State: "open"},
		})
		rc, out := f.runIssue([]string{"FATAL: cannot check out origin/main"}, "def5678")
		if rc != 2 || len(f.calls()) != 0 {
			t.Fatalf("rc=%d calls=%v out=%s", rc, f.calls(), out)
		}
	})

	t.Run("failingGhIsReported", func(t *testing.T) {
		f := newFakeGH(t, nil)
		f.setFailing()
		rc, _ := f.runIssue(sampleRedLog, "def5678")
		if rc != 1 {
			t.Fatalf("expected rc=1, got %d", rc)
		}
	})

	t.Run("verdictIsLastLineNotEarlier", func(t *testing.T) {
		f := newFakeGH(t, []fakeGHIssue{
			{Number: 44, Title: "cuda-device-suite red on abc0001", State: "open"},
		})
		combined := append(append([]string(nil), sampleRedLog...), "a rerun follows")
		combined = append(combined, sampleGreenLog...)
		rc, _ := f.runIssue(combined, "def5678")
		if rc != 0 {
			t.Fatalf("rc=%d", rc)
		}
		m := f.mutating()
		if len(m) != 1 || m[0][1] != "close" || m[0][2] != "44" {
			t.Fatalf("mutating = %v", m)
		}
	})

	t.Run("metalRedOpensMetalTitledIssue", func(t *testing.T) {
		f := newFakeGH(t, nil)
		metalRed := make([]string, len(sampleRedLog))
		for i, l := range sampleRedLog {
			metalRed[i] = strings.ReplaceAll(l, "cuda-device-suite:", "metal-device-suite:")
		}
		rc, _ := f.runIssue(metalRed, "def5678", "--backend", "metal")
		if rc != 0 {
			t.Fatalf("rc=%d", rc)
		}
		iss := f.issues()
		if len(iss) != 1 || iss[0].Title != "metal-device-suite red on def5678" {
			t.Fatalf("issues = %+v", iss)
		}
		if !strings.Contains(iss[0].Body, "metal-device-suite: 90 passed") || !strings.Contains(iss[0].Body, "metal-device-suite-2026-11-17/README.md") {
			t.Fatalf("body = %s", iss[0].Body)
		}
	})

	t.Run("metalGreenClosesOnlyMetalIssue", func(t *testing.T) {
		f := newFakeGH(t, []fakeGHIssue{
			{Number: 9, Title: "metal-device-suite red on abc0001", State: "open"},
		})
		rc, _ := f.runIssue(sampleGreenLog, "def5678", "--backend", "metal")
		if rc != 0 {
			t.Fatalf("rc=%d", rc)
		}
		m := f.mutating()
		if len(m) != 1 || m[0][1] != "close" || m[0][2] != "9" {
			t.Fatalf("mutating = %v", m)
		}
		if !strings.Contains(strings.Join(m[0], " "), "metal-device-suite is green") {
			t.Fatalf("comment = %v", m[0])
		}
	})

	t.Run("plantReadingEveryVerdictAsGreenOpensNothing", func(t *testing.T) {
		f := newFakeGH(t, nil)
		vl := filepath.Join(f.dir, "v.log")
		_ = os.WriteFile(vl, []byte(strings.Join(sampleRedLog, "\n")+"\n"), 0o644)
		var buf bytes.Buffer
		runCUDADeviceSuiteIssueWith([]string{"--verdict-log", vl, "--sha", "def5678", "--gh", f.ghBin}, &buf, func([]string) string {
			return "GREEN"
		})
		if len(f.mutating()) != 0 {
			t.Fatalf("plant should open no issue, got %v", f.mutating())
		}
	})
}

func TestDeviceSuiteHeartbeat(t *testing.T) {
	completedLineRe := regexp.MustCompile(`(?m)^completed: \d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$`)

	t.Run("greenRunCreatesStatusIssue", func(t *testing.T) {
		f := newFakeGH(t, nil)
		rc, out := f.runIssue(sampleGreenLog, "abc12345", "--box", "nobara")
		if rc != 0 {
			t.Fatalf("rc=%d out=%s", rc, out)
		}
		iss := f.issues()
		if len(iss) != 1 || iss[0].Title != "device-suite status: nobara" {
			t.Fatalf("issues = %+v", iss)
		}
		if !completedLineRe.MatchString(iss[0].Body) || !strings.Contains(iss[0].Body, "verdict: GREEN") {
			t.Fatalf("body = %s", iss[0].Body)
		}
	})

	t.Run("secondRunRewritesSameIssue", func(t *testing.T) {
		f := newFakeGH(t, []fakeGHIssue{statusIssue("nobara", "2026-11-04T01:00:00Z", 7)})
		rc, _ := f.runIssue(sampleGreenLog, "abc12345", "--box", "nobara")
		if rc != 0 {
			t.Fatalf("rc=%d", rc)
		}
		iss := f.issues()
		if len(iss) != 1 || strings.Contains(iss[0].Body, "2026-11-04") {
			t.Fatalf("issues = %+v", iss)
		}
	})

	t.Run("noVerdictWritesNoHeartbeat", func(t *testing.T) {
		f := newFakeGH(t, []fakeGHIssue{statusIssue("nobara", "2026-11-04T01:00:00Z", 7)})
		rc, _ := f.runIssue([]string{"FATAL: cannot check out origin/main"}, "abc12345", "--box", "nobara")
		if rc != 2 || !strings.Contains(f.issues()[0].Body, "2026-11-04") {
			t.Fatalf("rc=%d issues=%+v", rc, f.issues())
		}
	})

	t.Run("historyReplayThirteenSilentNightsIsStale", func(t *testing.T) {
		f := newFakeGH(t, []fakeGHIssue{statusIssue("nobara", "2026-11-04T01:30:00Z", 7)})
		rc, out := f.runHeartbeat("2026-11-17T18:00:00Z")
		if rc != 1 {
			t.Fatalf("rc=%d out=%s", rc, out)
		}
		st := f.staleIssues()
		if len(st) != 1 || st[0].Title != "device-suite heartbeat stale: nobara" || !strings.Contains(st[0].Body, "2026-11-04") {
			t.Fatalf("stale = %+v", st)
		}
	})

	t.Run("nightlyRunsKeepItFresh", func(t *testing.T) {
		for day := 5; day <= 17; day++ {
			f := newFakeGH(t, []fakeGHIssue{statusIssue("nobara", fmt.Sprintf("2026-11-%02dT01:30:00Z", day), 7)})
			rc, out := f.runHeartbeat(fmt.Sprintf("2026-11-%02dT18:00:00Z", day))
			if rc != 0 || len(f.staleIssues()) != 0 {
				t.Fatalf("day %d: rc=%d out=%s stale=%+v", day, rc, out, f.staleIssues())
			}
		}
	})

	t.Run("limitIs36Hours", func(t *testing.T) {
		f1 := newFakeGH(t, []fakeGHIssue{statusIssue("nobara", "2026-11-16T06:00:00Z", 7)})
		if rc, _ := f1.runHeartbeat("2026-11-17T18:00:00Z"); rc != 0 {
			t.Fatalf("exact 36h should be fresh, got rc=%d", rc)
		}
		f2 := newFakeGH(t, []fakeGHIssue{statusIssue("nobara", "2026-11-16T05:59:00Z", 7)})
		if rc, _ := f2.runHeartbeat("2026-11-17T18:00:00Z"); rc != 1 {
			t.Fatalf("36h01m should be stale, got rc=%d", rc)
		}
	})

	t.Run("noStatusIssueIsStale", func(t *testing.T) {
		f := newFakeGH(t, nil)
		if rc, _ := f.runHeartbeat("2026-11-17T18:00:00Z"); rc != 1 || len(f.staleIssues()) != 1 {
			t.Fatalf("rc=%d stale=%+v", rc, f.staleIssues())
		}
	})

	t.Run("staleBoxCommentsOnOpenIssue", func(t *testing.T) {
		f := newFakeGH(t, []fakeGHIssue{statusIssue("nobara", "2026-11-04T01:30:00Z", 7)})
		f.runHeartbeat("2026-11-17T18:00:00Z")
		f.runHeartbeat("2026-11-18T18:00:00Z")
		if len(f.staleIssues()) != 1 {
			t.Fatalf("expected 1 stale issue, got %d", len(f.staleIssues()))
		}
	})

	t.Run("freshHeartbeatClosesStaleIssue", func(t *testing.T) {
		f := newFakeGH(t, []fakeGHIssue{statusIssue("nobara", "2026-11-04T01:30:00Z", 7)})
		f.runHeartbeat("2026-11-17T18:00:00Z")
		iss := f.issues()
		for i := range iss {
			if iss[i].Title == hbStatusPrefix+"nobara" {
				iss[i].Body = "completed: 2026-11-18T01:30:00Z\n"
			}
		}
		b, _ := json.Marshal(iss)
		_ = os.WriteFile(f.dbPath, b, 0o644)
		rc, _ := f.runHeartbeat("2026-11-18T18:00:00Z")
		if rc != 0 {
			t.Fatalf("rc=%d", rc)
		}
		st := f.staleIssues()
		if len(st) != 1 || st[0].State != "closed" {
			t.Fatalf("stale = %+v", st)
		}
	})

	t.Run("eachExpectedBoxJudgedAlone", func(t *testing.T) {
		f := newFakeGH(t, []fakeGHIssue{
			statusIssue("nobara", "2026-11-17T01:30:00Z", 7),
			statusIssue("mac", "2026-11-10T01:30:00Z", 8),
		})
		rc, _ := f.runHeartbeat("2026-11-17T18:00:00Z", "--expect", "nobara", "--expect", "mac")
		if rc != 1 {
			t.Fatalf("rc=%d", rc)
		}
		st := f.staleIssues()
		if len(st) != 1 || st[0].Title != "device-suite heartbeat stale: mac" {
			t.Fatalf("stale = %+v", st)
		}
	})

	t.Run("failingGhExitsThree", func(t *testing.T) {
		f := newFakeGH(t, nil)
		f.setFailing()
		if rc, _ := f.runHeartbeat("2026-11-17T18:00:00Z"); rc != 3 {
			t.Fatalf("expected rc=3, got %d", rc)
		}
	})

	t.Run("defaultExpectsBothBoxes", func(t *testing.T) {
		f := newFakeGH(t, []fakeGHIssue{statusIssue("nobara", "2026-11-17T01:30:00Z", 7)})
		var buf bytes.Buffer
		rc := runDeviceSuiteHeartbeatWith([]string{"--now", "2026-11-17T18:00:00Z", "--gh", f.ghBin}, &buf, hbJudge)
		if rc != 1 {
			t.Fatalf("rc=%d out=%s", rc, buf.String())
		}
		st := f.staleIssues()
		if len(st) != 1 || st[0].Title != "device-suite heartbeat stale: mac" {
			t.Fatalf("stale = %+v", st)
		}
	})

	t.Run("plantFreshFilesNothing", func(t *testing.T) {
		f := newFakeGH(t, []fakeGHIssue{statusIssue("nobara", "2026-11-04T01:30:00Z", 7)})
		var buf bytes.Buffer
		rc := runDeviceSuiteHeartbeatWith(
			[]string{"--now", "2026-11-17T18:00:00Z", "--gh", f.ghBin, "--expect", "nobara"},
			&buf,
			func(_ []ghIssue, expect []string, _ time.Time, _ float64) []hbBoxResult {
				var out []hbBoxResult
				for _, b := range expect {
					out = append(out, hbBoxResult{box: b, fresh: true, text: "plant"})
				}
				return out
			},
		)
		if rc != 0 || len(f.staleIssues()) != 0 {
			t.Fatalf("rc=%d stale=%+v", rc, f.staleIssues())
		}
	})
}

func runGit(t *testing.T, dir string, args ...string) {
	t.Helper()
	full := append([]string{"-C", dir, "-c", "user.email=t@example.com", "-c", "user.name=T"}, args...)
	cmd := exec.Command("git", full...)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("git %v failed: %v\n%s", args, err, out)
	}
}

func writeTestFile(t *testing.T, base, rel, text string) {
	t.Helper()
	p := filepath.Join(base, rel)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestNotesReaders(t *testing.T) {
	const dup = "- **P1 · first**\n- **P1 · second**\n"

	newScratch := func(t *testing.T) (string, string) {
		t.Helper()
		base := t.TempDir()
		repo := filepath.Join(base, "goinfer")
		notes := filepath.Join(base, "goinfer-notes")
		if err := os.MkdirAll(filepath.Join(repo, "docs"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(notes, 0o755); err != nil {
			t.Fatal(err)
		}
		runGit(t, repo, "init", "-q")
		runGit(t, notes, "init", "-q")
		return repo, notes
	}

	baseNames := func(paths []string) []string {
		out := make([]string, len(paths))
		for i, p := range paths {
			out[i] = filepath.Base(p)
		}
		return out
	}

	t.Run("docsLayoutWithoutCheckout", func(t *testing.T) {
		repo, _ := newScratch(t)
		writeTestFile(t, repo, "docs/queue-a.md", dup)
		writeTestFile(t, repo, "docs/QUEUE.md", "# q\n")
		got := baseNames(dicScopedFiles(repo, ""))
		if strings.Join(got, ",") != "queue-a.md,QUEUE.md" {
			t.Fatalf("got %v", got)
		}
		if dicQueueDir(repo, "") != filepath.Join(repo, "docs") {
			t.Fatalf("queueDir = %s", dicQueueDir(repo, ""))
		}
	})

	t.Run("siblingCheckoutWithQueuesWins", func(t *testing.T) {
		repo, notes := newScratch(t)
		writeTestFile(t, repo, "docs/queue-a.md", dup)
		writeTestFile(t, notes, "queues/queue-b.md", dup)
		got := baseNames(dicScopedFiles(repo, ""))
		if strings.Join(got, ",") != "queue-b.md" {
			t.Fatalf("got %v", got)
		}
	})

	t.Run("checkoutWithoutQueuesKeepsDocs", func(t *testing.T) {
		repo, notes := newScratch(t)
		writeTestFile(t, repo, "docs/queue-a.md", dup)
		writeTestFile(t, notes, "plans/plan-x.md", "x\n")
		got := baseNames(dicScopedFiles(repo, ""))
		if strings.Join(got, ",") != "queue-a.md" {
			t.Fatalf("got %v", got)
		}
	})

	t.Run("explicitNotesPath", func(t *testing.T) {
		repo, notes := newScratch(t)
		other := filepath.Join(filepath.Dir(notes), "elsewhere")
		writeTestFile(t, other, "queues/queue-c.md", dup)
		got := baseNames(dicScopedFiles(repo, other))
		if strings.Join(got, ",") != "queue-c.md" {
			t.Fatalf("got %v", got)
		}
	})

	t.Run("collisionsFoundInNotes", func(t *testing.T) {
		repo, notes := newScratch(t)
		writeTestFile(t, notes, "queues/queue-b.md", dup+"- **P2 (original) · old**\n- **P2 · new**\n")
		cols, err := dicFindCollisions(filepath.Join(notes, "queues/queue-b.md"))
		if err != nil {
			t.Fatal(err)
		}
		if len(cols) != 1 || len(cols["P1"]) != 2 {
			t.Fatalf("cols = %+v", cols)
		}
		var buf bytes.Buffer
		if rc := runDocIDCollisionsWith([]string{"--root", repo}, &buf); rc != 1 {
			t.Fatalf("expected rc=1, got %d (%s)", rc, buf.String())
		}
	})

	t.Run("taskDocsFromCheckoutAndDatesFromItsGit", func(t *testing.T) {
		repo, notes := newScratch(t)
		writeTestFile(t, repo, "docs/tasks/task-old.md", "# old\n")
		writeTestFile(t, notes, "tasks/task-a.md", "# a\n<!-- doc-reviewed: 2000-01-01 -->\n")
		writeTestFile(t, notes, "tasks/parked/task-b.md", "# b\n")
		runGit(t, notes, "add", ".")
		runGit(t, notes, "commit", "-q", "-m", "c")

		nr := drsNotesRoot(repo, "")
		wantNR, _ := filepath.EvalSymlinks(notes)
		if nr != wantNR {
			t.Fatalf("notesRoot = %q, want %q", nr, wantNR)
		}
		got := baseNames(drsReviewScopedDocs(repo, nr))
		sort.Strings(got)
		if strings.Join(got, ",") != "task-a.md,task-b.md" {
			t.Fatalf("got %v", got)
		}
		if d := drsLastCommitDate(drsTaskBase(repo, nr), "tasks/task-a.md"); d == "" {
			t.Fatalf("expected commit date in notes repo")
		}
		if d := drsLastCommitDate(repo, "tasks/task-a.md"); d != "" {
			t.Fatalf("goinfer repo should not have tasks/task-a.md, got %q", d)
		}
		var buf bytes.Buffer
		if rc := runDocReviewStalenessWith([]string{"--root", repo}, &buf); rc != 1 {
			t.Fatalf("expected stale rc=1, got %d:\n%s", rc, buf.String())
		}
	})

	t.Run("withoutTasksInCheckoutDocsTasksIsRead", func(t *testing.T) {
		repo, notes := newScratch(t)
		writeTestFile(t, repo, "docs/tasks/task-old.md", "# old\n")
		writeTestFile(t, notes, "plans/plan-x.md", "x\n")
		nr := drsNotesRoot(repo, "")
		if nr != "" {
			t.Fatalf("expected empty notesRoot, got %q", nr)
		}
		got := baseNames(drsReviewScopedDocs(repo, nr))
		if strings.Join(got, ",") != "task-old.md" {
			t.Fatalf("got %v", got)
		}
	})

	t.Run("citationIndexBesideQueueInCheckout", func(t *testing.T) {
		repo, notes := newScratch(t)
		row := "| `notes:tasks/task-a.md|pkg/x.go:3` | goinfer | `func f()` |"
		writeTestFile(t, notes, "tasks/task-a.md", "# a\n")
		writeTestFile(t, notes, "queues/citation-index.md", drsMarkBegin+"\n"+row+"\n")
		nr := drsNotesRoot(repo, "")
		idx := drsParseCitationIndex(repo, nr)
		cites := idx["notes:tasks/task-a.md"]
		if len(cites) != 1 || cites[0].cited != "pkg/x.go" || cites[0].repo != "goinfer" {
			t.Fatalf("idx = %+v", idx)
		}
	})
}
