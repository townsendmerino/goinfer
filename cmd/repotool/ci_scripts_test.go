package main

import (
	"bytes"
	"encoding/json"
	"encoding/xml"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"testing"
)

func requireUnixBash(t *testing.T) {
	t.Helper()
	if runtime.GOOS == "windows" {
		t.Skip("bash CI script tests run on Unix")
	}
	if _, err := exec.LookPath("bash"); err != nil {
		t.Skip("bash not on PATH")
	}
}

func repoRootForBatch8(t *testing.T) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	root := filepath.Clean(filepath.Join(wd, "..", ".."))
	if _, err := os.Stat(filepath.Join(root, "go.mod")); err != nil {
		t.Fatalf("repo root %s missing go.mod: %v", root, err)
	}
	return root
}

// ============================================================================
// scripts/apidiff_check.sh --classify (was scripts/test_apidiff_check.py)
// ============================================================================

const (
	apidiffMod  = "github.com/townsendmerino/goinfer"
	apidiffHard = "decoder Config\ndecoder (*Model).Config\ndecoder Options\ndecoder (*Model).Dims\ndecoder Options.Cfg\n" +
		"decoder (*Model).Foo\ndecoder (*Model).Bar\ndecoder (*Model).Baz\ndecoder/config Config\ndecoder/config Config.*\n"
	apidiffAliases = "# header\ndecoder Config = decoder/config.Config\n"
)

func runAPIDiffClassify(t *testing.T, lines []string, hard, aliases, pkg string) (int, []string) {
	t.Helper()
	d := t.TempDir()
	hp := filepath.Join(d, "hard.txt")
	ap := filepath.Join(d, "aliases.txt")
	if err := os.WriteFile(hp, []byte(hard), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(ap, []byte(aliases), 0o644); err != nil {
		t.Fatal(err)
	}
	script := filepath.Join(repoRootForBatch8(t), "scripts", "apidiff_check.sh")
	cmd := exec.Command("bash", script, "--classify", pkg)
	cmd.Stdin = strings.NewReader(strings.Join(lines, "\n") + "\n")
	cmd.Env = append(os.Environ(), "APIDIFF_HARD="+hp, "APIDIFF_ALIASES="+ap)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	rc := 0
	if err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			rc = ee.ExitCode()
		} else {
			t.Fatalf("run apidiff_check.sh: %v (%s)", err, stderr.String())
		}
	}
	var verdicts []string
	for _, line := range strings.Split(strings.TrimSuffix(stdout.String(), "\n"), "\n") {
		if line == "" {
			continue
		}
		v, _, _ := strings.Cut(line, " ")
		verdicts = append(verdicts, v)
	}
	return rc, verdicts
}

func TestAPIDiffCheck(t *testing.T) {
	requireUnixBash(t)

	cases := []struct {
		name     string
		lines    []string
		aliases  string
		pkg      string
		wantRC   int
		wantVerd []string
	}{
		{"listed_alias_is_compatible", []string{"- Config: changed from Config to " + apidiffMod + "/decoder/config.Config"}, apidiffAliases, "decoder", 0, []string{"ALIAS"}},
		{"method_whose_text_is_unchanged_through_the_alias_is_compatible", []string{"- (*Model).Config: changed from func() *Config to func() *Config"}, apidiffAliases, "decoder", 0, []string{"ALIAS"}},
		{"unlisted_alias_stays_fatal", []string{"- Options: changed from Options to " + apidiffMod + "/decoder/opts.Options"}, apidiffAliases, "decoder", 1, []string{"HARD"}},
		{"listed_entry_with_a_different_name_stays_fatal", []string{"- Config: changed from Config to " + apidiffMod + "/decoder/config.Settings"}, apidiffAliases, "decoder", 1, []string{"HARD"}},
		{"listed_name_into_another_package_stays_fatal", []string{"- Config: changed from Config to " + apidiffMod + "/decoder/other.Config"}, apidiffAliases, "decoder", 1, []string{"HARD"}},
		{"method_whose_text_changed_stays_fatal", []string{"- (*Model).Config: changed from func() *Config to func(int) *Config"}, apidiffAliases, "decoder", 1, []string{"HARD"}},
		{"unchanged_text_naming_no_listed_alias_stays_fatal", []string{"- (*Model).Dims: changed from func() Dims to func() Dims"}, apidiffAliases, "decoder", 1, []string{"HARD"}},
		{"unchanged_text_on_a_field_stays_fatal", []string{"- Options.Cfg: changed from Config to Config"}, apidiffAliases, "decoder", 1, []string{"HARD"}},
		{"listed_alias_removed_stays_fatal", []string{"- Config: removed"}, apidiffAliases, "decoder", 1, []string{"HARD"}},
		{"without_the_list_the_alias_is_fatal", []string{"- Config: changed from Config to " + apidiffMod + "/decoder/config.Config"}, "", "decoder", 1, []string{"HARD"}},
		{"method_with_another_type_in_its_signature_stays_fatal", []string{"- (*Model).Foo: changed from func(Options) *Config to func(Options) *Config"}, apidiffAliases, "decoder", 1, []string{"HARD"}},
		{"method_taking_the_alias_stays_fatal", []string{"- (*Model).Bar: changed from func(*Config) int to func(*Config) int"}, apidiffAliases, "decoder", 1, []string{"HARD"}},
		{"method_returning_the_alias_with_builtin_params_is_compatible", []string{"- (*Model).Baz: changed from func(int, string) *Config to func(int, string) *Config"}, apidiffAliases, "decoder", 0, []string{"ALIAS"}},
		{"a_removed_field_of_the_aliased_type_is_fatal", []string{"- Config.MaxPositions: removed"}, apidiffAliases, "decoder/config", 1, []string{"HARD"}},
		{"a_changed_method_of_the_aliased_type_is_fatal", []string{"- (*Config).EOSIDs: changed from func() []int to func() []int64"}, apidiffAliases, "decoder/config", 1, []string{"HARD"}},
		{"the_wildcard_covers_members_only", []string{"- ConfigX: removed", "- Configs.A: removed"}, apidiffAliases, "decoder/config", 0, []string{"EXPERIMENTAL", "EXPERIMENTAL"}},
		{"experimental_names_stay_informational", []string{"- ActKind: changed from ActKind to " + apidiffMod + "/internal/runtime/program.ActKind"}, apidiffAliases, "decoder", 0, []string{"EXPERIMENTAL"}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rc, v := runAPIDiffClassify(t, tc.lines, apidiffHard, tc.aliases, tc.pkg)
			if rc != tc.wantRC || !reflect.DeepEqual(v, tc.wantVerd) {
				t.Fatalf("got (%d, %v), want (%d, %v)", rc, v, tc.wantRC, tc.wantVerd)
			}
		})
	}
}

// ============================================================================
// Book vs site CSS tokens (was scripts/test_book_tokens.py)
// ============================================================================

var (
	cssDeclRe  = regexp.MustCompile(`--([a-z0-9-]+)\s*:\s*([^;}]+)`)
	cssSpaceRe = regexp.MustCompile(`\s+`)
	cssCommaRe = regexp.MustCompile(`\s*,\s*`)
)

func cssBlock(text string, start int) (string, error) {
	rel := strings.IndexByte(text[start:], '{')
	if rel < 0 {
		return "", fmt.Errorf("missing opening brace after %d", start)
	}
	i := start + rel
	depth := 0
	for j := i; j < len(text); j++ {
		if text[j] == '{' {
			depth++
		} else if text[j] == '}' {
			depth--
			if depth == 0 {
				return text[i+1 : j], nil
			}
		}
	}
	return "", fmt.Errorf("unbalanced braces")
}

func cssDecls(body string) map[string]string {
	out := make(map[string]string)
	for _, m := range cssDeclRe.FindAllStringSubmatch(body, -1) {
		v := strings.ToLower(strings.Trim(strings.TrimSpace(m[2]), ";"))
		v = cssSpaceRe.ReplaceAllString(v, " ")
		out[m[1]] = cssCommaRe.ReplaceAllString(v, ",")
	}
	return out
}

func cssTokens(t *testing.T, path string) (map[string]string, map[string]string) {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	text := string(raw)
	rootIdx := strings.Index(text, ":root")
	if rootIdx < 0 {
		t.Fatalf("%s: missing :root", path)
	}
	lightBody, err := cssBlock(text, rootIdx)
	if err != nil {
		t.Fatalf("%s light block: %v", path, err)
	}
	dmRel := strings.Index(text[rootIdx:], "prefers-color-scheme: dark")
	if dmRel < 0 {
		t.Fatalf("%s: missing prefers-color-scheme: dark", path)
	}
	inner, err := cssBlock(text, rootIdx+dmRel)
	if err != nil {
		t.Fatalf("%s dark media block: %v", path, err)
	}
	innerRoot := strings.Index(inner, ":root")
	if innerRoot < 0 {
		t.Fatalf("%s: missing :root inside dark media block", path)
	}
	darkBody, err := cssBlock(inner, innerRoot)
	if err != nil {
		t.Fatalf("%s dark :root block: %v", path, err)
	}
	return cssDecls(lightBody), cssDecls(darkBody)
}

func TestBookTokens(t *testing.T) {
	root := repoRootForBatch8(t)
	bookPath := filepath.Join(root, "docs", "book-search", "head-custom.html")
	sitePaths := []string{
		filepath.Join(root, "apps", "site", "mockups", "home.html"),
		filepath.Join(root, "apps", "site", "mockups", "models.html"),
		filepath.Join(root, "apps", "site", "mockups", "different-confidence.html"),
	}
	names := []string{
		"ground", "surface", "sunk", "line", "ink", "ink-2", "muted", "accent", "accent-soft", "on-accent",
		"f-display", "f-body", "f-mono",
	}

	t.Run("book_matches_the_site", func(t *testing.T) {
		bl, bd := cssTokens(t, bookPath)
		for _, path := range sitePaths {
			sl, sd := cssTokens(t, path)
			name := filepath.Base(path)
			for _, n := range names {
				if bl[n] != sl[n] {
					t.Errorf("light --%s: book %q vs %s %q", n, bl[n], name, sl[n])
				}
			}
			for _, n := range names[:10] {
				if bd[n] != sd[n] {
					t.Errorf("dark --%s: book %q vs %s %q", n, bd[n], name, sd[n])
				}
			}
		}
	})

	t.Run("the_workflows_guards_still_hold", func(t *testing.T) {
		raw, err := os.ReadFile(bookPath)
		if err != nil {
			t.Fatal(err)
		}
		text := string(raw)
		if strings.Contains(text, "{%") {
			t.Fatalf("head-custom.html must not contain Liquid tags")
		}
		if open, close := strings.Count(text, "<!--"), strings.Count(text, "-->"); open != 1 || close != 1 {
			t.Fatalf("head-custom.html HTML comment count = (%d, %d), want (1, 1)", open, close)
		}
	})

	t.Run("every_token_is_present", func(t *testing.T) {
		bl, bd := cssTokens(t, bookPath)
		for _, n := range names {
			if _, ok := bl[n]; !ok {
				t.Errorf("light block missing --%s", n)
			}
		}
		for _, n := range names[:10] {
			if _, ok := bd[n]; !ok {
				t.Errorf("dark block missing --%s", n)
			}
		}
	})
}

// ============================================================================
// scripts/ci_skip_count.sh (was scripts/test_ci_skip_count.py)
// ============================================================================

func skipCountEvent(action, test string) string {
	type ev struct {
		Time    string  `json:"Time"`
		Action  string  `json:"Action"`
		Package string  `json:"Package"`
		Test    string  `json:"Test,omitempty"`
		Elapsed float64 `json:"Elapsed"`
	}
	b, _ := json.Marshal(ev{
		Time:    "2026-11-18T00:00:00Z",
		Action:  action,
		Package: "p",
		Test:    test,
		Elapsed: 0.1,
	})
	return string(b)
}

func runCISkipCount(t *testing.T, events []string) (int, string) {
	t.Helper()
	f := filepath.Join(t.TempDir(), "test.json")
	if err := os.WriteFile(f, []byte(strings.Join(events, "\n")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	sh := filepath.Join(repoRootForBatch8(t), "scripts", "ci_skip_count.sh")
	cmd := exec.Command("bash", sh, f)
	var stdout bytes.Buffer
	cmd.Stdout = &stdout
	err := cmd.Run()
	rc := 0
	if err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			rc = ee.ExitCode()
		} else {
			t.Fatalf("run ci_skip_count.sh: %v", err)
		}
	}
	return rc, stdout.String()
}

func TestCISkipCount(t *testing.T) {
	requireUnixBash(t)

	t.Run("countsTopLevelOnly", func(t *testing.T) {
		rc, out := runCISkipCount(t, []string{
			skipCountEvent("pass", "A"), skipCountEvent("pass", "B"),
			skipCountEvent("skip", "C"), skipCountEvent("skip", "C/sub"),
			skipCountEvent("fail", "D"), skipCountEvent("fail", ""),
		})
		if rc != 0 || !strings.Contains(out, "== TESTS: 2 passed, 1 skipped, 1 failed (top-level) ==") {
			t.Fatalf("got rc=%d out=%q", rc, out)
		}
	})

	t.Run("anAllSkippedRunShowsItsSkips", func(t *testing.T) {
		_, out := runCISkipCount(t, []string{
			skipCountEvent("skip", "A"), skipCountEvent("skip", "B"), skipCountEvent("pass", ""),
		})
		if !strings.Contains(out, "0 passed, 2 skipped, 0 failed") {
			t.Fatalf("out=%q", out)
		}
	})

	t.Run("anEmptyCaptureIsRefused", func(t *testing.T) {
		rc, _ := runCISkipCount(t, []string{skipCountEvent("pass", "")})
		if rc != 1 {
			t.Fatalf("got rc=%d, want 1", rc)
		}
	})
}

// ============================================================================
// scripts/ci_fail_summary.sh (was scripts/test_ci_fail_summary.py)
// ============================================================================

var ciFailFlakeRe = regexp.MustCompile(`--- FAIL: (Test[A-Za-z0-9_]+(?:/[^\s"\\]+)?)`)

func failEv(action, test, pkg string, out *string, extra map[string]any) string {
	if pkg == "" {
		pkg = "decoder"
	}
	fullPkg := apidiffMod + "/" + pkg
	if pkg == "." {
		fullPkg = apidiffMod
	}
	var buf bytes.Buffer
	buf.WriteString(`{"Time":"2026-11-27T16:39:47.243047-08:00","Action":`)
	writeJSONStr(&buf, action)
	buf.WriteString(`,"Package":`)
	writeJSONStr(&buf, fullPkg)
	if test != "" {
		buf.WriteString(`,"Test":`)
		writeJSONStr(&buf, test)
	}
	if out == nil {
		buf.WriteString(`,"Elapsed":0.1`)
	} else {
		buf.WriteString(`,"Output":`)
		writeJSONStr(&buf, *out)
	}
	for k, v := range extra {
		buf.WriteByte(',')
		writeJSONStr(&buf, k)
		buf.WriteByte(':')
		b, _ := json.Marshal(v)
		buf.Write(b)
	}
	buf.WriteByte('}')
	return buf.String()
}

func writeJSONStr(buf *bytes.Buffer, s string) {
	enc := json.NewEncoder(buf)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(s)
	// json.Encoder appends a trailing newline; strip it.
	b := buf.Bytes()
	if len(b) > 0 && b[len(b)-1] == '\n' {
		buf.Truncate(len(b) - 1)
	}
}

func strPtr(s string) *string { return &s }

func failBuildEv(action, pkg string, out *string) string {
	m := map[string]any{
		"ImportPath": fmt.Sprintf("%s/%s [%s/%s.test]", apidiffMod, pkg, apidiffMod, pkg),
		"Action":     action,
	}
	if out != nil {
		m["Output"] = *out
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(m)
	return strings.TrimSuffix(buf.String(), "\n")
}

func failingEvents(test, pkg string, lines []string) []string {
	if pkg == "" {
		pkg = "decoder"
	}
	if lines == nil {
		lines = []string{"    x_test.go:7: got 1, want 2\n"}
	}
	out := []string{
		failEv("run", test, pkg, nil, nil),
		failEv("output", test, pkg, strPtr("=== RUN   "+test+"\n"), map[string]any{"OutputType": "frame"}),
	}
	for _, l := range lines {
		out = append(out, failEv("output", test, pkg, strPtr(l), nil))
	}
	out = append(out,
		failEv("output", test, pkg, strPtr("--- FAIL: "+test+" (0.00s)\n"), map[string]any{"OutputType": "frame"}),
		failEv("fail", test, pkg, nil, nil),
	)
	return out
}

func passingEvents(test, pkg string, lines []string) []string {
	if pkg == "" {
		pkg = "decoder"
	}
	out := []string{failEv("run", test, pkg, nil, nil)}
	for _, l := range lines {
		out = append(out, failEv("output", test, pkg, strPtr(l), nil))
	}
	out = append(out,
		failEv("output", test, pkg, strPtr("--- PASS: "+test+" (0.00s)\n"), nil),
		failEv("pass", test, pkg, nil, nil),
	)
	return out
}

func runCIFailSummary(t *testing.T, events []string, envOverrides map[string]string, customPath string) (int, string) {
	t.Helper()
	target := customPath
	if target == "" {
		target = filepath.Join(t.TempDir(), "test.json")
		if err := os.WriteFile(target, []byte(strings.Join(events, "\n")+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	sh := filepath.Join(repoRootForBatch8(t), "scripts", "ci_fail_summary.sh")
	cmd := exec.Command("bash", sh, target)
	var env []string
	for _, kv := range os.Environ() {
		if strings.HasPrefix(kv, "GITHUB_STEP_SUMMARY=") || strings.HasPrefix(kv, "GITHUB_JOB=") {
			continue
		}
		if _, overridden := envOverrides[strings.SplitN(kv, "=", 2)[0]]; overridden {
			continue
		}
		env = append(env, kv)
	}
	for k, v := range envOverrides {
		env = append(env, k+"="+v)
	}
	cmd.Env = env
	out, err := cmd.CombinedOutput()
	rc := 0
	if err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			rc = ee.ExitCode()
		} else {
			t.Fatalf("run ci_fail_summary.sh: %v (%s)", err, string(out))
		}
	}
	return rc, string(out)
}

func TestCIFailSummary_Names(t *testing.T) {
	requireUnixBash(t)

	t.Run("a_green_file_prints_nothing", func(t *testing.T) {
		ev := append(passingEvents("TestA", "decoder", nil),
			failBuildEv("build-output", "decoder", strPtr("ld: warning: something\n")),
			failEv("pass", "", "decoder", nil, nil),
		)
		rc, out := runCIFailSummary(t, ev, nil, "")
		if rc != 0 || out != "" {
			t.Fatalf("got (%d, %q), want (0, \"\")", rc, out)
		}
	})

	t.Run("the_failed_tests_come_first_whatever_passed_around_them", func(t *testing.T) {
		noise := make([]string, 2000)
		for i := range noise {
			noise[i] = fmt.Sprintf("    a_test.go:%d: row %d FAIL-looking panic text\n", i, i)
		}
		var ev []string
		ev = append(ev, passingEvents("TestNoisy", "decoder", noise)...)
		ev = append(ev, failingEvents("TestBroken", "decoder", nil)...)
		ev = append(ev, failingEvents("TestTable/case_2", "decoder", nil)...)
		ev = append(ev, failingEvents("TestTable", "decoder", nil)...)
		ev = append(ev, passingEvents("TestLater", "decoder", noise)...)
		ev = append(ev, failEv("fail", "", "decoder", nil, nil), failEv("pass", "", "chat", nil, nil))
		rc, out := runCIFailSummary(t, ev, nil, "")
		if rc != 0 {
			t.Fatalf("rc=%d", rc)
		}
		lines := strings.Split(out, "\n")
		want := []string{
			"== FAILED: 3 tests; 1 packages, 0 of them with no failing test ==",
			"--- FAIL: TestBroken (decoder)",
			"--- FAIL: TestTable/case_2 (decoder)",
			"--- FAIL: TestTable (decoder)",
		}
		if len(lines) < 4 || !reflect.DeepEqual(lines[:4], want) {
			t.Fatalf("first 4 lines = %v, want %v", lines[:min(len(lines), 4)], want)
		}
		if strings.Contains(out, "row 5 FAIL-looking") {
			t.Fatalf("a passing test's output was printed")
		}
	})

	t.Run("a_package_is_named_by_its_path_in_the_module", func(t *testing.T) {
		var ev []string
		ev = append(ev, failingEvents("TestRoot", ".", nil)...)
		ev = append(ev, failingEvents("TestDeep", "internal/runtime/mem", nil)...)
		ev = append(ev, failEv("fail", "", ".", nil, nil), failEv("fail", "", "internal/runtime/mem", nil, nil))
		_, out := runCIFailSummary(t, ev, nil, "")
		if !strings.Contains(out, "--- FAIL: TestRoot (.)") || !strings.Contains(out, "--- FAIL: TestDeep (internal/runtime/mem)") {
			t.Fatalf("out=%s", out)
		}
	})

	t.Run("an_events_field_order_does_not_matter", func(t *testing.T) {
		e := `{"Action":"fail","Test":"TestX","Elapsed":0,"Package":"` + apidiffMod + `/chat"}`
		_, out := runCIFailSummary(t, []string{e}, nil, "")
		if !strings.Contains(out, "--- FAIL: TestX (chat)") {
			t.Fatalf("out=%s", out)
		}
	})

	t.Run("a_subtest_name_with_a_quote_or_a_non_ascii_letter", func(t *testing.T) {
		var ev []string
		ev = append(ev, failingEvents(`TestT/quote"d`, "decoder", nil)...)
		ev = append(ev, failingEvents("TestT/ünï", "decoder", nil)...)
		ev = append(ev, failEv("fail", "", "decoder", nil, nil))
		_, out := runCIFailSummary(t, ev, nil, "")
		for _, needle := range []string{
			`--- FAIL: TestT/quote"d (decoder)`,
			"--- FAIL: TestT/ünï (decoder)",
			`== TestT/quote"d (decoder), 3 lines of output ==`,
		} {
			if !strings.Contains(out, needle) {
				t.Errorf("missing %q in:\n%s", needle, out)
			}
		}
	})

	t.Run("the_flake_record_reads_the_names_from_the_log", func(t *testing.T) {
		hang := []string{"panic: test timed out after 30m0s\n", "\trunning tests:\n", "\t\tTestHangs (29m59s)\n", "\n", "goroutine 65 [running]:\n"}
		var ev []string
		ev = append(ev, failingEvents("TestBroken", "decoder", nil)...)
		ev = append(ev, failingEvents("TestTable/case_2", "decoder", nil)...)
		ev = append(ev, failEv("fail", "", "decoder", nil, nil))
		ev = append(ev, failEv("run", "TestHangs", "serveapp", nil, nil))
		for _, l := range hang {
			ev = append(ev, failEv("output", "TestHangs", "serveapp", strPtr(l), nil))
		}
		ev = append(ev, failEv("fail", "", "serveapp", nil, nil))
		_, out := runCIFailSummary(t, ev, nil, "")
		var prefixed []string
		for _, l := range strings.Split(out, "\n") {
			prefixed = append(prefixed, "2026-11-27T04:04:58.8168616Z "+l)
		}
		log := strings.Join(prefixed, "\n")
		seen := map[string]bool{}
		for _, m := range ciFailFlakeRe.FindAllStringSubmatch(log, -1) {
			seen[m[1]] = true
		}
		var found []string
		for k := range seen {
			found = append(found, k)
		}
		sort.Strings(found)
		want := []string{"TestBroken", "TestHangs", "TestTable/case_2"}
		if !reflect.DeepEqual(found, want) {
			t.Fatalf("found=%v, want %v", found, want)
		}
	})
}

func TestCIFailSummary_Output(t *testing.T) {
	requireUnixBash(t)

	t.Run("a_failed_tests_output_is_printed_as_text", func(t *testing.T) {
		lines := []string{
			"    x_test.go:6: about to compare <a> & \"b\"\tafter a tab\n",
			"    x_test.go:7: got 1, want 2 (path C:\\temp\\new)\n",
		}
		ev := append(failingEvents("TestBroken", "decoder", lines), failEv("fail", "", "decoder", nil, nil))
		_, out := runCIFailSummary(t, ev, nil, "")
		want := "== TestBroken (decoder), 4 lines of output ==\n=== RUN   TestBroken\n" +
			"    x_test.go:6: about to compare <a> & \"b\"\tafter a tab\n" +
			"    x_test.go:7: got 1, want 2 (path C:\\temp\\new)\n--- FAIL: TestBroken (0.00s)\n"
		if !strings.Contains(out, want) {
			t.Fatalf("missing expected block:\n%s\nin:\n%s", want, out)
		}
	})

	t.Run("a_long_output_keeps_its_head_and_its_tail", func(t *testing.T) {
		lines := make([]string, 0, 501)
		for i := 0; i < 500; i++ {
			lines = append(lines, fmt.Sprintf("    x_test.go:9: line %d\n", i))
		}
		lines = append(lines, "    x_test.go:11: the end\n")
		ev := append(failingEvents("TestLong", "decoder", lines), failEv("fail", "", "decoder", nil, nil))
		_, out := runCIFailSummary(t, ev, nil, "")
		for _, needle := range []string{
			"== TestLong (decoder), 503 lines of output ==",
			"x_test.go:9: line 58\n... 303 lines not shown ...\n    x_test.go:9: line 362\n",
			"x_test.go:9: line 499\n    x_test.go:11: the end\n--- FAIL: TestLong (0.00s)\n",
		} {
			if !strings.Contains(out, needle) {
				t.Errorf("missing %q", needle)
			}
		}
	})

	t.Run("an_output_exactly_at_the_cut_is_whole", func(t *testing.T) {
		lines := make([]string, 198)
		for i := range lines {
			lines[i] = fmt.Sprintf("    x_test.go:9: line %d\n", i)
		}
		ev := append(failingEvents("TestEdge", "decoder", lines), failEv("fail", "", "decoder", nil, nil))
		_, out := runCIFailSummary(t, ev, nil, "")
		if strings.Contains(out, "not shown") {
			t.Fatalf("unexpected truncation in %s", out)
		}
		parts := strings.Split(out, "== TestEdge (decoder), 200 lines of output ==\n")
		if len(parts) < 2 {
			t.Fatalf("missing header in %s", out)
		}
		body := strings.Split(parts[1], "\n")[:200]
		want := make([]string, 0, 200)
		want = append(want, "=== RUN   TestEdge")
		for i := 0; i < 198; i++ {
			want = append(want, fmt.Sprintf("    x_test.go:9: line %d", i))
		}
		want = append(want, "--- FAIL: TestEdge (0.00s)")
		if !reflect.DeepEqual(body, want) {
			t.Fatalf("body mismatch (len %d vs %d)", len(body), len(want))
		}
	})

	t.Run("a_line_that_would_be_a_workflow_command_is_indented", func(t *testing.T) {
		ev := append(failingEvents("TestPrints", "decoder", []string{"::group::never closed\n", "::error::not ours\n"}),
			failEv("fail", "", "decoder", nil, nil))
		_, out := runCIFailSummary(t, ev, nil, "")
		if !strings.Contains(out, "\n ::group::never closed\n ::error::not ours\n") {
			t.Fatalf("workflow commands not indented:\n%s", out)
		}
		var cmds []string
		for _, l := range strings.Split(out, "\n") {
			if strings.HasPrefix(l, "::") {
				cmds = append(cmds, l)
			}
		}
		want := []string{"::error::--- FAIL: TestPrints (decoder)"}
		if !reflect.DeepEqual(cmds, want) {
			t.Fatalf("workflow cmds = %v, want %v", cmds, want)
		}
	})

	t.Run("a_build_failure_shows_the_compiler_output", func(t *testing.T) {
		ev := []string{
			failBuildEv("build-output", "chat", strPtr(fmt.Sprintf("# %s/chat [%s/chat.test]\n", apidiffMod, apidiffMod))),
			failBuildEv("build-output", "chat", strPtr("chat/x_test.go:6:12: undefined: gone\n")),
			failBuildEv("build-fail", "chat", nil),
			failEv("output", "", "chat", strPtr(fmt.Sprintf("FAIL\t%s/chat [build failed]\n", apidiffMod)), nil),
			failEv("fail", "", "chat", nil, map[string]any{"FailedBuild": fmt.Sprintf("%s/chat [%s/chat.test]", apidiffMod, apidiffMod)}),
		}
		ev = append(ev, passingEvents("TestA", "decoder", nil)...)
		ev = append(ev, failEv("pass", "", "decoder", nil, nil))
		_, out := runCIFailSummary(t, ev, nil, "")
		if !strings.Contains(out, "== FAILED: 0 tests; 1 packages, 1 of them with no failing test ==\nFAIL: package chat (did not build)\n") {
			t.Fatalf("missing build failure header:\n%s", out)
		}
		if !strings.Contains(out, "== BUILD OUTPUT ==\n# github.com/townsendmerino/goinfer/chat [github.com/townsendmerino/goinfer/chat.test]\nchat/x_test.go:6:12: undefined: gone\n") {
			t.Fatalf("missing compiler output:\n%s", out)
		}
	})
}

func TestCIFailSummary_PanicsAndTimeouts(t *testing.T) {
	requireUnixBash(t)

	t.Run("a_timeout_names_the_tests_that_were_running_and_shows_the_panic", func(t *testing.T) {
		dump := []string{
			"panic: test timed out after 30m0s\n", "\trunning tests:\n",
			"\t\tTestHangs (29m59s)\n", "\t\tTestAlso/sub (12s)\n", "\n", "goroutine 65 [running]:\n",
		}
		for i := 0; i < 400; i++ {
			dump = append(dump, fmt.Sprintf("frame %d\n", i))
		}
		ev := passingEvents("TestFine", "serveapp", nil)
		ev = append(ev, failEv("run", "TestHangs", "serveapp", nil, nil))
		for _, l := range dump {
			ev = append(ev, failEv("output", "TestHangs", "serveapp", strPtr(l), nil))
		}
		ev = append(ev,
			failEv("output", "", "serveapp", strPtr(fmt.Sprintf("FAIL\t%s/serveapp\t1800.1s\n", apidiffMod)), nil),
			failEv("fail", "", "serveapp", nil, nil),
		)
		_, out := runCIFailSummary(t, ev, nil, "")
		lines := strings.Split(out, "\n")
		want := []string{
			"== FAILED: 0 tests; 1 packages, 1 of them with no failing test ==",
			"--- FAIL: TestHangs (serveapp) was running when the package timed out",
			"--- FAIL: TestAlso/sub (serveapp) was running when the package timed out",
			"FAIL: package serveapp (timed out)",
		}
		if len(lines) < 4 || !reflect.DeepEqual(lines[:4], want) {
			t.Fatalf("first 4 lines = %v, want %v", lines[:min(len(lines), 4)], want)
		}
		if !strings.Contains(out, "== package serveapp: its last panic outside a failed test, the first 50 lines ==\npanic: test timed out after 30m0s\n\trunning tests:\n") {
			t.Fatalf("missing panic section")
		}
		if !strings.Contains(out, "frame 43\n") || strings.Contains(out, "frame 44\n") {
			t.Fatalf("frame cutoff wrong")
		}
	})

	t.Run("a_package_that_exits_outside_a_test_shows_how_its_output_ended", func(t *testing.T) {
		var ev []string
		for i := 0; i < 100; i++ {
			ev = append(ev, failEv("output", "", "cmd/gate", strPtr(fmt.Sprintf("line %d\n", i)), nil))
		}
		ev = append(ev,
			failEv("output", "", "cmd/gate", strPtr("exit status 3\n"), nil),
			failEv("fail", "", "cmd/gate", nil, nil),
		)
		_, out := runCIFailSummary(t, ev, nil, "")
		if !strings.Contains(out, "FAIL: package cmd/gate (no failing test: a panic or an exit outside a test)") {
			t.Fatalf("missing exit header:\n%s", out)
		}
		if !strings.Contains(out, "== package cmd/gate: the last 60 of 101 lines of output ==\nline 41\n") {
			t.Fatalf("missing tail header:\n%s", out)
		}
		if !strings.HasSuffix(strings.TrimRight(out, " \t\r\n"), "line 99\nexit status 3") {
			t.Fatalf("unexpected tail:\n%s", out)
		}
	})

	t.Run("only_the_last_panic_of_a_package_is_kept", func(t *testing.T) {
		ev := []string{failEv("output", "", "chat", strPtr("panic: an expected one, recovered by a subprocess\n"), nil)}
		for i := 0; i < 70; i++ {
			ev = append(ev, failEv("output", "", "chat", strPtr(fmt.Sprintf("between %d\n", i)), nil))
		}
		ev = append(ev,
			failEv("output", "", "chat", strPtr("fatal error: unexpected signal\n"), nil),
			failEv("output", "", "chat", strPtr("[signal SIGSEGV]\n"), nil),
			failEv("fail", "", "chat", nil, nil),
		)
		_, out := runCIFailSummary(t, ev, nil, "")
		if !strings.Contains(out, "== package chat: its last panic outside a failed test, the first 2 lines ==\nfatal error: unexpected signal\n[signal SIGSEGV]") {
			t.Fatalf("missing last panic:\n%s", out)
		}
		if strings.Contains(out, "between 3\n") {
			t.Fatalf("earlier panic leaked into output")
		}
	})

	t.Run("a_package_with_a_failed_test_and_a_timeout_shows_both", func(t *testing.T) {
		hang := []string{"panic: test timed out after 30m0s\n", "\trunning tests:\n", "\t\tTestHangs (29m)\n", "\n", "goroutine 65 [running]:\n"}
		ev := failingEvents("TestBroken", "serveapp", nil)
		ev = append(ev, failEv("run", "TestHangs", "serveapp", nil, nil))
		for _, l := range hang {
			ev = append(ev, failEv("output", "TestHangs", "serveapp", strPtr(l), nil))
		}
		ev = append(ev, failEv("fail", "", "serveapp", nil, nil))
		_, out := runCIFailSummary(t, ev, nil, "")
		lines := strings.Split(out, "\n")
		want := []string{
			"== FAILED: 1 tests; 1 packages, 0 of them with no failing test ==",
			"--- FAIL: TestBroken (serveapp)",
			"--- FAIL: TestHangs (serveapp) was running when the package timed out",
			"FAIL: package serveapp (timed out)",
		}
		if len(lines) < 4 || !reflect.DeepEqual(lines[:4], want) {
			t.Fatalf("first 4 lines = %v, want %v", lines[:min(len(lines), 4)], want)
		}
		if !strings.Contains(out, "== TestBroken (serveapp), 3 lines of output ==") ||
			!strings.Contains(out, "== package serveapp: its last panic outside a failed test, the first 5 lines ==\npanic: test timed out after 30m0s\n") {
			t.Fatalf("missing combined sections:\n%s", out)
		}
	})

	t.Run("a_failed_tests_own_panic_is_printed_once_in_its_output", func(t *testing.T) {
		lines := []string{"--- FAIL: TestPanics (0.00s)\n", "panic: assignment to entry in nil map [recovered, repanicked]\n", "\n", "goroutine 19 [running]:\n"}
		ev := []string{failEv("run", "TestPanics", "chat", nil, nil)}
		for _, l := range lines {
			ev = append(ev, failEv("output", "TestPanics", "chat", strPtr(l), nil))
		}
		ev = append(ev,
			failEv("fail", "TestPanics", "chat", nil, nil),
			failEv("output", "", "chat", strPtr(fmt.Sprintf("FAIL\t%s/chat\t0.5s\n", apidiffMod)), nil),
			failEv("fail", "", "chat", nil, nil),
		)
		_, out := runCIFailSummary(t, ev, nil, "")
		if strings.Count(out, "panic: assignment to entry in nil map") != 1 || strings.Contains(out, "its last panic") {
			t.Fatalf("panic printed wrong number of times:\n%s", out)
		}
	})
}

func TestCIFailSummary_StepAndLanes(t *testing.T) {
	t.Run("every_lane_that_counts_its_tests_in_bash_also_summarises_its_failures", func(t *testing.T) {
		raw, err := os.ReadFile(filepath.Join(repoRootForBatch8(t), ".github", "workflows", "ci.yml"))
		if err != nil {
			t.Fatal(err)
		}
		ci := string(raw)
		failCount := strings.Count(ci, "bash scripts/ci_fail_summary.sh test.json")
		skipCount := strings.Count(ci, "bash scripts/ci_skip_count.sh test.json")
		if failCount != skipCount || failCount < 4 {
			t.Fatalf("failCount=%d skipCount=%d (want equal and >=4)", failCount, skipCount)
		}
	})

	requireUnixBash(t)

	t.Run("the_step_summary_gets_the_names_and_not_the_output", func(t *testing.T) {
		summary := filepath.Join(t.TempDir(), "summary.md")
		ev := append(failingEvents("TestBroken", "decoder", nil), failEv("fail", "", "decoder", nil, nil))
		_, out := runCIFailSummary(t, ev, map[string]string{
			"GITHUB_STEP_SUMMARY": summary,
			"GITHUB_JOB":          "root-windows",
		}, "")
		gotSummary, err := os.ReadFile(summary)
		if err != nil {
			t.Fatal(err)
		}
		wantSummary := "```\n== FAILED: 1 tests; 1 packages, 0 of them with no failing test ==\n--- FAIL: TestBroken (decoder)\n```\n"
		if string(gotSummary) != wantSummary {
			t.Fatalf("summary = %q, want %q", string(gotSummary), wantSummary)
		}
		if !strings.Contains(out, "::error title=root-windows::--- FAIL: TestBroken (decoder)") {
			t.Fatalf("missing job-titled annotation:\n%s", out)
		}
	})

	t.Run("only_the_first_ten_failed_tests_are_annotations", func(t *testing.T) {
		var ev []string
		for i := 0; i < 25; i++ {
			ev = append(ev, failingEvents(fmt.Sprintf("TestN%d", i), "decoder", nil)...)
		}
		ev = append(ev, failEv("fail", "", "decoder", nil, nil))
		_, out := runCIFailSummary(t, ev, nil, "")
		errAnn, failLines := 0, 0
		for _, l := range strings.Split(out, "\n") {
			if strings.HasPrefix(l, "::error") {
				errAnn++
			}
			if strings.HasPrefix(l, "--- FAIL: TestN") && strings.HasSuffix(l, "(decoder)") {
				failLines++
			}
		}
		if errAnn != 10 || failLines != 25 {
			t.Fatalf("annotations=%d failLines=%d, want 10 and 25", errAnn, failLines)
		}
	})

	t.Run("it_never_fails_the_step", func(t *testing.T) {
		rc, out := runCIFailSummary(t, nil, nil, "/no/such/test.json")
		if rc != 0 || out != "ci_fail_summary: cannot read /no/such/test.json\n" {
			t.Fatalf("missing file: got (%d, %q)", rc, out)
		}
		rc, out = runCIFailSummary(t, []string{"not json", `{"Action":"fail"}`, `{"Action":"fail","Package":""}`, "\x00\x01"}, nil, "")
		if rc != 0 {
			t.Fatalf("garbage input: rc=%d out=%q", rc, out)
		}
	})

	t.Run("without_awk_the_raw_fail_events_are_printed", func(t *testing.T) {
		d := t.TempDir()
		for _, tool := range []string{"bash", "grep", "head"} {
			p, err := exec.LookPath(tool)
			if err != nil {
				t.Skipf("%s not on PATH", tool)
			}
			if err := os.Symlink(p, filepath.Join(d, tool)); err != nil {
				t.Fatal(err)
			}
		}
		ev := append(failingEvents("TestBroken", "decoder", nil), failEv("fail", "", "decoder", nil, nil))
		rc, out := runCIFailSummary(t, ev, map[string]string{"PATH": d}, "")
		if rc != 0 {
			t.Fatalf("rc=%d out=%s", rc, out)
		}
		if !strings.Contains(out, "ci_fail_summary: no awk on PATH; the raw fail and build events follow") ||
			!strings.Contains(out, `"Action":"fail","Package":"github.com/townsendmerino/goinfer/decoder","Test":"TestBroken"`) {
			t.Fatalf("unexpected fallback output:\n%s", out)
		}
	})

	t.Run("every_awk_on_this_machine_prints_the_same", func(t *testing.T) {
		ev := failingEvents(`TestT/quote"d`, "decoder", []string{"    x_test.go:6: <a> & \"b\"\tc:\\d\n"})
		ev = append(ev, failEv("fail", "", "decoder", nil, nil))
		for _, l := range []string{"panic: test timed out after 3s\n", "\trunning tests:\n", "\t\tTestHangs (3s)\n"} {
			ev = append(ev, failEv("output", "TestHangs", "serveapp", strPtr(l), nil))
		}
		ev = append(ev,
			failEv("fail", "", "serveapp", nil, nil),
			failBuildEv("build-output", "chat", strPtr("chat/x.go:1:1: bad\n")),
			failBuildEv("build-fail", "chat", nil),
			failEv("fail", "", "chat", nil, map[string]any{"FailedBuild": "x"}),
		)
		wantRC, wantOut := runCIFailSummary(t, ev, nil, "")
		if !strings.Contains(wantOut, `--- FAIL: TestT/quote"d (decoder)`) {
			t.Fatalf("unexpected base output:\n%s", wantOut)
		}
		for _, name := range []string{"gawk", "mawk", "original-awk", "busybox"} {
			exe, err := exec.LookPath(name)
			if err != nil {
				continue
			}
			d := t.TempDir()
			extra := ""
			if name == "busybox" {
				extra = "awk "
			}
			wrapper := fmt.Sprintf("#!/bin/sh\nexec %q %s\"$@\"\n", exe, extra)
			if err := os.WriteFile(filepath.Join(d, "awk"), []byte(wrapper), 0o755); err != nil {
				t.Fatal(err)
			}
			gotRC, gotOut := runCIFailSummary(t, ev, map[string]string{"PATH": d + string(os.PathListSeparator) + os.Getenv("PATH")}, "")
			if gotRC != wantRC || gotOut != wantOut {
				t.Fatalf("%s diverged from default awk:\ngot (%d):\n%s\nwant (%d):\n%s", name, gotRC, gotOut, wantRC, wantOut)
			}
		}
	})
}

// ============================================================================
// Metal device suite LaunchAgent plist & script (was scripts/test_metal_device_suite.py)
// ============================================================================

func parseXMLPlistDict(t *testing.T, path string) map[string]any {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	dec := xml.NewDecoder(bytes.NewReader(raw))
	for {
		tok, err := dec.Token()
		if err != nil {
			t.Fatalf("plist %s: %v", path, err)
		}
		if se, ok := tok.(xml.StartElement); ok && se.Name.Local == "dict" {
			v, err := decodePlistDict(dec)
			if err != nil {
				t.Fatalf("plist %s: %v", path, err)
			}
			return v
		}
	}
}

func decodePlistValue(dec *xml.Decoder, start xml.StartElement) (any, error) {
	switch start.Name.Local {
	case "string":
		var s string
		return s, dec.DecodeElement(&s, &start)
	case "integer":
		var s string
		if err := dec.DecodeElement(&s, &start); err != nil {
			return nil, err
		}
		return strconv.Atoi(strings.TrimSpace(s))
	case "true":
		return true, dec.Skip()
	case "false":
		return false, dec.Skip()
	case "dict":
		return decodePlistDict(dec)
	case "array":
		var out []any
		for {
			tok, err := dec.Token()
			if err != nil {
				return nil, err
			}
			switch el := tok.(type) {
			case xml.StartElement:
				v, err := decodePlistValue(dec, el)
				if err != nil {
					return nil, err
				}
				out = append(out, v)
			case xml.EndElement:
				return out, nil
			}
		}
	default:
		return nil, fmt.Errorf("unsupported plist tag <%s>", start.Name.Local)
	}
}

func decodePlistDict(dec *xml.Decoder) (map[string]any, error) {
	out := make(map[string]any)
	var key string
	haveKey := false
	for {
		tok, err := dec.Token()
		if err != nil {
			if err == io.EOF {
				return out, nil
			}
			return nil, err
		}
		switch el := tok.(type) {
		case xml.StartElement:
			if el.Name.Local == "key" {
				if err := dec.DecodeElement(&key, &el); err != nil {
					return nil, err
				}
				haveKey = true
			} else {
				if !haveKey {
					return nil, fmt.Errorf("value <%s> without key", el.Name.Local)
				}
				v, err := decodePlistValue(dec, el)
				if err != nil {
					return nil, err
				}
				out[key] = v
				haveKey = false
			}
		case xml.EndElement:
			return out, nil
		}
	}
}

func TestMetalDeviceSuite(t *testing.T) {
	root := repoRootForBatch8(t)
	dir := filepath.Join(root, "docs", "measurements", "metal-device-suite-2026-11-17")
	plistPath := filepath.Join(dir, "com.goinfer.metal-device-suite.plist")
	scriptPath := filepath.Join(dir, "run-metal-device-suite.sh")

	plistCmd := func(t *testing.T, p map[string]any) string {
		t.Helper()
		args, ok := p["ProgramArguments"].([]any)
		if !ok || len(args) == 0 {
			t.Fatalf("missing ProgramArguments: %v", p["ProgramArguments"])
		}
		cmd, ok := args[len(args)-1].(string)
		if !ok {
			t.Fatalf("last ProgramArguments element not string: %T", args[len(args)-1])
		}
		return cmd
	}

	t.Run("plistRunsTheScriptAtADailyHourAndDoesNotRunAtLoad", func(t *testing.T) {
		p := parseXMLPlistDict(t, plistPath)
		if p["Label"] != "com.goinfer.metal-device-suite" {
			t.Fatalf("Label = %v", p["Label"])
		}
		cmd := plistCmd(t, p)
		if !strings.Contains(cmd, "docs/measurements/metal-device-suite-2026-11-17/run-metal-device-suite.sh") {
			t.Fatalf("cmd missing script path: %s", cmd)
		}
		if _, err := os.Stat(scriptPath); err != nil {
			t.Fatalf("script missing: %v", err)
		}
		cal, ok := p["StartCalendarInterval"].(map[string]any)
		if !ok || len(cal) != 2 || cal["Hour"] == nil || cal["Minute"] == nil {
			t.Fatalf("StartCalendarInterval = %v", p["StartCalendarInterval"])
		}
		if runAtLoad, ok := p["RunAtLoad"].(bool); !ok || runAtLoad {
			t.Fatalf("RunAtLoad = %v, want false", p["RunAtLoad"])
		}
	})

	t.Run("theCheckoutThePlistCdsToIsTheOneTheReadmeTellsTheOwnerToHold", func(t *testing.T) {
		p := parseXMLPlistDict(t, plistPath)
		cmd := plistCmd(t, p)
		m := regexp.MustCompile(`cd "\$HOME/([^"]+)"`).FindStringSubmatch(cmd)
		if m == nil {
			t.Fatalf("no cd \"$HOME/...\" in %s", cmd)
		}
		readme, err := os.ReadFile(filepath.Join(dir, "README.md"))
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(string(readme), "`~/"+m[1]+"`") {
			t.Fatalf("README.md missing `~/%s`", m[1])
		}
		if strings.Contains(cmd, "mycode") {
			t.Fatalf("cmd still references mycode: %s", cmd)
		}
	})

	t.Run("aFailedCdOrStartIsLoggedNotSentToDevNull", func(t *testing.T) {
		p := parseXMLPlistDict(t, plistPath)
		cmd := plistCmd(t, p)
		logIdx := strings.Index(cmd, "goinfer-logs/metal-device-suite-launchd.log")
		cdIdx := strings.Index(cmd, "cd ")
		if logIdx < 0 || cdIdx < 0 || logIdx >= cdIdx {
			t.Fatalf("log redirect must precede cd in %s", cmd)
		}
		if !strings.Contains(cmd, "2>&1") {
			t.Fatalf("missing 2>&1 in %s", cmd)
		}
	})

	t.Run("theScriptHoldsTheTimingLockAndOnlyMainFilesIssues", func(t *testing.T) {
		raw, err := os.ReadFile(scriptPath)
		if err != nil {
			t.Fatal(err)
		}
		s := string(raw)
		if !strings.Contains(s, "timing_lock.py") {
			t.Fatalf("script missing timing_lock.py")
		}
		if !strings.Contains(s, `[ "$REV" = "origin/main" ]`) {
			t.Fatalf("script missing origin/main guard")
		}
	})

	t.Run("theScriptParses", func(t *testing.T) {
		requireUnixBash(t)
		if out, err := exec.Command("bash", "-n", scriptPath).CombinedOutput(); err != nil {
			t.Fatalf("bash -n failed: %v\n%s", err, string(out))
		}
	})

	t.Run("theScriptRefusesOffMacBeforeTouchingTheRepo", func(t *testing.T) {
		requireUnixBash(t)
		if runtime.GOOS == "darwin" {
			t.Skip("the refusal is for non-macOS boxes")
		}
		cmd := exec.Command("bash", scriptPath)
		cmd.Env = append(os.Environ(), "HOME=/nonexistent")
		out, err := cmd.CombinedOutput()
		rc := 0
		if err != nil {
			if ee, ok := err.(*exec.ExitError); ok {
				rc = ee.ExitCode()
			} else {
				t.Fatalf("run script: %v", err)
			}
		}
		if rc != 2 || !strings.Contains(string(out), "not macOS") {
			t.Fatalf("got rc=%d out=%q, want rc=2 with 'not macOS'", rc, string(out))
		}
	})
}
