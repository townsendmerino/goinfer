package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	touchedNamingCap      = 150
	touchedNestedEnv      = "TOUCHED_NESTED"
	touchedExcludedErr    = "build constraints exclude all Go files"
	touchedNoTestsMarker  = "[no tests to run]"
	touchedScriptTimeoutS = 900 * time.Second
)

var (
	touchedSlow = map[string]bool{
		"decoder":                   true,
		"internal/runtime/sampling": true,
		"backend/cuda":              true,
		"internal/app/serveapp":     true,
	}
	touchedTags = map[string]string{
		"backend/cuda":   "cuda goinfer_testhooks",
		"backend/webgpu": "gpu goinfer_testhooks",
		"":               "goinfer_testhooks",
	}
	touchedPkgTags = map[string]string{
		"internal/guard/qualityscan": "quality_scan",
	}
	// touchedPinnedTests names fast guard/oracle tests in slow packages that are always
	// included whenever that package is selected for testing, so touchedNamingCap never
	// drops them.
	touchedPinnedTests = map[string][]string{
		"decoder": {
			"TestAdmit_table",
			"TestCapabilityMatrix",
			"TestGatedGELUErf_sparkNamesIt",
			"TestHardwareMatrix_fresh",
			"TestMetalDecodeScratch_fromTheDeclarations",
			"TestMetalTable_noOverclaim",
			"TestParityManifest_fresh",
			"TestSupportTable_fresh",
		},
	}
	touchedVetWhole = map[string][]string{
		"": {"goinfer_testhooks", "realckpt goinfer_testhooks"},
	}
	touchedLocalOnly      = map[string]string{}
	touchedTestDeclRe     = regexp.MustCompile(`(?m)^func (Test\w+)\(`)
	touchedRootModRe      = regexp.MustCompile(`(?m)^module\s+(\S+)`)
	touchedTestScriptRe   = regexp.MustCompile(`^test_\w+\.py$`)
	touchedTestScriptPath = regexp.MustCompile(`^scripts/test_\w+\.py$`)
	touchedPyRanRe        = regexp.MustCompile(`(?m)^Ran (\d+) tests?\b`)
	touchedPySkipRe       = regexp.MustCompile(`\bskipped=(\d+)`)
	touchedGoWorkUseRe    = regexp.MustCompile(`(?m)^\s*(\.[^\s)]*)\s*$`)
	touchedFirstFuncRe    = regexp.MustCompile(`(?m)^func `)
	touchedDeclSplitRe    = regexp.MustCompile(`(?m)^(?:func|type|var|const)\b`)
	touchedGroupedDeclRe  = regexp.MustCompile(`^(type|var|const)\s*\(\n`)
	touchedSingleDeclRe   = regexp.MustCompile(`^func\s+(?:\([^)]*\)\s*)?(\w+)|^(?:type|var|const)\s+(\w+)`)
	touchedSpecNameRe     = regexp.MustCompile(`^\t(\w+(?:\s*,\s*\w+)*)`)
	touchedZZTestRe       = regexp.MustCompile(`^zz_\w+_test\.go$`)
	touchedWordRe         = regexp.MustCompile(`\w+`)
)

type touchedLintStep struct {
	match func(string) bool
	name  string
	argv  []string
}

var touchedLintSteps = []touchedLintStep{
	{
		match: func(p string) bool { return strings.HasPrefix(p, "changelog.d/") },
		name:  "changelog fragments",
		argv:  []string{"go", "run", "./cmd/repotool", "changelog", "render"},
	},
	{
		match: func(p string) bool {
			if p == "testdata/comment_trackers.ratchet" {
				return true
			}
			return strings.HasSuffix(p, ".go") && !strings.HasSuffix(p, "_test.go") && !strings.Contains(p, "testdata/")
		},
		name: "comment census",
		argv: []string{"go", "run", "./cmd/repotool", "comment-census", "tree"},
	},
}

type touchedCtx struct {
	root   string
	scans  []tsScan
	out    io.Writer
	errOut io.Writer
	ran    []string
}

func touchedVerdict(word, msg string) string {
	return fmt.Sprintf("VERDICT: %s — touched: %s", word, msg)
}

func touchedSummary(bad int, ran, skips []string) (head, line string, rc int) {
	skipped := ""
	if len(skips) > 0 {
		skipped = "; did not run: " + strings.Join(skips, ", ")
	}
	if bad > 0 {
		return "touched: RED (CI runs the rest on push)",
			touchedVerdict("FAIL", fmt.Sprintf("%d of %d checks failed%s", bad, len(ran), skipped)), 1
	}
	nonGofmt := false
	for _, n := range ran {
		if !strings.HasPrefix(n, "gofmt") {
			nonGofmt = true
			break
		}
	}
	if !nonGofmt {
		return "touched: NOTHING JUDGED (every build, vet and test was skipped)",
			touchedVerdict("INCONCLUSIVE", fmt.Sprintf("no build, vet or test ran%s", skipped)), 2
	}
	return "touched: green (CI runs the rest on push)",
		touchedVerdict("PASS", fmt.Sprintf("%d checks passed (CI runs the rest on push)%s", len(ran), skipped)), 0
}

func touchedExec(dir string, env []string, timeout time.Duration, name string, args ...string) (string, string, int, bool) {
	ctx := context.Background()
	var cancel context.CancelFunc
	if timeout > 0 {
		ctx, cancel = context.WithTimeout(ctx, timeout)
		defer cancel()
	}
	cmd := exec.CommandContext(ctx, name, args...)
	cmd.Dir = dir
	if env != nil {
		cmd.Env = env
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	if timeout > 0 && ctx.Err() == context.DeadlineExceeded {
		return stdout.String(), stderr.String(), 1, true
	}
	if err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			return stdout.String(), stderr.String(), ee.ExitCode(), false
		}
		return stdout.String(), err.Error() + "\n" + stderr.String(), 1, false
	}
	return stdout.String(), stderr.String(), 0, false
}

func (c *touchedCtx) read(rel string) string {
	b, _ := os.ReadFile(filepath.Join(c.root, filepath.FromSlash(rel)))
	return string(b)
}

func (c *touchedCtx) step(name string, fn func() (bool, string)) bool {
	c.ran = append(c.ran, name)
	t0 := time.Now()
	ok, out := fn()
	tag := "ok  "
	if !ok {
		tag = "FAIL"
	}
	fmt.Fprintf(c.out, "  %s %s (%.1fs)\n", tag, name, time.Since(t0).Seconds())
	if !ok {
		lines := strings.Split(strings.TrimSpace(out), "\n")
		start := max(0, len(lines)-25)
		for _, l := range lines[start:] {
			fmt.Fprintf(c.out, "      %s\n", l)
		}
	}
	return ok
}

func (c *touchedCtx) testStep(name string, fn func() (bool, string), skips *[]string) bool {
	t0 := time.Now()
	ok, out := fn()
	if ok && strings.Contains(out, touchedNoTestsMarker) {
		fmt.Fprintf(c.out, "  skip %s: no selected test is built for this target (%.1fs)\n", name, time.Since(t0).Seconds())
		*skips = append(*skips, name+" (no selected test built)")
		return false
	}
	c.ran = append(c.ran, name)
	tag := "ok  "
	if !ok {
		tag = "FAIL"
	}
	fmt.Fprintf(c.out, "  %s %s (%.1fs)\n", tag, name, time.Since(t0).Seconds())
	if !ok {
		lines := strings.Split(strings.TrimSpace(out), "\n")
		start := max(0, len(lines)-25)
		for _, l := range lines[start:] {
			fmt.Fprintf(c.out, "      %s\n", l)
		}
	}
	return !ok
}

func (c *touchedCtx) scriptStep(name string, argv []string, skips *[]string) bool {
	t0 := time.Now()
	var cmdName string
	var cmdArgs []string
	if len(argv) > 0 && argv[0] == "go" {
		cmdName = argv[0]
		cmdArgs = argv[1:]
	} else {
		cmdName = "python3"
		if _, err := exec.LookPath(cmdName); err != nil {
			cmdName = "python"
		}
		cmdArgs = append([]string{"-B"}, argv...)
	}
	env := append(os.Environ(), touchedNestedEnv+"=1")
	stdout, stderr, rc, timedOut := touchedExec(c.root, env, touchedScriptTimeoutS, cmdName, cmdArgs...)
	ok := rc == 0 && !timedOut
	out := stdout + stderr
	if timedOut {
		out = fmt.Sprintf("timed out after %.0f s", touchedScriptTimeoutS.Seconds())
	}
	ranCnt := 0
	for _, m := range touchedPyRanRe.FindAllStringSubmatch(out, -1) {
		n, _ := strconv.Atoi(m[1])
		ranCnt += n
	}
	skipCnt := 0
	for _, m := range touchedPySkipRe.FindAllStringSubmatch(out, -1) {
		n, _ := strconv.Atoi(m[1])
		skipCnt += n
	}
	if ok && ranCnt > 0 && skipCnt >= ranCnt {
		fmt.Fprintf(c.out, "  skip %s: each of its %d test(s) was skipped here (%.1fs)\n", name, ranCnt, time.Since(t0).Seconds())
		*skips = append(*skips, name+" (every test skipped)")
		return false
	}
	c.ran = append(c.ran, name)
	counts := ""
	if ranCnt > 0 {
		plural := "s"
		if ranCnt == 1 {
			plural = ""
		}
		counts = fmt.Sprintf(": %d test%s", ranCnt, plural)
		if skipCnt > 0 {
			counts += fmt.Sprintf(", %d skipped", skipCnt)
		}
	}
	tag := "ok  "
	if !ok {
		tag = "FAIL"
	}
	fmt.Fprintf(c.out, "  %s %s%s (%.1fs)\n", tag, name, counts, time.Since(t0).Seconds())
	if !ok {
		lines := strings.Split(strings.TrimSpace(out), "\n")
		start := max(0, len(lines)-25)
		for _, l := range lines[start:] {
			fmt.Fprintf(c.out, "      %s\n", l)
		}
	}
	return !ok
}

func touchedNamesFile(text, base string) bool {
	idx := 0
	for {
		pos := strings.Index(text[idx:], base)
		if pos < 0 {
			return false
		}
		start := idx + pos
		end := start + len(base)
		leftOK := start == 0 || !(tdIsIdentOrHyphen(text[start-1]) || text[start-1] == '.')
		rightOK := end == len(text) || !tdIsIdentOrHyphen(text[end])
		if leftOK && rightOK {
			return true
		}
		idx = start + 1
	}
}

func touchedImportsModule(text, mod string) bool {
	m := regexp.QuoteMeta(mod)
	re := regexp.MustCompile(`(?m)^\s*(?:from\s+` + m + `\b|import\s+(?:[\w.]+(?:\s+as\s+\w+)?\s*,\s*)*` + m + `\b)`)
	return re.MatchString(text)
}

func (c *touchedCtx) workflowTests() []string {
	flowsDir := filepath.Join(c.root, ".github", "workflows")
	scriptsDir := filepath.Join(c.root, "scripts")
	if !isDir(flowsDir) || !isDir(scriptsDir) {
		return nil
	}
	flowEnts, _ := os.ReadDir(flowsDir)
	var flowText strings.Builder
	for _, e := range flowEnts {
		if strings.HasSuffix(e.Name(), ".yml") || strings.HasSuffix(e.Name(), ".yaml") {
			flowText.WriteString(c.read(path.Join(".github/workflows", e.Name())))
			flowText.WriteByte('\n')
		}
	}
	allFlows := flowText.String()
	scriptEnts, _ := os.ReadDir(scriptsDir)
	var out []string
	for _, e := range scriptEnts {
		if touchedTestScriptRe.MatchString(e.Name()) && touchedNamesFile(allFlows, e.Name()) {
			out = append(out, "scripts/"+e.Name())
		}
	}
	sort.Strings(out)
	return out
}

func (c *touchedCtx) scriptTests(changed map[string]bool) map[string]string {
	var triggers []string
	for p := range changed {
		if strings.HasPrefix(p, "scripts/") || strings.HasPrefix(p, ".github/workflows/") {
			triggers = append(triggers, p)
		}
	}
	if len(triggers) == 0 {
		return map[string]string{}
	}
	sort.Strings(triggers)
	candSet := make(map[string]bool)
	for _, t := range c.workflowTests() {
		candSet[t] = true
	}
	for t := range touchedLocalOnly {
		if _, err := os.Stat(filepath.Join(c.root, filepath.FromSlash(t))); err == nil {
			candSet[t] = true
		}
	}
	out := make(map[string]string)
	for _, test := range sortedKeys(candSet) {
		if changed[test] {
			out[test] = test
			continue
		}
		text := c.read(test)
		for _, p := range triggers {
			base := path.Base(p)
			if touchedNamesFile(text, base) || (strings.HasPrefix(p, "scripts/") && strings.HasSuffix(base, ".py") && touchedImportsModule(text, strings.TrimSuffix(base, ".py"))) {
				out[test] = p
				break
			}
		}
	}
	return out
}

func (c *touchedCtx) testsNoWorkflowRuns(changed map[string]bool) []string {
	run := make(map[string]bool)
	for _, t := range c.workflowTests() {
		run[t] = true
	}
	for t := range touchedLocalOnly {
		run[t] = true
	}
	var out []string
	for p := range changed {
		if touchedTestScriptPath.MatchString(p) && !run[p] {
			if _, err := os.Stat(filepath.Join(c.root, filepath.FromSlash(p))); err == nil {
				out = append(out, p)
			}
		}
	}
	sort.Strings(out)
	return out
}

// zipOnly reports whether the file f lies under docs/ or a testdata directory whose go.mod keeps it out of the module
// zip. No module can list a package there, so such a .go file gets gofmt and nothing else.
func (c *touchedCtx) zipOnly(f string) bool {
	for d := path.Dir(f); d != "." && d != "/"; d = path.Dir(d) {
		if d == "docs" || path.Base(d) == "testdata" {
			if _, err := os.Stat(filepath.Join(c.root, filepath.FromSlash(d), "go.mod")); err == nil {
				return true
			}
		}
	}
	return false
}

func (c *touchedCtx) moduleOf(d string) string {
	for d != "" && d != "." {
		if _, err := os.Stat(filepath.Join(c.root, filepath.FromSlash(d), "go.mod")); err == nil {
			return d
		}
		next := path.Dir(d)
		if next == d || next == "." {
			break
		}
		d = next
	}
	return ""
}

func (c *touchedCtx) workspaceModules() map[string]bool {
	gw, _, _, _ := touchedExec(c.root, nil, 0, "go", "env", "GOWORK")
	gw = strings.TrimSpace(gw)
	if gw == "" || gw == "off" {
		return nil
	}
	raw, err := os.ReadFile(gw)
	if err != nil {
		return nil
	}
	out := make(map[string]bool)
	gwDir := filepath.Dir(gw)
	for _, m := range touchedGoWorkUseRe.FindAllStringSubmatch(string(raw), -1) {
		joined := filepath.Clean(filepath.Join(gwDir, m[1]))
		rel, err := filepath.Rel(c.root, joined)
		if err != nil {
			continue
		}
		rel = filepath.ToSlash(rel)
		if rel == "." {
			rel = ""
		}
		out[rel] = true
	}
	return out
}

func (c *touchedCtx) testNames(rel string) map[string]bool {
	out := make(map[string]bool)
	for _, m := range touchedTestDeclRe.FindAllStringSubmatch(c.read(rel), -1) {
		out[m[1]] = true
	}
	return out
}

func (c *touchedCtx) rootModule() string {
	m := touchedRootModRe.FindStringSubmatch(c.read("go.mod"))
	if m == nil {
		return ""
	}
	return m[1]
}

func (c *touchedCtx) importedDirs(d string) map[string]bool {
	rootMod := c.rootModule()
	if rootMod == "" {
		return map[string]bool{}
	}
	impRe := regexp.MustCompile(`"` + regexp.QuoteMeta(rootMod) + `/([^"]+)"`)
	entries, _ := os.ReadDir(filepath.Join(c.root, filepath.FromSlash(d)))
	out := make(map[string]bool)
	for _, e := range entries {
		if !strings.HasSuffix(e.Name(), ".go") {
			continue
		}
		txt := c.read(path.Join(d, e.Name()))
		head := txt
		if loc := touchedFirstFuncRe.FindStringIndex(txt); loc != nil {
			head = txt[:loc[0]]
		}
		for _, m := range impRe.FindAllStringSubmatch(head, -1) {
			out[m[1]] = true
		}
	}
	return out
}

func (c *touchedCtx) leftBehind(goFiles []string) map[string]map[string]bool {
	out := make(map[string]map[string]bool)
	var moved []string
	for _, f := range goFiles {
		dir := path.Dir(f)
		if dir == "." {
			dir = ""
		}
		if !strings.HasSuffix(f, "_test.go") && !touchedSlow[dir] {
			moved = append(moved, f)
		}
	}
	if len(moved) == 0 {
		return out
	}
	for _, slow := range sortedKeys(touchedSlow) {
		if !isDir(filepath.Join(c.root, filepath.FromSlash(slow))) {
			continue
		}
		slowMod := c.moduleOf(slow)
		var mine []string
		for _, f := range moved {
			dir := path.Dir(f)
			if dir == "." {
				dir = ""
			}
			tf := path.Join(slow, strings.TrimSuffix(path.Base(f), ".go")+"_test.go")
			if c.moduleOf(dir) == slowMod {
				if _, err := os.Stat(filepath.Join(c.root, filepath.FromSlash(tf))); err == nil {
					mine = append(mine, f)
				}
			}
		}
		if len(mine) == 0 {
			continue
		}
		deps := c.importedDirs(slow)
		for _, f := range mine {
			dir := path.Dir(f)
			if dir == "." {
				dir = ""
			}
			if deps[dir] {
				tf := path.Join(slow, strings.TrimSuffix(path.Base(f), ".go")+"_test.go")
				if out[slow] == nil {
					out[slow] = make(map[string]bool)
				}
				for n := range c.testNames(tf) {
					out[slow][n] = true
				}
			}
		}
	}
	return out
}

func touchedGoImports(text, rootMod string) map[string]string {
	head := text
	if loc := touchedDeclSplitRe.FindStringIndex(text); loc != nil {
		head = text[:loc[0]]
	}
	re := regexp.MustCompile(`(?m)^\s*(?:import\s+)?(\w+\s+)?"` + regexp.QuoteMeta(rootMod) + `/([^"]+)"`)
	out := make(map[string]string)
	for _, m := range re.FindAllStringSubmatch(head, -1) {
		alias := strings.TrimSpace(m[1])
		p := m[2]
		if alias == "" {
			if idx := strings.LastIndexByte(p, '/'); idx >= 0 {
				alias = p[idx+1:]
			} else {
				alias = p
			}
		}
		out[alias] = p
	}
	return out
}

type touchedDecl struct {
	names []string
	body  string
}

func touchedDecls(text string) []touchedDecl {
	locs := touchedDeclSplitRe.FindAllStringIndex(text, -1)
	if len(locs) == 0 {
		return nil
	}
	var out []touchedDecl
	for i, loc := range locs {
		end := len(text)
		if i+1 < len(locs) {
			end = locs[i+1][0]
		}
		chunk := text[loc[0]:end]
		if gm := touchedGroupedDeclRe.FindStringIndex(chunk); gm != nil {
			rest := chunk[gm[1]:]
			specRe := regexp.MustCompile(`(?m)^\t\w`)
			slocs := specRe.FindAllStringIndex(rest, -1)
			for j, sl := range slocs {
				send := len(rest)
				if j+1 < len(slocs) {
					send = slocs[j+1][0]
				}
				spec := rest[sl[0]:send]
				if nm := touchedSpecNameRe.FindStringSubmatch(spec); nm != nil {
					out = append(out, touchedDecl{names: touchedWordRe.FindAllString(nm[1], -1), body: spec})
				}
			}
			continue
		}
		if sm := touchedSingleDeclRe.FindStringSubmatch(chunk); sm != nil {
			name := sm[1]
			if name == "" {
				name = sm[2]
			}
			out = append(out, touchedDecl{names: []string{name}, body: chunk})
		}
	}
	return out
}

func touchedHasSelector(body, ident string) bool {
	target := ident + "."
	pos := 0
	for {
		idx := strings.Index(body[pos:], target)
		if idx < 0 {
			return false
		}
		abs := pos + idx
		if abs == 0 || !(tdIsAlnum(body[abs-1]) || body[abs-1] == '_' || body[abs-1] == '.') {
			return true
		}
		pos = abs + 1
	}
}

func (c *touchedCtx) forwarders(slow, rootMod string) map[string]map[string]bool {
	out := make(map[string]map[string]bool)
	entries, _ := os.ReadDir(filepath.Join(c.root, filepath.FromSlash(slow)))
	for _, e := range entries {
		base := e.Name()
		if !touchedZZTestRe.MatchString(base) && !strings.HasSuffix(base, "_alias.go") {
			continue
		}
		text := c.read(path.Join(slow, base))
		imps := touchedGoImports(text, rootMod)
		for _, decl := range touchedDecls(text) {
			for ident, leaf := range imps {
				if touchedHasSelector(decl.body, ident) {
					if out[leaf] == nil {
						out[leaf] = make(map[string]bool)
					}
					for _, n := range decl.names {
						out[leaf][n] = true
					}
				}
			}
		}
	}
	return out
}

type touchedFileLeaf struct {
	dirs  map[string]bool
	names map[string]bool
}

func (c *touchedCtx) testFileLeaves(slow, rootMod string) map[string]touchedFileLeaf {
	fwd := c.forwarders(slow, rootMod)
	out := make(map[string]touchedFileLeaf)
	entries, _ := os.ReadDir(filepath.Join(c.root, filepath.FromSlash(slow)))
	for _, e := range entries {
		if !strings.HasSuffix(e.Name(), "_test.go") {
			continue
		}
		rel := path.Join(slow, e.Name())
		text := c.read(rel)
		names := make(map[string]bool)
		for _, m := range touchedTestDeclRe.FindAllStringSubmatch(text, -1) {
			names[m[1]] = true
		}
		if len(names) == 0 {
			continue
		}
		words := make(map[string]bool)
		for _, w := range touchedWordRe.FindAllString(text, -1) {
			words[w] = true
		}
		dirs := make(map[string]bool)
		for _, p := range touchedGoImports(text, rootMod) {
			dirs[p] = true
		}
		for leaf, via := range fwd {
			for sym := range via {
				if words[sym] {
					dirs[leaf] = true
					break
				}
			}
		}
		out[rel] = touchedFileLeaf{dirs: dirs, names: names}
	}
	return out
}

type touchedCut struct {
	slow  string
	kept  int
	total int
	files []string
}

func (c *touchedCtx) namedByTests(goFiles []string, cuts *[]touchedCut) map[string]map[string]bool {
	out := make(map[string]map[string]bool)
	var moved []string
	for _, f := range goFiles {
		dir := path.Dir(f)
		if dir == "." {
			dir = ""
		}
		if !strings.HasSuffix(f, "_test.go") && !touchedSlow[dir] {
			moved = append(moved, f)
		}
	}
	if len(moved) == 0 {
		return out
	}
	rootMod := c.rootModule()
	for _, slow := range sortedKeys(touchedSlow) {
		if !isDir(filepath.Join(c.root, filepath.FromSlash(slow))) {
			continue
		}
		slowMod := c.moduleOf(slow)
		leaves := make(map[string]bool)
		for _, f := range moved {
			dir := path.Dir(f)
			if dir == "." {
				dir = ""
			}
			if c.moduleOf(dir) == slowMod {
				leaves[dir] = true
			}
		}
		if len(leaves) == 0 {
			continue
		}
		type hit struct {
			nDirs int
			file  string
			names map[string]bool
		}
		var hits []hit
		for f, fl := range c.testFileLeaves(slow, rootMod) {
			matched := false
			for d := range fl.dirs {
				if leaves[d] {
					matched = true
					break
				}
			}
			if matched {
				hits = append(hits, hit{nDirs: len(fl.dirs), file: f, names: fl.names})
			}
		}
		if len(hits) == 0 {
			continue
		}
		sort.Slice(hits, func(i, j int) bool {
			if hits[i].nDirs != hits[j].nDirs {
				return hits[i].nDirs < hits[j].nDirs
			}
			return hits[i].file < hits[j].file
		})
		keep := make(map[string]bool)
		var cut []string
		allNames := make(map[string]bool)
		for _, h := range hits {
			for n := range h.names {
				allNames[n] = true
			}
			if len(cut) > 0 {
				cut = append(cut, h.file)
				continue
			}
			unionSize := len(keep)
			for n := range h.names {
				if !keep[n] {
					unionSize++
				}
			}
			if unionSize > touchedNamingCap {
				cut = append(cut, h.file)
			} else {
				for n := range h.names {
					keep[n] = true
				}
			}
		}
		if len(cut) > 0 && cuts != nil {
			*cuts = append(*cuts, touchedCut{slow: slow, kept: len(keep), total: len(allNames), files: cut})
		}
		if len(keep) > 0 {
			out[slow] = keep
		}
	}
	return out
}

type touchedPkgKey struct {
	mod string
	dir string
}

func (c *touchedCtx) plan(changed map[string]bool, runFor map[string]string, cuts *[]touchedCut) (map[touchedPkgKey]string, []string) {
	tests := make(map[touchedPkgKey]string)
	var skipped []string
	var goFiles, embedFiles []string
	for f := range changed {
		if _, err := os.Stat(filepath.Join(c.root, filepath.FromSlash(f))); err != nil {
			continue
		}
		if strings.HasSuffix(f, ".go") {
			goFiles = append(goFiles, f)
		} else if strings.HasSuffix(f, ".metal") {
			embedFiles = append(embedFiles, f)
		}
	}
	sort.Strings(goFiles)
	sort.Strings(embedFiles)

	byDir := make(map[string][]string)
	for _, f := range append(append([]string(nil), goFiles...), embedFiles...) {
		if c.zipOnly(f) {
			continue
		}
		d := path.Dir(f)
		if d == "." {
			d = ""
		}
		byDir[d] = append(byDir[d], f)
	}
	scans := tsSelect(changed, c.root, c.scans)
	behind := c.leftBehind(goFiles)
	for slow, names := range c.namedByTests(goFiles, cuts) {
		if behind[slow] == nil {
			behind[slow] = make(map[string]bool)
		}
		for n := range names {
			behind[slow][n] = true
		}
	}

	allDirs := make(map[string]bool)
	for d := range byDir {
		allDirs[d] = true
	}
	for d := range scans {
		allDirs[d] = true
	}
	for d := range behind {
		allDirs[d] = true
	}

	for _, d := range sortedKeys(allDirs) {
		name := d
		if name == "" {
			name = "."
		}
		key := touchedPkgKey{mod: c.moduleOf(d), dir: d}
		if rf, ok := runFor[name]; ok {
			tests[key] = rf
			continue
		}
		names := make(map[string]bool)
		for _, s := range scans[d] {
			names[s] = true
		}
		for n := range behind[d] {
			names[n] = true
		}
		_, inByDir := byDir[d]
		if (inByDir || names[tsWhole]) && !touchedSlow[name] {
			tests[key] = "" // whole package
			continue
		}
		delete(names, tsWhole)
		for _, f := range byDir[d] {
			if !strings.HasSuffix(f, ".go") {
				continue
			}
			tf := f
			if !strings.HasSuffix(tf, "_test.go") {
				tf = strings.TrimSuffix(tf, ".go") + "_test.go"
			}
			if _, err := os.Stat(filepath.Join(c.root, filepath.FromSlash(tf))); err == nil {
				for n := range c.testNames(tf) {
					names[n] = true
				}
			}
		}
		for _, n := range touchedPinnedTests[name] {
			names[n] = true
		}
		if len(names) > 0 {
			tests[key] = "^(" + strings.Join(sortedKeys(names), "|") + ")$"
		} else {
			skipped = append(skipped, name)
		}
	}
	return tests, skipped
}

func (c *touchedCtx) classify(mod string, args, targs []string, env []string) map[string]string {
	out := make(map[string]string)
	if len(args) == 0 {
		return out
	}
	dir := c.root
	if mod != "" {
		dir = filepath.Join(c.root, filepath.FromSlash(mod))
	}
	cmdArgs := append([]string{"list", "-e", "-json=Dir,ImportPath,Error,GoFiles,CgoFiles,TestGoFiles,XTestGoFiles"}, targs...)
	cmdArgs = append(cmdArgs, args...)
	stdout, stderr, _, _ := touchedExec(dir, env, 0, "go", cmdArgs...)
	realRoot, err := filepath.EvalSymlinks(dir)
	if err != nil {
		realRoot = dir
	}
	want := make(map[string]bool, len(args))
	for _, a := range args {
		want[path.Clean(a)] = true
	}
	var stray []string
	dec := json.NewDecoder(strings.NewReader(stdout))
	for {
		var p struct {
			Dir          string   `json:"Dir"`
			ImportPath   string   `json:"ImportPath"`
			TestGoFiles  []string `json:"TestGoFiles"`
			XTestGoFiles []string `json:"XTestGoFiles"`
			Error        *struct {
				Err string `json:"Err"`
			} `json:"Error"`
		}
		if err := dec.Decode(&p); err != nil {
			break
		}
		rp := ""
		if p.Dir != "" {
			realDir, err := filepath.EvalSymlinks(p.Dir)
			if err != nil {
				realDir = p.Dir
			}
			if rel, err := filepath.Rel(realRoot, realDir); err == nil {
				rp = path.Clean(filepath.ToSlash(rel))
			}
		}
		ip := ""
		if p.ImportPath != "" {
			ip = path.Clean(p.ImportPath)
		}
		key := ""
		if rp != "" && !strings.HasPrefix(rp, "..") {
			key = rp
		} else if want[ip] {
			key = ip
		}
		errMsg := ""
		if p.Error != nil {
			errMsg = strings.TrimSpace(p.Error.Err)
		}
		firstLine := func(s string) string {
			l, _, _ := strings.Cut(s, "\n")
			return l
		}
		if key == "" {
			if errMsg != "" {
				stray = append(stray, firstLine(errMsg))
			} else {
				stray = append(stray, fmt.Sprintf("go list gave an entry for %s", p.ImportPath))
			}
			continue
		}
		if errMsg != "" && strings.Contains(errMsg, touchedExcludedErr) {
			out[key] = "empty"
		} else if errMsg != "" {
			out[key] = "error: " + firstLine(errMsg)
		} else if len(p.TestGoFiles) == 0 && len(p.XTestGoFiles) == 0 {
			out[key] = "notests"
		} else {
			out[key] = "ok"
		}
	}
	why := "go list reported nothing for it"
	if s := strings.TrimSpace(stderr); s != "" {
		why, _, _ = strings.Cut(s, "\n")
	} else if len(stray) > 0 {
		why = stray[0]
	}
	for _, a := range args {
		k := path.Clean(a)
		if _, ok := out[k]; !ok {
			out[k] = "error: " + why
		}
	}
	return out
}

func touchedEnvWith(base []string, kv ...string) []string {
	m := make(map[string]string, len(base))
	for _, e := range base {
		k, v, ok := strings.Cut(e, "=")
		if ok {
			m[k] = v
		}
	}
	for i := 0; i+1 < len(kv); i += 2 {
		m[kv[i]] = kv[i+1]
	}
	out := make([]string, 0, len(m))
	for k, v := range m {
		out = append(out, k+"="+v)
	}
	return out
}

func (c *touchedCtx) checkModule(mod, label string, files []string, tests map[touchedPkgKey]string, targetOS, hostOS string, skips *[]string) int {
	if hostOS == "" {
		ho, _, _, _ := touchedExec(c.root, nil, 0, "go", "env", "GOHOSTOS")
		hostOS = strings.TrimSpace(ho)
		if hostOS == "" {
			hostOS = runtime.GOOS
		}
	}
	bad := 0
	tag := touchedTags[mod]
	if mod == "backend/metal" && targetOS != "darwin" {
		fmt.Fprintln(c.out, "  skip metal: builds on darwin only")
		*skips = append(*skips, "metal")
		return 0
	}
	cudaOffLinux := mod == "backend/cuda" && targetOS != "linux"
	var tagarg []string
	if !cudaOffLinux && tag != "" {
		tagarg = []string{"-tags", tag}
	}
	env := touchedEnvWith(os.Environ(), "GOOS", targetOS)
	if mod == "backend/cuda" {
		env = touchedEnvWith(env, "CGO_ENABLED", "0")
	}
	modDir := c.root
	if mod != "" {
		modDir = filepath.Join(c.root, filepath.FromSlash(mod))
	}
	relOf := func(d string) string {
		if d == "" || d == mod {
			return "."
		}
		if mod == "" {
			return "./" + d
		}
		return "./" + strings.TrimPrefix(d, mod+"/")
	}
	mrun := func(runEnv []string, name string, args ...string) (bool, string) {
		stdout, stderr, rc, _ := touchedExec(modDir, runEnv, 0, name, args...)
		return rc == 0, stdout + stderr
	}

	built := false
	if len(files) > 0 {
		pkgSet := make(map[string]bool)
		for _, f := range files {
			d := path.Dir(f)
			if d == "." {
				d = ""
			}
			pkgSet[d] = true
		}
		pkgs := sortedKeys(pkgSet)
		args := make([]string, len(pkgs))
		for i, d := range pkgs {
			args[i] = relOf(d)
		}
		kinds := c.classify(mod, args, tagarg, env)
		anyNonEmpty := false
		for _, a := range args {
			if kinds[path.Clean(a)] != "empty" {
				anyNonEmpty = true
				break
			}
		}
		if anyNonEmpty {
			built = true
			buildArgs := append(append([]string{"build"}, tagarg...), "./...")
			if !c.step("build "+label, func() (bool, string) { return mrun(env, "go", buildArgs...) }) {
				bad++
			}
		} else {
			fmt.Fprintf(c.out, "  skip build %s: every touched package is excluded for %s\n", label, targetOS)
			*skips = append(*skips, fmt.Sprintf("build %s (no files for %s)", label, targetOS))
		}
		var live []string
		for _, a := range args {
			k := kinds[path.Clean(a)]
			if k == "empty" {
				suffix := ""
				if cudaOffLinux {
					suffix = " untagged"
				}
				fmt.Fprintf(c.out, "  skip vet %s/%s: build constraints exclude all its files for %s%s\n", label, path.Clean(a), targetOS, suffix)
				*skips = append(*skips, fmt.Sprintf("vet %s/%s (no files for %s)", label, path.Clean(a), targetOS))
			} else if strings.HasPrefix(k, "error: ") {
				kCopy := k
				if !c.step(fmt.Sprintf("list %s/%s", label, path.Clean(a)), func() (bool, string) { return false, kCopy }) {
					bad++
				}
			} else {
				live = append(live, a)
			}
		}
		if len(live) > 0 {
			if wholeTags, ok := touchedVetWhole[mod]; ok {
				for _, tags := range wholeTags {
					tCopy := tags
					if !c.step(fmt.Sprintf("vet %s (./..., -tags '%s')", label, tCopy), func() (bool, string) {
						return mrun(env, "go", "vet", "-tags", tCopy, "./...")
					}) {
						bad++
					}
				}
			} else {
				vetArgs := append(append([]string{"vet"}, tagarg...), live...)
				if !c.step(fmt.Sprintf("vet %s (%d pkg)", label, len(live)), func() (bool, string) { return mrun(env, "go", vetArgs...) }) {
					bad++
				}
			}
		}
		if mod == "backend/cuda" {
			var otherEnv []string
			var otag []string
			var oname string
			if cudaOffLinux {
				otherEnv = touchedEnvWith(env, "GOOS", "linux", "GOARCH", "amd64")
				otag = []string{"-tags", tag}
				oname = "GOOS=linux, -tags " + tag
				bArgs := append(append([]string{"build"}, otag...), "./...")
				if !c.step(fmt.Sprintf("build %s (%s)", label, oname), func() (bool, string) { return mrun(otherEnv, "go", bArgs...) }) {
					bad++
				}
			} else {
				otherEnv = touchedEnvWith(env, "GOOS", "darwin", "GOARCH", "arm64")
				oname = "GOOS=darwin, untagged"
			}
			vArgs := append(append([]string{"vet"}, otag...), "./...")
			if !c.step(fmt.Sprintf("vet %s (%s, ./...)", label, oname), func() (bool, string) { return mrun(otherEnv, "go", vArgs...) }) {
				bad++
			}
		}
	}

	return bad + c.checkModuleTests(mod, modDir, tests, tagarg, env, targetOS, hostOS, built, skips)
}

func (c *touchedCtx) checkModuleTests(
	mod, modDir string,
	tests map[touchedPkgKey]string,
	tagarg, env []string,
	targetOS, hostOS string,
	built bool,
	skips *[]string,
) int {
	bad := 0
	relOf := func(d string) string {
		if d == "" || d == mod {
			return "."
		}
		if mod == "" {
			return "./" + d
		}
		return "./" + strings.TrimPrefix(d, mod+"/")
	}
	mrun := func(runEnv []string, name string, args ...string) (bool, string) {
		stdout, stderr, rc, _ := touchedExec(modDir, runEnv, 0, name, args...)
		return rc == 0, stdout + stderr
	}
	var keys []touchedPkgKey
	for k := range tests {
		if k.mod == mod {
			keys = append(keys, k)
		}
	}
	sort.Slice(keys, func(i, j int) bool { return keys[i].dir < keys[j].dir })

	for _, k := range keys {
		sel := tests[k]
		name := k.dir
		if name == "" {
			name = "."
		}
		targ := tagarg
		if pt, ok := touchedPkgTags[name]; ok {
			targ = []string{"-tags", pt}
		}
		rel := relOf(k.dir)
		cls := c.classify(mod, []string{rel}, targ, env)[path.Clean(rel)]
		if cls == "empty" {
			fmt.Fprintf(c.out, "  skip test %s: build constraints exclude all its files for %s\n", name, targetOS)
			*skips = append(*skips, fmt.Sprintf("test %s (no files for %s)", name, targetOS))
			continue
		}
		if cls == "notests" {
			fmt.Fprintf(c.out, "  skip test %s: no test file for %s\n", name, targetOS)
			*skips = append(*skips, fmt.Sprintf("test %s (no test files for %s)", name, targetOS))
			continue
		}
		if strings.HasPrefix(cls, "error: ") {
			cCopy := cls
			if !c.step("list "+name, func() (bool, string) { return false, cCopy }) {
				bad++
			}
			continue
		}
		if targetOS != hostOS {
			what := fmt.Sprintf("runs nothing for it (nothing of this module was built or vetted for %s)", targetOS)
			if built {
				what = "builds and vets only"
			}
			fmt.Fprintf(c.out, "  skip test %s: GOOS=%s on a %s host %s: a %s test binary cannot run here\n", name, targetOS, hostOS, what, targetOS)
			*skips = append(*skips, fmt.Sprintf("test %s (cross target %s)", name, targetOS))
			continue
		}
		runArgs := append([]string{"test"}, targ...)
		runArgs = append(runArgs, "-count=1")
		if sel != "" {
			runArgs = append(runArgs, "-run", sel)
		}
		if touchedSlow[name] {
			runArgs = append(runArgs, "-short")
		}
		runArgs = append(runArgs, rel)
		stepName := "test " + name
		if pt, ok := touchedPkgTags[name]; ok {
			stepName += " (-tags " + pt + ")"
		}
		if sel != "" {
			shortSel := sel
			if len(shortSel) > 40 {
				shortSel = shortSel[:40]
			}
			stepName += " -run " + shortSel
		}
		if c.testStep(stepName, func() (bool, string) { return mrun(env, "go", runArgs...) }, skips) {
			bad++
		}
	}
	return bad
}

func runTouched(args []string) int {
	return runTouchedWith("", args, os.Stdout, os.Stderr)
}

func runTouchedWith(root string, args []string, out, errOut io.Writer) int {
	waitS := 0.0
	ignore := false
	runFor := make(map[string]string)
	for len(args) > 0 {
		switch args[0] {
		case "--wait":
			if len(args) < 2 {
				fmt.Fprintln(errOut, "touched: --wait requires a number of seconds")
				return 2
			}
			waitS, _ = strconv.ParseFloat(args[1], 64)
			args = args[2:]
		case "--ignore-timing-lock":
			ignore = true
			args = args[1:]
		case "-run":
			if len(args) < 3 {
				fmt.Fprintln(errOut, "touched: -run requires REGEX PKG")
				return 2
			}
			runFor[args[2]] = args[1]
			args = args[3:]
		default:
			args = args[1:]
		}
	}
	release, rc := tlDayHold("touched", waitS, ignore, errOut)
	if rc != 0 {
		fmt.Fprintln(out, touchedVerdict("INCONCLUSIVE", "a timed run holds the timing lock (named above); nothing ran"))
		return rc
	}
	if release != nil {
		defer release()
	}

	if root == "" {
		root = ccRepoRoot()
	}
	scans := tsScans
	if os.Getenv("TOUCHED_EMPTY_SCANS") == "1" {
		scans = nil
	}
	c := &touchedCtx{root: root, scans: scans, out: out, errOut: errOut}
	return c.run(runFor)
}

func (c *touchedCtx) run(runFor map[string]string) int {
	base := os.Getenv("TOUCHED_BASE")
	if base == "" {
		mb, _, _, _ := touchedExec(c.root, nil, 0, "git", "merge-base", "HEAD", "origin/main")
		base = strings.TrimSpace(mb)
		if base == "" {
			base = "HEAD~1"
		}
	}
	diffOut, _, _, _ := touchedExec(c.root, nil, 0, "git", "diff", "--name-only", base)
	untrackedOut, _, _, _ := touchedExec(c.root, nil, 0, "git", "ls-files", "--others", "--exclude-standard")
	changed := make(map[string]bool)
	for _, f := range strings.Fields(diffOut + "\n" + untrackedOut) {
		changed[f] = true
	}
	for f := range tsNotesChanges(c.root) {
		changed[f] = true
	}

	var goFiles []string
	for f := range changed {
		if strings.HasSuffix(f, ".go") {
			if _, err := os.Stat(filepath.Join(c.root, filepath.FromSlash(f))); err == nil {
				goFiles = append(goFiles, f)
			}
		}
	}
	sort.Strings(goFiles)

	var cuts []touchedCut
	tests, skipped := c.plan(changed, runFor, &cuts)
	stale := tsProblems(c.root, c.scans)
	scripts := map[string]string{}
	if os.Getenv(touchedNestedEnv) == "" {
		scripts = c.scriptTests(changed)
	}
	unrun := c.testsNoWorkflowRuns(changed)
	var lint []touchedLintStep
	for _, ls := range touchedLintSteps {
		for p := range changed {
			if ls.match(p) {
				lint = append(lint, ls)
				break
			}
		}
	}
	if len(goFiles) == 0 && len(tests) == 0 && len(stale) == 0 && len(scripts) == 0 && len(unrun) == 0 && len(lint) == 0 {
		fmt.Fprintln(c.out, touchedVerdict("n/a", "no .go file in the diff, and no source-scan test, script test or lint step reads a changed file"))
		return 0
	}

	mods := make(map[string][]string)
	for _, f := range goFiles {
		if c.zipOnly(f) {
			continue
		}
		d := path.Dir(f)
		if d == "." {
			d = ""
		}
		m := c.moduleOf(d)
		mods[m] = append(mods[m], f)
	}
	for k := range tests {
		if _, ok := mods[k.mod]; !ok {
			mods[k.mod] = nil
		}
	}
	baseShort := base
	if len(baseShort) > 8 {
		baseShort = baseShort[:8]
	}
	scNote := ""
	if len(scripts) > 0 {
		scNote = fmt.Sprintf(", %d script test(s)", len(scripts))
	}
	fmt.Fprintf(c.out, "touched: %d .go file(s), %d changed path(s), %d module(s)%s, base %s\n",
		len(goFiles), len(changed), len(mods), scNote, baseShort)

	bad := 0
	var skips []string
	c.ran = nil
	if len(goFiles) > 0 {
		if !c.step("gofmt", func() (bool, string) {
			stdout, stderr, _, _ := touchedExec(c.root, nil, 0, "gofmt", append([]string{"-l"}, goFiles...)...)
			return strings.TrimSpace(stdout) == "", stdout + stderr
		}) {
			bad++
		}
	}
	if len(stale) > 0 {
		if !c.step("scan table (cmd/repotool/touched_scans.go names what the tree no longer has)", func() (bool, string) {
			return false, strings.Join(stale, "\n")
		}) {
			bad++
		}
	}
	for _, ct := range cuts {
		if _, ok := runFor[ct.slow]; ok {
			continue
		}
		shown := make([]string, 0, min(8, len(ct.files)))
		for i := 0; i < min(8, len(ct.files)); i++ {
			shown = append(shown, path.Base(ct.files[i]))
		}
		more := ""
		if len(ct.files) > 8 {
			more = ", …"
		}
		fmt.Fprintf(c.out, "  cut test %s: %d of the %d tests that name a changed leaf run (cap %d); %d file(s) cut: %s%s (name tests: go run ./cmd/repotool touched -run REGEX %s)\n",
			ct.slow, ct.kept, ct.total, touchedNamingCap, len(ct.files), strings.Join(shown, ", "), more, ct.slow)
		skips = append(skips, fmt.Sprintf("%d tests in %s (cap)", ct.total-ct.kept, ct.slow))
	}
	for _, name := range skipped {
		fmt.Fprintf(c.out, "  skip test %s: slow package, no test file beside the change (name tests: go run ./cmd/repotool touched -run REGEX %s)\n", name, name)
		skips = append(skips, "test "+name)
	}

	ws := c.workspaceModules()
	to, _, _, _ := touchedExec(c.root, nil, 0, "go", "env", "GOOS")
	targetOS := strings.TrimSpace(to)
	if targetOS == "" {
		targetOS = runtime.GOOS
	}
	modNames := make([]string, 0, len(mods))
	for m := range mods {
		modNames = append(modNames, m)
	}
	sort.Strings(modNames)
	for _, mod := range modNames {
		label := mod
		if label == "" {
			label = "root"
		}
		if ws != nil && !ws[mod] {
			gw, _, _, _ := touchedExec(c.root, nil, 0, "go", "env", "GOWORK")
			var missed []string
			for k, sel := range tests {
				if k.mod == mod {
					if sel != "" {
						missed = append(missed, sel)
					} else {
						missed = append(missed, k.dir)
					}
				}
			}
			sort.Strings(missed)
			fmt.Fprintf(c.out, "  skip %s: not in go.work (%s); its tests here did not run: %s\n",
				label, strings.TrimSpace(gw), strings.Join(missed, ", "))
			skips = append(skips, label)
			continue
		}
		bad += c.checkModule(mod, label, mods[mod], tests, targetOS, "", &skips)
	}

	scriptKeys := make([]string, 0, len(scripts))
	for k := range scripts {
		scriptKeys = append(scriptKeys, k)
	}
	sort.Strings(scriptKeys)
	for _, test := range scriptKeys {
		why := scripts[test]
		reason := "names " + why
		if why == test {
			reason = "changed"
		}
		name := fmt.Sprintf("script test %s (%s)", test, reason)
		if need, ok := touchedLocalOnly[test]; ok {
			_, _, rc, _ := touchedExec(c.root, nil, 0, "python3", "-c", fmt.Sprintf("import importlib.util, sys; sys.exit(0 if importlib.util.find_spec(%q) else 1)", need))
			if rc != 0 {
				fmt.Fprintf(c.out, "  skip %s: it needs %s, which this python lacks, and no workflow runs it\n", name, need)
				skips = append(skips, fmt.Sprintf("script test %s (needs %s)", test, need))
				continue
			}
		}
		if c.scriptStep(name, []string{test}, &skips) {
			bad++
		}
	}
	for _, test := range unrun {
		fmt.Fprintf(c.out, "  skip script test %s: no workflow runs it, so neither CI nor this run does (by hand: python3 -B %s)\n", test, test)
		skips = append(skips, fmt.Sprintf("script test %s (no workflow runs it)", test))
	}
	for _, ls := range lint {
		if c.scriptStep(fmt.Sprintf("%s (%s)", ls.name, strings.Join(ls.argv, " ")), ls.argv, &skips) {
			bad++
		}
	}
	head, line, rc := touchedSummary(bad, c.ran, skips)
	fmt.Fprintln(c.out, head)
	fmt.Fprintln(c.out, line)
	return rc
}
