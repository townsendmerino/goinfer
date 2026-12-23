package main

import (
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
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
		"decoder":                         true,
		"internal/runtime/sampling":       true,
		"backend/cuda":                    true,
		"backend/webgpu/internal/kernels": true,
		"internal/app/serveapp":           true,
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
	mu     sync.Mutex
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

func (c *touchedCtx) read(rel string) string {
	b, _ := os.ReadFile(filepath.Join(c.root, filepath.FromSlash(rel)))
	return string(b)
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

func (c *touchedCtx) workspaceModules(gw string) map[string]bool {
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

func (c *touchedCtx) collectInputs() (base string, changed map[string]bool, stale []string, genv touchedGoEnv) {
	base = os.Getenv("TOUCHED_BASE")
	var (
		diffOut      string
		untrackedOut string
		notesChanged map[string]bool
		initWG       sync.WaitGroup
	)
	initWG.Go(func() {
		if base == "" {
			mb, _, _, _ := touchedExec(c.root, nil, 0, "git", "merge-base", "HEAD", "origin/main")
			base = strings.TrimSpace(mb)
			if base == "" {
				base = "HEAD~1"
			}
		}
		diffOut, _, _, _ = touchedExec(c.root, nil, 0, "git", "diff", "--name-only", base)
	})
	initWG.Go(func() {
		untrackedOut, _, _, _ = touchedExec(c.root, nil, 0, "git", "ls-files", "--others", "--exclude-standard")
	})
	initWG.Go(func() {
		notesChanged = tsNotesChanges(c.root)
	})
	initWG.Go(func() {
		stale = tsProblems(c.root, c.scans)
	})
	initWG.Go(func() {
		genv = c.goEnv()
	})
	initWG.Wait()

	changed = make(map[string]bool)
	for _, f := range strings.Fields(diffOut + "\n" + untrackedOut) {
		changed[f] = true
	}
	for f := range notesChanged {
		changed[f] = true
	}
	return base, changed, stale, genv
}

func (c *touchedCtx) planScriptAndLintJobs(scripts map[string]string, unrun []string, lint []touchedLintStep, skips *[]string) []touchedJob {
	var jobs []touchedJob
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
				*skips = append(*skips, fmt.Sprintf("script test %s (needs %s)", test, need))
				continue
			}
		}
		testCopy := test
		jobs = append(jobs, touchedJob{
			priority: 3,
			fn: func() int {
				if c.scriptStep(name, []string{testCopy}, skips) {
					return 1
				}
				return 0
			},
		})
	}
	for _, test := range unrun {
		fmt.Fprintf(c.out, "  skip script test %s: no workflow runs it, so neither CI nor this run does (by hand: python3 -B %s)\n", test, test)
		*skips = append(*skips, fmt.Sprintf("script test %s (no workflow runs it)", test))
	}
	for _, ls := range lint {
		lsCopy := ls
		stepName := fmt.Sprintf("%s (%s)", lsCopy.name, strings.Join(lsCopy.argv, " "))
		jobs = append(jobs, touchedJob{
			priority: 3,
			fn: func() int {
				if c.scriptStep(stepName, lsCopy.argv, skips) {
					return 1
				}
				return 0
			},
		})
	}
	return jobs
}

func (c *touchedCtx) run(runFor map[string]string) int {
	base, changed, stale, genv := c.collectInputs()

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

	ws := c.workspaceModules(genv.gowork)
	modNames := make([]string, 0, len(mods))
	for m := range mods {
		modNames = append(modNames, m)
	}
	sort.Strings(modNames)

	var jobs []touchedJob
	for _, mod := range modNames {
		label := mod
		if label == "" {
			label = "root"
		}
		if ws != nil && !ws[mod] {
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
				label, genv.gowork, strings.Join(missed, ", "))
			skips = append(skips, label)
			continue
		}
		modJobs, modBad := c.planModuleJobs(mod, label, mods[mod], tests, genv.goos, genv.hostOS, &skips)
		jobs = append(jobs, modJobs...)
		bad += modBad
	}

	jobs = append(jobs, c.planScriptAndLintJobs(scripts, unrun, lint, &skips)...)

	workers := max(2, min(runtime.GOMAXPROCS(0)/2, 6))
	bad += runTouchedJobs(jobs, workers)

	head, line, rc := touchedSummary(bad, c.ran, skips)
	fmt.Fprintln(c.out, head)
	fmt.Fprintln(c.out, line)
	return rc
}
