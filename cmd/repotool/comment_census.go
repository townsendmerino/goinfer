package main

import (
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"unicode"
)

var (
	commentDirectives = []string{"//go:", "// +build", "//+build", "//nolint", "//lint:ignore"}

	ccDateRe     = regexp.MustCompile(`\b20\d\d-\d\d-\d\d\b`)
	ccFileLineRe = regexp.MustCompile(`\b[\w/]+\.(?:go|py|sh):\d+`)
	ccPathLikeRe = regexp.MustCompile(`[\w.#~-]*(?:/|\.md\b)[\w./#~-]*`)
	ccExportedRe = regexp.MustCompile(`^(?:func\s+(?:\([^)]*\)\s*)?|type\s+|var\s+|const\s+)([A-Z]\w*)`)
	ccTreeDeclRe = regexp.MustCompile(`^(?:func\s+(?:\([^)]*\)\s*)?|type\s+|var\s+|const\s+)[A-Z]\w*|^\s+[A-Z]\w*(?:\s|\(|,|$)`)
	ccHunkRe     = regexp.MustCompile(`^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@`)
	ccBroadRe    = regexp.MustCompile(`\b20\d\d-\d\d|\b[MRPCDGTB]-?\d{1,3}[a-z]?\b|\bdocs/|\btask-|\d+(?:\.\d+)?\s?(?:ms|µs|us|x|×|%|tok/s|GB|MB)\b|used to|landed|shipped|found by|measured|STILL OPEN|whoever|HISTORY|originally|previously`)
	ccFigureRe   = regexp.MustCompile(`\d+(?:\.\d+)?\s?(?:ms|µs|us|ns|tok/s|GB|MB|KB|GiB|MiB|×)|\d+(?:\.\d+)?x`)
	ccNotesRefRe = regexp.MustCompile(`docs/code-notes/([\w-]+)\.md(?:#(\S.*)|,\s*"([^"]+)")?`)
	ccH2Re       = regexp.MustCompile(`(?m)^## (.+?)\s*$`)

	ccNotTracker = map[string]bool{
		"UTF-8": true, "SHA-1": true, "SHA-2": true, "X-1": true, "A-Z": true, "AES-128": true, "AES-256": true,
	}
	ccTreeNotID = map[string]bool{
		"F16": true, "F32": true, "BF16": true, "FP4": true, "FP8": true, "FP16": true, "FP32": true,
		"I1": true, "I2": true, "I3": true, "I8": true, "I16": true, "I32": true, "I64": true,
		"U8": true, "U16": true, "U32": true, "U64": true, "U16s": true, "U32s": true,
		"Q2": true, "Q3": true, "Q4": true, "Q5": true, "Q6": true, "Q8": true,
		"KVF16": true, "KVF32": true, "KVI8": true, "UNP8": true, "MXFP4": true, "NVFP4": true,
		"AVX2": true, "AVX512": true, "SSE4": true, "LFM2": true,
		"M1": true, "M2": true, "M3": true, "M4": true, "L1": true, "L2": true, "L3": true, "X1": true,
		"UTF8": true, "SHA1": true, "SHA256": true, "MP3": true, "H100": true, "A100": true, "RTX2070": true,
		"SM75": true, "SM80": true, "SM86": true, "SM89": true, "SM90": true,
		"SHA-1": true, "SHA-2": true, "UTF-8": true, "X-1": true, "K-1": true, "AES-128": true, "AES-256": true,
		"V2": true, "V3": true, "V4": true, "W8": true, "E2": true, "E4": true,
	}
	ccPublicExclude = []string{"internal/", "cmd/", "demo/", "apps/examples/", "apps/site/", "scripts/", "testdata/"}
)

const ccRatchetRel = "testdata/comment_trackers.ratchet"

func isDirective(line string) bool {
	trimmed := strings.TrimLeftFunc(line, unicode.IsSpace)
	for _, d := range commentDirectives {
		if strings.HasPrefix(trimmed, d) {
			return true
		}
	}
	return false
}

// goCommentLines returns 1-based line numbers that are wholly `//` comment lines
// outside raw strings and block comments.
func goCommentLines(src string) map[int]bool {
	flags := make(map[int]bool)
	i, n, line := 0, len(src), 1
	state := 0 // 0=normal, 1=raw, 2=block
	onlyWS := true
	for i < n {
		c := src[i]
		if state == 1 {
			if c == '`' {
				state = 0
			}
			if c == '\n' {
				line++
				onlyWS = true
			}
			i++
			continue
		}
		if state == 2 {
			if strings.HasPrefix(src[i:], "*/") {
				state = 0
				i += 2
				continue
			}
			if c == '\n' {
				line++
				onlyWS = true
			}
			i++
			continue
		}
		if c == '\n' {
			line++
			onlyWS = true
			i++
			continue
		}
		if strings.HasPrefix(src[i:], "//") {
			if onlyWS {
				flags[line] = true
			}
			if j := strings.IndexByte(src[i:], '\n'); j < 0 {
				i = n
			} else {
				i += j
			}
			continue
		}
		if strings.HasPrefix(src[i:], "/*") {
			state = 2
			i += 2
			onlyWS = false
			continue
		}
		if c == '`' {
			state = 1
		} else if c == '"' || c == '\'' {
			q := c
			i++
			for i < n && src[i] != q && src[i] != '\n' {
				if src[i] == '\\' {
					i += 2
				} else {
					i++
				}
			}
		}
		if c != ' ' && c != '\t' && c != '\r' && c != '\v' && c != '\f' {
			onlyWS = false
		}
		i++
	}
	return flags
}

// goLineComments returns 1-based line -> `//...` comment text outside strings/raw strings/block comments.
func goLineComments(src string) map[int]string {
	out := make(map[int]string)
	i, n, line := 0, len(src), 1
	state := 0
	for i < n {
		c := src[i]
		if state == 1 {
			if c == '`' {
				state = 0
			} else if c == '\n' {
				line++
			}
			i++
			continue
		}
		if state == 2 {
			if strings.HasPrefix(src[i:], "*/") {
				state = 0
				i += 2
				continue
			}
			if c == '\n' {
				line++
			}
			i++
			continue
		}
		if c == '\n' {
			line++
		} else if strings.HasPrefix(src[i:], "//") {
			j := strings.IndexByte(src[i:], '\n')
			if j < 0 {
				out[line] = src[i:]
				i = n
			} else {
				out[line] = src[i : i+j]
				i += j
			}
			continue
		} else if strings.HasPrefix(src[i:], "/*") {
			state = 2
			i += 2
			continue
		} else if c == '`' {
			state = 1
		} else if c == '"' || c == '\'' {
			q := c
			i++
			for i < n && src[i] != q && src[i] != '\n' {
				if src[i] == '\\' {
					i += 2
				} else {
					i++
				}
			}
		}
		i++
	}
	return out
}

func goCommentBlocks(src string) ([]string, [][2]int) {
	lines := strings.Split(src, "\n")
	flags := goCommentLines(src)
	var out [][2]int
	for i := 0; i < len(lines); {
		if flags[i+1] && !isDirective(lines[i]) {
			j := i
			for j+1 < len(lines) && flags[j+2] && !isDirective(lines[j+1]) {
				j++
			}
			out = append(out, [2]int{i + 1, j + 1})
			i = j + 1
		} else {
			i++
		}
	}
	return lines, out
}

func isWordByte(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '_'
}

func isWordOrHyphen(b byte) bool {
	return isWordByte(b) || b == '-'
}

func hasBroadMark(s string) bool {
	if ccBroadRe.MatchString(s) {
		return true
	}
	// Check 7-10 lowercase hex commit id followed by space, comma, or ')'.
	for i := 0; i < len(s); i++ {
		if (s[i] >= '0' && s[i] <= '9') || (s[i] >= 'a' && s[i] <= 'f') {
			if i > 0 && isWordByte(s[i-1]) {
				continue
			}
			j := i
			for j < len(s) && ((s[j] >= '0' && s[j] <= '9') || (s[j] >= 'a' && s[j] <= 'f')) {
				j++
			}
			if n := j - i; n >= 7 && n <= 10 && j < len(s) && (s[j] == ' ' || s[j] == ',' || s[j] == ')') {
				return true
			}
			i = j
		}
	}
	return false
}

type ccMarker struct {
	kind string
	tok  string
}

func ccMarkers(text string) []ccMarker {
	pointer := strings.Contains(text, "docs/") || strings.Contains(text, ".md")
	flat := ccPathLikeRe.ReplaceAllStringFunc(text, func(m string) string {
		if ccFileLineRe.FindString(m) == m {
			return m
		}
		return " "
	})

	var out []ccMarker
	for _, m := range ccDateRe.FindAllString(flat, -1) {
		out = append(out, ccMarker{"date", m})
	}
	// commit id: 7-12 hex chars with >=1 digit and >=1 letter, not adjacent to [\w./-]
	for i := 0; i < len(flat); i++ {
		c := flat[i]
		if !((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')) {
			continue
		}
		if i > 0 && (isWordByte(flat[i-1]) || flat[i-1] == '.' || flat[i-1] == '/' || flat[i-1] == '-') {
			continue
		}
		j := i
		hasD, hasL := false, false
		for j < len(flat) && ((flat[j] >= '0' && flat[j] <= '9') || (flat[j] >= 'a' && flat[j] <= 'f')) {
			if flat[j] >= '0' && flat[j] <= '9' {
				hasD = true
			} else {
				hasL = true
			}
			j++
		}
		if n := j - i; n >= 7 && n <= 12 && hasD && hasL {
			if j == len(flat) || !(isWordByte(flat[j]) || flat[j] == '.' || flat[j] == '/' || flat[j] == '-') {
				out = append(out, ccMarker{"commit id", flat[i:j]})
			}
		}
		i = j
	}
	if !pointer {
		for _, tok := range findHyphenTrackers(flat) {
			if !ccNotTracker[tok] {
				out = append(out, ccMarker{"tracker id", tok})
			}
		}
	}
	for _, loc := range ccFigureRe.FindAllStringIndex(flat, -1) {
		s, e := loc[0], loc[1]
		if s > 0 && (isWordByte(flat[s-1]) || flat[s-1] == '.') {
			continue
		}
		if e < len(flat) && isWordByte(flat[e]) {
			continue
		}
		out = append(out, ccMarker{"figure with a unit", flat[s:e]})
	}
	for _, m := range ccFileLineRe.FindAllString(flat, -1) {
		out = append(out, ccMarker{"file.go:NNN", m})
	}
	return out
}

func findHyphenTrackers(s string) []string {
	var out []string
	for i := 0; i < len(s); i++ {
		if s[i] < 'A' || s[i] > 'Z' {
			continue
		}
		if i > 0 && isWordOrHyphen(s[i-1]) {
			continue
		}
		j := i
		for j < len(s) && s[j] >= 'A' && s[j] <= 'Z' && j-i < 2 {
			j++
		}
		if j == len(s) || s[j] != '-' {
			continue
		}
		k := j + 1
		for k < len(s) && s[k] >= '0' && s[k] <= '9' && k-(j+1) < 3 {
			k++
		}
		if k == j+1 {
			continue
		}
		if k < len(s) && s[k] >= 'a' && s[k] <= 'z' {
			k++
		}
		if k < len(s) && isWordOrHyphen(s[k]) {
			continue
		}
		out = append(out, s[i:k])
		i = k - 1
	}
	return out
}

func findTreeIDsInLine(s string) []string {
	var out []string
	for i := 0; i < len(s); i++ {
		if s[i] < 'A' || s[i] > 'Z' {
			continue
		}
		if i > 0 && isWordOrHyphen(s[i-1]) {
			continue
		}
		// Try hyphenated [A-Z]{1,2}-\d{1,3}[a-z]? or compact [A-Z]{1,3}\d{1,3}[a-z]?
		j := i
		for j < len(s) && s[j] >= 'A' && s[j] <= 'Z' && j-i < 3 {
			j++
		}
		nAlpha := j - i
		k := j
		if k < len(s) && s[k] == '-' && nAlpha <= 2 {
			k++
		}
		dStart := k
		for k < len(s) && s[k] >= '0' && s[k] <= '9' && k-dStart < 3 {
			k++
		}
		if k == dStart {
			continue
		}
		if k < len(s) && s[k] >= 'a' && s[k] <= 'z' {
			k++
		}
		if k < len(s) && isWordOrHyphen(s[k]) {
			continue
		}
		tok := s[i:k]
		if !ccTreeNotID[tok] {
			out = append(out, tok)
		}
		i = k - 1
	}
	return out
}

type treeIDSite struct {
	line int
	id   string
}

func ccTreeIDs(src string) []treeIDSite {
	lines, bl := goCommentBlocks(src)
	var out []treeIDSite
	for _, b := range bl {
		if b[1] >= len(lines) || !ccTreeDeclRe.MatchString(lines[b[1]]) {
			continue
		}
		for k := b[0] - 1; k < b[1]; k++ {
			for _, id := range findTreeIDsInLine(lines[k]) {
				out = append(out, treeIDSite{line: k + 1, id: id})
			}
		}
	}
	return out
}

func ccGit(dir string, args ...string) string {
	cmd := exec.Command("git", args...)
	if dir != "" {
		cmd.Dir = dir
	}
	out, _ := cmd.Output()
	return string(out)
}

func ccRepoRoot() string {
	return strings.TrimSpace(ccGit("", "rev-parse", "--show-toplevel"))
}

func runCommentCensus(args []string) int {
	if len(args) < 1 {
		fmt.Fprintln(os.Stderr, "usage: repotool comment-census <report|diff|tree> [flags]")
		return 2
	}
	switch args[0] {
	case "report":
		return ccCmdReport(args[1:])
	case "diff":
		return ccCmdDiff(args[1:])
	case "tree":
		return ccCmdTree(args[1:])
	default:
		fmt.Fprintf(os.Stderr, "comment-census: unknown subcommand %q\n", args[0])
		return 2
	}
}

func ccIsPublic(pkg string) bool {
	p := pkg + "/"
	for _, ex := range ccPublicExclude {
		if p == ex || strings.HasPrefix(p, ex) || strings.Contains("/"+p, "/"+ex) {
			return false
		}
	}
	return true
}

func ccCmdReport(args []string) int {
	fs := flag.NewFlagSet("comment-census report", flag.ContinueOnError)
	includeTests := fs.Bool("tests", false, "include _test.go files")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	r := ccRepoRoot()
	var files []string
	for _, f := range strings.Fields(ccGit(r, "ls-files", "*.go")) {
		if *includeTests || !strings.HasSuffix(f, "_test.go") {
			files = append(files, f)
		}
	}
	if fs.NArg() > 0 {
		var want []string
		for _, p := range fs.Args() {
			abs, _ := filepath.Abs(p)
			rel, _ := filepath.Rel(r, abs)
			want = append(want, filepath.ToSlash(rel))
		}
		var filtered []string
		for _, f := range files {
			for _, w := range want {
				if f == w || strings.HasPrefix(f, strings.TrimRight(w, "/")+"/") {
					filtered = append(filtered, f)
					break
				}
			}
		}
		files = filtered
	}

	type pkgStats struct {
		files, nonblank, comment, short, shortUnmk, long, longLines, longMk, doc, docMk int
	}
	by := make(map[string]*pkgStats)
	for _, f := range files {
		pkg := filepath.Dir(f)
		if pkg == "" {
			pkg = "."
		}
		raw, err := os.ReadFile(filepath.Join(r, f))
		if err != nil {
			continue
		}
		lines, bl := goCommentBlocks(string(raw))
		st := by[pkg]
		if st == nil {
			st = &pkgStats{}
			by[pkg] = st
		}
		st.files++
		for _, l := range lines {
			if strings.TrimSpace(l) != "" {
				st.nonblank++
			}
		}
		for _, b := range bl {
			n := b[1] - b[0] + 1
			marked := hasBroadMark(strings.Join(lines[b[0]-1:b[1]], " "))
			st.comment += n
			if n <= 3 {
				st.short++
				if !marked {
					st.shortUnmk++
				}
			}
			if n >= 10 {
				st.long++
				st.longLines += n
				if marked {
					st.longMk++
				}
			}
			if b[1] < len(lines) && ccExportedRe.MatchString(lines[b[1]]) {
				st.doc++
				if marked {
					st.docMk++
				}
			}
		}
	}
	pkgs := make([]string, 0, len(by))
	for p := range by {
		pkgs = append(pkgs, p)
	}
	sort.Slice(pkgs, func(i, j int) bool {
		if by[pkgs[i]].comment != by[pkgs[j]].comment {
			return by[pkgs[i]].comment > by[pkgs[j]].comment
		}
		return pkgs[i] < pkgs[j]
	})
	fmt.Printf("%-30s %5s %7s %7s %4s %5s %5s %4s %6s %5s %6s %9s\n",
		"package", "files", "lines", "comment", "%", "1-3", "unmk", "10+", "10+ln", "10+mk", "pubdoc", "pubdoc-mk")
	var tot pkgStats
	for _, p := range pkgs {
		c := by[p]
		pub := ccIsPublic(p)
		name := p
		if len(name) > 30 {
			name = name[:30]
		}
		docS, docMkS := "-", "-"
		if pub {
			docS = strconv.Itoa(c.doc)
			docMkS = strconv.Itoa(c.docMk)
			tot.doc += c.doc
			tot.docMk += c.docMk
		}
		pct := 100 * c.comment / max(c.nonblank, 1)
		fmt.Printf("%-30s %5d %7d %7d %4d %5d %5d %4d %6d %5d %6s %9s\n",
			name, c.files, c.nonblank, c.comment, pct, c.short, c.shortUnmk, c.long, c.longLines, c.longMk, docS, docMkS)
		tot.files += c.files
		tot.nonblank += c.nonblank
		tot.comment += c.comment
		tot.short += c.short
		tot.shortUnmk += c.shortUnmk
		tot.long += c.long
		tot.longLines += c.longLines
		tot.longMk += c.longMk
	}
	fmt.Printf("%-30s %5d %7d %7d %4d %5d %5d %4d %6d %5d %6d %9d\n",
		"TOTAL", tot.files, tot.nonblank, tot.comment, 100*tot.comment/max(tot.nonblank, 1),
		tot.short, tot.shortUnmk, tot.long, tot.longLines, tot.longMk, tot.doc, tot.docMk)
	return 0
}

func ccCmdDiff(args []string) int {
	fs := flag.NewFlagSet("comment-census diff", flag.ContinueOnError)
	baseFlag := fs.String("base", "", "base rev")
	headFlag := fs.String("head", "", "head rev")
	strict := fs.Bool("strict", false, "exit 1 when anything is found")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	base := *baseFlag
	if base == "" {
		base = strings.TrimSpace(ccGit("", "merge-base", "HEAD", "origin/main"))
		if base == "" {
			base = "HEAD~1"
		}
	}
	head := *headFlag
	if head == "" {
		head = "HEAD"
	}

	added := make(map[string]map[int]bool)
	diffOut := ccGit("", "diff", "-U0", "--no-renames", "--diff-filter=AM", base, head, "--", "*.go")
	cur := ""
	for _, ln := range strings.Split(diffOut, "\n") {
		if strings.HasPrefix(ln, "+++ b/") {
			cur = ln[6:]
		} else if strings.HasPrefix(ln, "@@") && cur != "" {
			if m := ccHunkRe.FindStringSubmatch(ln); m != nil {
				start, _ := strconv.Atoi(m[1])
				cnt := 1
				if m[2] != "" {
					cnt, _ = strconv.Atoi(m[2])
				}
				if added[cur] == nil {
					added[cur] = make(map[int]bool)
				}
				for k := start; k < start+cnt; k++ {
					added[cur][k] = true
				}
			}
		}
	}

	paths := make([]string, 0, len(added))
	for p := range added {
		paths = append(paths, p)
	}
	sort.Strings(paths)

	type hit struct {
		path, text string
		line       int
		ms         []ccMarker
	}
	var hits []hit
	for _, p := range paths {
		var src string
		if head == "WORKTREE" {
			raw, _ := os.ReadFile(p)
			src = string(raw)
		} else {
			src = ccGit("", "show", head+":"+p)
		}
		comments := goLineComments(src)
		had := make(map[string]bool)
		for _, text := range goLineComments(ccGit("", "show", base+":"+p)) {
			for _, m := range ccMarkers(text) {
				had[m.tok] = true
			}
		}
		nums := make([]int, 0, len(added[p]))
		for n := range added[p] {
			nums = append(nums, n)
		}
		sort.Ints(nums)
		for _, n := range nums {
			text, ok := comments[n]
			if !ok || isDirective(text) {
				continue
			}
			var ms []ccMarker
			for _, m := range ccMarkers(text) {
				if !had[m.tok] {
					ms = append(ms, m)
				}
			}
			if len(ms) > 0 {
				hits = append(hits, hit{path: p, line: n, text: strings.TrimSpace(text), ms: ms})
			}
		}
	}

	shortBase := base
	if len(shortBase) > 10 {
		shortBase = shortBase[:10]
	}
	if len(hits) == 0 {
		fmt.Printf("comment_census: no history markers in the comments added since %s\n", shortBase)
		return 0
	}
	fmt.Printf("comment_census: WARNING: %d comment line(s) added or changed since %s carry a history marker (CLAUDE.md § \"Code comments\": history goes to the commit message, the measurement or task doc, or docs/code-notes; a marker is fine on a pointer):\n", len(hits), shortBase)
	limit := min(60, len(hits))
	for _, h := range hits[:limit] {
		kindSet := make(map[string]bool)
		for _, m := range h.ms {
			kindSet[m.kind] = true
		}
		var ks []string
		for k := range kindSet {
			ks = append(ks, k)
		}
		sort.Strings(ks)
		txt := h.text
		if len(txt) > 150 {
			txt = txt[:150]
		}
		fmt.Printf("  %s:%d: [%s] %s\n", h.path, h.line, strings.Join(ks, ", "), txt)
	}
	if len(hits) > 60 {
		fmt.Printf("  ... and %d more\n", len(hits)-60)
	}
	if *strict {
		return 1
	}
	return 0
}

func ccCmdTree(args []string) int {
	fs := flag.NewFlagSet("comment-census tree", flag.ContinueOnError)
	update := fs.Bool("update", false, "rewrite the ratchet from the tree (refuses a rise)")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	r := ccRepoRoot()
	found := make(map[string]int)
	sites := make(map[string][]treeIDSite)
	for _, f := range strings.Fields(ccGit(r, "ls-files", "*.go")) {
		if strings.HasSuffix(f, "_test.go") || strings.Contains(f, "testdata/") {
			continue
		}
		raw, err := os.ReadFile(filepath.Join(r, f))
		if err != nil {
			continue
		}
		ids := ccTreeIDs(string(raw))
		if len(ids) > 0 {
			found[f] = len(ids)
			sites[f] = ids
		}
	}
	ratchetPath := filepath.Join(r, ccRatchetRel)
	allow := make(map[string]int)
	if raw, err := os.ReadFile(ratchetPath); err == nil {
		for _, ln := range strings.Split(string(raw), "\n") {
			if idx := strings.IndexByte(ln, '#'); idx >= 0 {
				ln = ln[:idx]
			}
			ln = strings.TrimSpace(ln)
			if ln == "" {
				continue
			}
			fields := strings.Fields(ln)
			if len(fields) >= 2 {
				n, _ := strconv.Atoi(fields[len(fields)-1])
				allow[strings.Join(fields[:len(fields)-1], " ")] = n
			}
		}
	}
	var grown, shrunk []string
	for f, n := range found {
		if n > allow[f] {
			grown = append(grown, f)
		}
	}
	for f, n := range allow {
		if found[f] < n {
			shrunk = append(shrunk, f)
		}
	}
	sort.Strings(grown)
	sort.Strings(shrunk)

	totalIDs := 0
	for _, n := range found {
		totalIDs += n
	}

	if *update {
		if _, err := os.Stat(ratchetPath); err == nil && len(grown) > 0 {
			fmt.Printf("comment_census tree: refusing --update: %d file(s) above the ratchet; the ratchet only shrinks:\n", len(grown))
			for _, f := range grown {
				fmt.Printf("  %s: %d > %d\n", f, found[f], allow[f])
			}
			fmt.Println("VERDICT: RED")
			return 1
		}
		var b strings.Builder
		b.WriteString("# Tracker ids left in exported declarations' doc comments, per file: `<file> <count>` (repotool comment-census tree).\n")
		b.WriteString("# A count may only fall; `go run ./cmd/repotool comment-census tree --update` rewrites it and refuses a rise.\n")
		var keys []string
		for f := range found {
			keys = append(keys, f)
		}
		sort.Strings(keys)
		for _, f := range keys {
			fmt.Fprintf(&b, "%s %d\n", f, found[f])
		}
		if err := os.WriteFile(ratchetPath, []byte(b.String()), 0o644); err != nil {
			fmt.Fprintf(os.Stderr, "comment_census tree: %v\n", err)
			return 1
		}
		fmt.Printf("comment_census tree: wrote %s: %d id(s) in %d file(s)\n", ccRatchetRel, totalIDs, len(found))
		fmt.Println("VERDICT: GREEN")
		return 0
	}

	for _, f := range shrunk {
		fmt.Printf("  can shrink: %s: %d < %d (go run ./cmd/repotool comment-census tree --update)\n", f, found[f], allow[f])
	}
	if len(grown) > 0 {
		fmt.Printf("comment_census tree: %d file(s) carry more tracker ids in exported doc comments than %s allows (replace each id with what it names, CLAUDE.md § \"Code comments\"):\n", len(grown), ccRatchetRel)
		for _, f := range grown {
			var parts []string
			for _, s := range sites[f] {
				parts = append(parts, fmt.Sprintf("%d:%s", s.line, s.id))
			}
			fmt.Printf("  %s: %d > %d: %s\n", f, found[f], allow[f], strings.Join(parts, ", "))
		}
		fmt.Println("VERDICT: RED")
		return 1
	}
	fmt.Printf("comment_census tree: %d tracker id(s) in exported doc comments, %d file(s), none above the ratchet\n", totalIDs, len(found))
	fmt.Println("VERDICT: GREEN")
	return 0
}

func runCommentDiet(args []string) int {
	if len(args) < 1 {
		fmt.Fprintln(os.Stderr, "usage: repotool comment-diet <blocks FILE [MINLEN]|census FILE...|pointers>")
		return 2
	}
	switch args[0] {
	case "blocks":
		if len(args) < 2 {
			fmt.Fprintln(os.Stderr, "usage: repotool comment-diet blocks FILE [MINLEN]")
			return 2
		}
		minLen := 6
		if len(args) >= 3 {
			if n, err := strconv.Atoi(args[2]); err == nil {
				minLen = n
			}
		}
		raw, err := os.ReadFile(args[1])
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		lines, bl := goCommentBlocks(string(raw))
		tot := 0
		for _, b := range bl {
			tot += b[1] - b[0] + 1
		}
		fmt.Printf("%s: %d lines, %d comment lines in %d block(s)\n", args[1], len(lines), tot, len(bl))
		for _, b := range bl {
			n := b[1] - b[0] + 1
			if n < minLen {
				continue
			}
			mark := "  "
			if hasBroadMark(strings.Join(lines[b[0]-1:b[1]], " ")) {
				mark = " H"
			}
			nxt := ""
			for k := b[1]; k < min(b[1]+3, len(lines)); k++ {
				t := strings.TrimSpace(lines[k])
				if t != "" && !strings.HasPrefix(t, "//") {
					if len(t) > 70 {
						t = t[:70]
					}
					nxt = t
					break
				}
			}
			fmt.Printf("%d-%d (%d)%s -> %s\n", b[0], b[1], n, mark, nxt)
		}
		return 0
	case "census":
		tc, tm := 0, 0
		for _, p := range args[1:] {
			raw, err := os.ReadFile(p)
			if err != nil {
				fmt.Fprintln(os.Stderr, err)
				return 1
			}
			lines, bl := goCommentBlocks(string(raw))
			c, m := 0, 0
			for _, b := range bl {
				for k := b[0] - 1; k < b[1]; k++ {
					c++
					if hasBroadMark(lines[k]) {
						m++
					}
				}
			}
			tc += c
			tm += m
			fmt.Printf("%s: %d comment lines, %d with a history marker\n", p, c, m)
		}
		fmt.Printf("total: %d comment lines, %d with a history marker\n", tc, tm)
		return 0
	case "pointers":
		r := ccRepoRoot()
		notes := make(map[string]map[string]bool)
		matches, _ := filepath.Glob(filepath.Join(r, "docs", "code-notes", "*.md"))
		for _, f := range matches {
			raw, err := os.ReadFile(f)
			if err != nil {
				continue
			}
			pkg := strings.TrimSuffix(filepath.Base(f), ".md")
			heads := make(map[string]bool)
			for _, m := range ccH2Re.FindAllStringSubmatch(string(raw), -1) {
				heads[m[1]] = true
			}
			notes[pkg] = heads
		}
		var bad []string
		n := 0
		for _, rel := range strings.Fields(ccGit(r, "ls-files", "*.go")) {
			if rel == "cmd/gate/comments_only_test.go" || rel == "internal/guard/gatehygiene/comments_only_test.go" {
				continue
			}
			raw, err := os.ReadFile(filepath.Join(r, rel))
			if err != nil {
				continue
			}
			for i, line := range strings.Split(string(raw), "\n") {
				idx := strings.Index(line, "//")
				if idx < 0 {
					continue
				}
				for _, m := range ccNotesRefRe.FindAllStringSubmatch(line[idx+2:], -1) {
					pkg, frag, quoted := m[1], m[2], m[3]
					if frag == "" && quoted == "" {
						continue
					}
					n++
					heads := notes[pkg]
					if heads == nil {
						bad = append(bad, fmt.Sprintf("%s:%d: no notes file docs/code-notes/%s.md", rel, i+1, pkg))
						continue
					}
					var ok bool
					want := quoted
					if quoted != "" {
						ok = heads[want]
					} else {
						want = strings.TrimRight(frag, ".,;:)'\"`")
						for h := range heads {
							if want == h {
								ok = true
								break
							}
							if strings.HasPrefix(want, h) && len(want) > len(h) {
								nxt := want[len(h)]
								if !isWordByte(nxt) && nxt != '.' {
									ok = true
									break
								}
							}
						}
					}
					if !ok {
						if len(want) > 60 {
							want = want[:60]
						}
						bad = append(bad, fmt.Sprintf("%s:%d: docs/code-notes/%s.md has no heading %q", rel, i+1, pkg, want))
					}
				}
			}
		}
		fmt.Printf("%d pointer(s) checked, %d unresolved\n", n, len(bad))
		for _, b := range bad {
			fmt.Println("  " + b)
		}
		if len(bad) > 0 {
			return 1
		}
		return 0
	default:
		fmt.Fprintf(os.Stderr, "comment-diet: unknown subcommand %q\n", args[0])
		return 2
	}
}
