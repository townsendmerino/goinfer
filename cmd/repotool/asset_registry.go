package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

type assetEntry struct {
	Env        string   `json:"env"`
	Kind       string   `json:"kind"`
	MinBytes   int64    `json:"min_bytes"`
	Members    []string `json:"members"`
	MembersAny []string `json:"members_any"`
	Candidates []string `json:"candidates"`
}

type assetRegistryFile struct {
	Assets []assetEntry `json:"assets"`
}

func assetModelsRoot() string {
	if v := os.Getenv("GOINFER_MODELS"); v != "" {
		return v
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, "models")
}

func assetExpand(root, cand string) string {
	if strings.HasPrefix(cand, "$REPO/") {
		return filepath.Join(root, strings.TrimPrefix(cand, "$REPO/"))
	}
	if strings.HasPrefix(cand, "$MODELS/") {
		return filepath.Join(assetModelsRoot(), strings.TrimPrefix(cand, "$MODELS/"))
	}
	return cand
}

func assetSatisfies(a assetEntry, p string) (bool, string) {
	kind := a.Kind
	if kind == "" {
		kind = "file"
	}
	st, err := os.Stat(p)
	if err != nil {
		return false, "does not exist"
	}
	switch kind {
	case "file":
		if st.IsDir() {
			return false, "is a DIRECTORY, but this asset is a file"
		}
		if !st.Mode().IsRegular() {
			return false, "exists but is not a regular file"
		}
		minBytes := a.MinBytes
		if minBytes == 0 {
			minBytes = 1
		}
		if st.Size() < minBytes {
			return false, fmt.Sprintf("only %d bytes (min_bytes %d) — a stub or a truncated copy", st.Size(), minBytes)
		}
		return true, ""
	case "dir":
		if !st.IsDir() {
			return false, "is not a directory"
		}
		var missing []string
		for _, m := range a.Members {
			if _, err := os.Stat(filepath.Join(p, m)); err != nil {
				missing = append(missing, m)
			}
		}
		if len(missing) > 0 {
			return false, "directory exists but is missing " + strings.Join(missing, ", ")
		}
		if len(a.MembersAny) > 0 {
			found := false
			for _, m := range a.MembersAny {
				if _, err := os.Stat(filepath.Join(p, m)); err == nil {
					found = true
					break
				}
			}
			if !found {
				return false, "directory exists but has none of " + strings.Join(a.MembersAny, ", ")
			}
		}
		return true, ""
	default:
		return false, fmt.Sprintf("unknown kind %q in the registry", kind)
	}
}

func assetResolve(root string, a assetEntry) (path string, ok bool, source, reason string) {
	if cur := os.Getenv(a.Env); cur != "" {
		good, why := assetSatisfies(a, cur)
		if good {
			return cur, true, "env", ""
		}
		return "", false, "env!!", why
	}
	var tried []string
	for _, c := range a.Candidates {
		p := assetExpand(root, c)
		good, why := assetSatisfies(a, p)
		if good {
			return p, true, "resolved", ""
		}
		tried = append(tried, fmt.Sprintf("%s (%s)", p, why))
	}
	if len(tried) == 0 {
		return "", false, "NOT FOUND", "no candidates in the registry"
	}
	return "", false, "NOT FOUND", strings.Join(tried, "; ")
}

func assetLoad(root string) ([]assetEntry, error) {
	raw, err := os.ReadFile(filepath.Join(root, "testdata", "assets.json"))
	if err != nil {
		return nil, err
	}
	var rf assetRegistryFile
	if err := json.Unmarshal(raw, &rf); err != nil {
		return nil, err
	}
	return rf.Assets, nil
}

func assetCmdPreflight(root string, args []string, out io.Writer) int {
	fs := flag.NewFlagSet("asset-registry preflight", flag.ContinueOnError)
	exportTo := fs.String("export-to", "", "write export VAR=path lines to this file")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	assets, err := assetLoad(root)
	if err != nil {
		fmt.Fprintf(os.Stderr, "asset-registry: %v\n", err)
		return 1
	}
	var exports []string
	miss := 0
	fmt.Fprintf(out, "== asset preflight — %d registered asset(s), models root %s ==\n", len(assets), assetModelsRoot())
	fmt.Fprintln(out, "   predicate: testdata/assets.json (kind/members/min_bytes) — the SAME one the gates apply")
	for _, e := range assets {
		path, ok, src, why := assetResolve(root, e)
		shown := path
		if !ok {
			if cur := os.Getenv(e.Env); cur != "" {
				shown = cur
			} else {
				shown = "—"
			}
		}
		fmt.Fprintf(out, "   %-28s %-9s %s\n", e.Env, src, shown)
		if ok {
			quoted, _ := json.Marshal(path)
			exports = append(exports, fmt.Sprintf("export %s=%s", e.Env, string(quoted)))
		} else {
			miss++
			for _, part := range strings.Split(why, "; ") {
				if part != "" {
					fmt.Fprintf(out, "   %-28s %-9s   ^ %s\n", "", "", part)
				}
			}
		}
	}
	if miss > 0 {
		fmt.Fprintf(out, "   ^^ %d of %d UNRESOLVED — the gates needing them will skip, and a skip is\n", miss, len(assets))
		fmt.Fprintln(out, "      reported as a blocker. Fix the path above rather than reading the blocker list as a")
		fmt.Fprintln(out, "      tree defect.")
	} else {
		fmt.Fprintf(out, "   all %d registered assets resolved — a blocker below is about the TREE, not the invocation\n", len(assets))
	}
	if *exportTo != "" {
		content := ""
		if len(exports) > 0 {
			content = strings.Join(exports, "\n") + "\n"
		}
		if err := os.WriteFile(*exportTo, []byte(content), 0o644); err != nil {
			fmt.Fprintf(os.Stderr, "asset-registry: write %s: %v\n", *exportTo, err)
			return 1
		}
	}
	return 0
}

func assetCmdCheck(root string, args []string, out, errOut io.Writer) int {
	fs := flag.NewFlagSet("asset-registry check", flag.ContinueOnError)
	envName := fs.String("env", "", "registry env var name (required)")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *envName == "" {
		fmt.Fprintln(errOut, "asset-registry check: --env is required")
		return 2
	}
	assets, err := assetLoad(root)
	if err != nil {
		fmt.Fprintf(errOut, "asset-registry: %v\n", err)
		return 1
	}
	for _, e := range assets {
		if e.Env == *envName {
			path, ok, src, why := assetResolve(root, e)
			if ok {
				fmt.Fprintln(out, path)
				return 0
			}
			fmt.Fprintf(errOut, "%s: %s — %s\n", *envName, src, why)
			return 1
		}
	}
	fmt.Fprintf(errOut, "%s: not in the registry (%s)\n", *envName, filepath.Join(root, "testdata", "assets.json"))
	return 2
}

func assetCmdList(root string, out io.Writer) int {
	assets, err := assetLoad(root)
	if err != nil {
		fmt.Fprintf(os.Stderr, "asset-registry: %v\n", err)
		return 1
	}
	for _, e := range assets {
		fmt.Fprintln(out, e.Env)
	}
	return 0
}

type assetVerdictJSON struct {
	OK     bool    `json:"ok"`
	Path   *string `json:"path"`
	Reason string  `json:"reason"`
	Source string  `json:"source"`
}

func assetCmdVerdicts(root string, out io.Writer) int {
	assets, err := assetLoad(root)
	if err != nil {
		fmt.Fprintf(os.Stderr, "asset-registry: %v\n", err)
		return 1
	}
	res := make(map[string]assetVerdictJSON, len(assets))
	for _, e := range assets {
		path, ok, src, why := assetResolve(root, e)
		var p *string
		if ok {
			p = &path
		}
		res[e.Env] = assetVerdictJSON{
			OK:     ok,
			Path:   p,
			Reason: why,
			Source: src,
		}
	}
	b, err := json.MarshalIndent(res, "", "  ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "asset-registry: %v\n", err)
		return 1
	}
	fmt.Fprintln(out, string(b))
	return 0
}

const (
	assetPathCall   = `os\.(?:Stat|Open|OpenFile|ReadFile|ReadDir|Lstat)|Load|LoadModel|filepath\.(?:Join|Abs|Dir|Glob)`
	assetPathWindow = 12
)

var (
	assetEnvPat  = regexp.MustCompile(`os\.Getenv\("(GOINFER_[A-Z0-9_]+)"\)`)
	assetBindPat = regexp.MustCompile(`\b([A-Za-z_]\w*)\s*:?=\s*os\.Getenv\("(GOINFER_[A-Z0-9_]+)"\)`)
)

func assetCmdCensus(root string, out io.Writer) int {
	assets, err := assetLoad(root)
	if err != nil {
		fmt.Fprintf(os.Stderr, "asset-registry: %v\n", err)
		return 1
	}
	registered := make(map[string]bool, len(assets))
	for _, e := range assets {
		registered[e.Env] = true
	}

	found := make(map[string]map[string]bool)
	verdicts := make(map[string]map[string]bool)
	addVerdict := func(v, kind string) {
		if verdicts[v] == nil {
			verdicts[v] = make(map[string]bool)
		}
		verdicts[v][kind] = true
	}

	var testFiles []string
	_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			return nil
		}
		if strings.HasSuffix(d.Name(), "_test.go") && !strings.Contains(filepath.ToSlash(p), "/testdata/") {
			testFiles = append(testFiles, p)
		}
		return nil
	})
	sort.Strings(testFiles)

	for _, f := range testFiles {
		raw, err := os.ReadFile(f)
		if err != nil {
			continue
		}
		rel, _ := filepath.Rel(root, f)
		rel = filepath.ToSlash(rel)
		lines := strings.Split(strings.ReplaceAll(string(raw), "\r\n", "\n"), "\n")
		for i, ln := range lines {
			for _, m := range assetEnvPat.FindAllStringSubmatch(ln, -1) {
				v := m[1]
				if found[v] == nil {
					found[v] = make(map[string]bool)
				}
				found[v][rel] = true
				bm := assetBindPat.FindStringSubmatch(ln)
				if bm == nil || bm[2] != v || bm[1] == "_" {
					cmpPat := regexp.MustCompile(`Getenv\("` + regexp.QuoteMeta(v) + `"\)\s*[!=]=`)
					if cmpPat.MatchString(ln) {
						addVerdict(v, "switch")
					} else {
						addVerdict(v, "unclassified")
					}
					continue
				}
				ident := bm[1]
				end := min(len(lines), i+assetPathWindow)
				win := lines[i:end]
				flows := regexp.MustCompile(`\b(?:` + assetPathCall + `)\([^)]*\b` + regexp.QuoteMeta(ident) + `\b`)
				isPath := false
				for _, x := range win {
					if flows.MatchString(x) {
						isPath = true
						break
					}
				}
				if isPath {
					addVerdict(v, "path")
					continue
				}
				identRe := regexp.MustCompile(`\b` + regexp.QuoteMeta(ident) + `\b`)
				cmpish := regexp.MustCompile(`\b` + regexp.QuoteMeta(ident) + `\b\s*[!=]=|strconv\.\w+\(\s*` + regexp.QuoteMeta(ident))
				var uses []string
				for _, x := range win[1:] {
					if identRe.MatchString(x) {
						uses = append(uses, x)
					}
				}
				allCmp := len(uses) > 0
				for _, x := range uses {
					if !cmpish.MatchString(x) {
						allCmp = false
						break
					}
				}
				if allCmp {
					addVerdict(v, "switch")
				} else {
					addVerdict(v, "unclassified")
				}
			}
		}
	}

	verdictOf := func(v string) string {
		s := verdicts[v]
		if s == nil {
			return "unclassified"
		}
		if s["path"] {
			return "path"
		}
		if len(s) == 1 && s["switch"] {
			return "switch"
		}
		return "unclassified"
	}

	universe := make(map[string]bool)
	for v := range found {
		universe[v] = true
	}
	for v := range registered {
		universe[v] = true
	}

	var pathVars, switchVars, unkVars, regVars []string
	for v := range universe {
		if registered[v] {
			regVars = append(regVars, v)
			continue
		}
		switch verdictOf(v) {
		case "path":
			pathVars = append(pathVars, v)
		case "switch":
			switchVars = append(switchVars, v)
		default:
			unkVars = append(unkVars, v)
		}
	}
	sort.Strings(pathVars)
	sort.Strings(switchVars)
	sort.Strings(unkVars)
	sort.Strings(regVars)

	fmt.Fprintf(out, "asset registry census — %d GOINFER_* asset-candidate vars (read by a test, or registered, or both): %d REGISTERED, %d PATH-SHAPED unregistered, %d switch/scalar, %d UNCLASSIFIED\n",
		len(universe), len(regVars), len(pathVars), len(switchVars), len(unkVars))
	fmt.Fprintf(out, "  Classified by USE, not by name, following the identifier the value is bound to for %d lines (PATH_CALL in this script).\n", assetPathWindow)
	fmt.Fprintln(out, "  UNCLASSIFIED is a real answer, not a leftover: the value goes somewhere this rule cannot")
	fmt.Fprintln(out, "  follow, so whether a presence predicate applies to it is UNKNOWN rather than 'no'.")
	fmt.Fprintln(out)
	fmt.Fprintln(out, "PATH-SHAPED BUT UNREGISTERED — each is a gate deciding asset presence its own way, which is")
	fmt.Fprintln(out, "exactly the condition the registry removes for the ten it covers:")
	for _, k := range pathVars {
		files := sortedKeys(found[k])
		suffix := ""
		if len(files) > 1 {
			suffix = fmt.Sprintf(" (+%d more)", len(files)-1)
		}
		fmt.Fprintf(out, "  %-34s %s%s\n", k, files[0], suffix)
	}
	fmt.Fprintln(out)
	fmt.Fprintln(out, "UNCLASSIFIED — the rule could not tell. Some of these ARE assets (GOINFER_SERVE_MODEL is a")
	fmt.Fprintln(out, ".gguf path that flows into a struct field, never into a filesystem call):")
	for _, k := range unkVars {
		files := sortedKeys(found[k])
		suffix := ""
		if len(files) > 1 {
			suffix = fmt.Sprintf(" (+%d more)", len(files)-1)
		}
		fmt.Fprintf(out, "  %-34s %s%s\n", k, files[0], suffix)
	}
	fmt.Fprintln(out)
	fmt.Fprintf(out, "REGISTERED (%d): %s\n", len(regVars), strings.Join(regVars, ", "))
	fmt.Fprintln(out)
	fmt.Fprintf(out, "SWITCH/SCALAR (%d): %s\n", len(switchVars), strings.Join(switchVars, ", "))
	return 0
}

func sortedKeys(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func runAssetRegistry(args []string) int {
	return runAssetRegistryWith(ccRepoRoot(), args, os.Stdout, os.Stderr)
}

func runAssetRegistryWith(root string, args []string, out, errOut io.Writer) int {
	if len(args) == 0 {
		fmt.Fprintln(errOut, "usage: repotool asset-registry <preflight|check|list|verdicts|census> [args...]")
		return 2
	}
	sub := args[0]
	rest := args[1:]
	switch sub {
	case "preflight":
		return assetCmdPreflight(root, rest, out)
	case "check":
		return assetCmdCheck(root, rest, out, errOut)
	case "list":
		return assetCmdList(root, out)
	case "verdicts":
		return assetCmdVerdicts(root, out)
	case "census":
		return assetCmdCensus(root, out)
	default:
		fmt.Fprintf(errOut, "asset-registry: unknown subcommand %q\n", sub)
		return 2
	}
}
