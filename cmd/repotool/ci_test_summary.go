package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"sort"
	"strconv"
	"strings"
)

type goTestEvent struct {
	Action     string  `json:"Action"`
	Package    string  `json:"Package"`
	Test       *string `json:"Test"`
	Output     string  `json:"Output"`
	Elapsed    float64 `json:"Elapsed"`
	ImportPath *string `json:"ImportPath"`
}

type testKey struct {
	pkg  string
	test string
	has  bool
}

type pkgOutcome struct {
	action  string
	elapsed float64
}

type testTiming struct {
	elapsed float64
	pkg     string
	test    string
}

func runCITestSummary(args []string) int {
	if len(args) < 1 {
		fmt.Fprintln(os.Stderr, "usage: repotool ci-test-summary test.json [--top N]")
		return 2
	}
	path := args[0]
	topN := 30
	for i := 1; i < len(args); i++ {
		if (args[i] == "--top" || args[i] == "-top") && i+1 < len(args) {
			i++
			n, err := strconv.Atoi(args[i])
			if err != nil {
				fmt.Fprintf(os.Stderr, "ci-test-summary: invalid --top %q: %v\n", args[i], err)
				return 2
			}
			topN = n
		}
	}
	f, err := os.Open(path)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ci-test-summary: %v\n", err)
		return 1
	}
	defer f.Close()

	text, hasPkg, nEvents := summarizeTestJSON(f, topN)
	fmt.Println(text)
	if summary := os.Getenv("GITHUB_STEP_SUMMARY"); summary != "" {
		if sf, err := os.OpenFile(summary, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644); err == nil {
			_, _ = sf.WriteString("```\n" + text + "\n```\n")
			_ = sf.Close()
		}
	}
	if !hasPkg {
		fmt.Fprintf(os.Stderr, "::error::%s: %d JSON events but NO package-level result -- the capture recorded nothing; this must not read as green\n", path, nEvents)
		return 1
	}
	return 0
}

func summarizeTestJSON(r io.Reader, topN int) (string, bool, int) {
	buildOut := make(map[string][]string)
	var buildFailed []string
	testOut := make(map[testKey][]string)
	pkgResult := make(map[string]pkgOutcome)
	pkgCached := make(map[string]bool)
	var failedTests [][2]string
	var testElapsed []testTiming
	counts := map[string]int{"pass": 0, "skip": 0, "fail": 0}
	pkgSkips := make(map[string]int)
	var nonJSON []string
	nEvents := 0

	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 64*1024), 16*1024*1024)
	for sc.Scan() {
		line := strings.TrimSuffix(sc.Text(), "\r")
		if line == "" {
			continue
		}
		var e goTestEvent
		if err := json.Unmarshal([]byte(line), &e); err != nil {
			nonJSON = append(nonJSON, line)
			continue
		}
		nEvents++
		if e.ImportPath != nil {
			ip := *e.ImportPath
			switch e.Action {
			case "build-output":
				buildOut[ip] = append(buildOut[ip], e.Output)
			case "build-fail":
				buildFailed = append(buildFailed, ip)
			}
			continue
		}
		hasTest := e.Test != nil
		tName := ""
		if hasTest {
			tName = *e.Test
		}
		switch e.Action {
		case "output":
			k := testKey{pkg: e.Package, test: tName, has: hasTest}
			testOut[k] = append(testOut[k], e.Output)
			if !hasTest && strings.Contains(e.Output, "(cached)") {
				pkgCached[e.Package] = true
			}
		case "pass", "fail", "skip":
			if !hasTest {
				pkgResult[e.Package] = pkgOutcome{action: e.Action, elapsed: e.Elapsed}
			} else {
				if e.Action == "fail" {
					failedTests = append(failedTests, [2]string{e.Package, tName})
				}
				if !strings.Contains(tName, "/") {
					testElapsed = append(testElapsed, testTiming{elapsed: e.Elapsed, pkg: e.Package, test: tName})
					counts[e.Action]++
					if e.Action == "skip" {
						pkgSkips[e.Package]++
					}
				}
			}
		}
	}

	var lines []string
	if len(pkgResult) > 0 {
		longest := 0.0
		for _, res := range pkgResult {
			if res.elapsed > longest {
				longest = res.elapsed
			}
		}
		var cachedShort []string
		for p := range pkgCached {
			cachedShort = append(cachedShort, shortPkg(p))
		}
		sort.Strings(cachedShort)
		cachedNames := "none"
		if len(cachedShort) > 0 {
			cachedNames = strings.Join(cachedShort, ", ")
		}
		lines = append(lines,
			fmt.Sprintf("== TEST STEP: longest package %.0fs of %d packages, %d (cached): %s ==",
				longest, len(pkgResult), len(pkgCached), cachedNames),
			fmt.Sprintf("== TESTS: %d passed, %d skipped, %d failed (top-level) ==",
				counts["pass"], counts["skip"], counts["fail"]),
			"",
		)
	}

	if len(buildFailed) > 0 || len(buildOut) > 0 {
		lines = append(lines, "== BUILD FAILURES ==")
		ips := buildFailed
		if len(ips) == 0 {
			for ip := range buildOut {
				ips = append(ips, ip)
			}
			sort.Strings(ips)
		}
		for _, ip := range ips {
			lines = append(lines, "--- "+ip)
			for _, l := range buildOut[ip] {
				lines = append(lines, strings.TrimRight(l, "\n"))
			}
		}
		lines = append(lines, "")
	}

	if len(failedTests) > 0 {
		lines = append(lines, fmt.Sprintf("== FAILED TESTS (%d) ==", len(failedTests)))
		for _, ft := range failedTests {
			lines = append(lines, fmt.Sprintf("--- FAIL %s %s", shortPkg(ft[0]), ft[1]))
			for _, l := range testOut[testKey{pkg: ft[0], test: ft[1], has: true}] {
				lines = append(lines, strings.TrimRight(l, "\n"))
			}
		}
		lines = append(lines, "")
	}

	pkgs := make([]string, 0, len(pkgResult))
	for p := range pkgResult {
		pkgs = append(pkgs, p)
	}
	sort.Strings(pkgs)
	for _, pkg := range pkgs {
		if pkgResult[pkg].action == "fail" {
			hasFailed := false
			for _, ft := range failedTests {
				if ft[0] == pkg {
					hasFailed = true
					break
				}
			}
			if !hasFailed {
				lines = append(lines, "== PACKAGE FAILED WITHOUT A FAILING TEST: "+shortPkg(pkg)+" ==")
				for _, l := range testOut[testKey{pkg: pkg, has: false}] {
					lines = append(lines, strings.TrimRight(l, "\n"))
				}
				lines = append(lines, "")
			}
		}
	}

	lines = append(lines, "== PACKAGES ==")
	wall, total := 0.0, 0.0
	tags := map[string]string{"pass": "ok  ", "fail": "FAIL", "skip": "skip"}
	for _, pkg := range pkgs {
		res := pkgResult[pkg]
		note := ""
		if pkgCached[pkg] {
			note = " (cached)"
		}
		if s := pkgSkips[pkg]; s > 0 {
			note += fmt.Sprintf(" [%d skipped]", s)
		}
		lines = append(lines, fmt.Sprintf("%s %8.1fs  %s%s", tags[res.action], res.elapsed, shortPkg(pkg), note))
		total += res.elapsed
		if res.elapsed > wall {
			wall = res.elapsed
		}
	}
	lines = append(lines,
		fmt.Sprintf("%d packages, %d cached; sum of package elapsed %.0fs, longest package %.0fs",
			len(pkgResult), len(pkgCached), total, wall),
		"",
	)

	sort.Slice(testElapsed, func(i, j int) bool {
		if testElapsed[i].elapsed != testElapsed[j].elapsed {
			return testElapsed[i].elapsed > testElapsed[j].elapsed
		}
		if testElapsed[i].pkg != testElapsed[j].pkg {
			return testElapsed[i].pkg > testElapsed[j].pkg
		}
		return testElapsed[i].test > testElapsed[j].test
	})
	shown := min(topN, len(testElapsed))
	lines = append(lines, fmt.Sprintf("== SLOWEST %d TOP-LEVEL TESTS (of %d) ==", shown, len(testElapsed)))
	for _, te := range testElapsed[:shown] {
		lines = append(lines, fmt.Sprintf("%8.1fs  %s  %s", te.elapsed, shortPkg(te.pkg), te.test))
	}
	lines = append(lines, "")

	if len(nonJSON) > 0 {
		lines = append(lines, fmt.Sprintf("== %d NON-JSON LINES (older go, or something wrote to stdout) ==", len(nonJSON)))
		limit := min(200, len(nonJSON))
		lines = append(lines, nonJSON[:limit]...)
		lines = append(lines, "")
	}

	return strings.Join(lines, "\n"), len(pkgResult) > 0, nEvents
}

func shortPkg(pkg string) string {
	const prefix = "github.com/townsendmerino/goinfer"
	if pkg == prefix {
		return "."
	}
	if strings.HasPrefix(pkg, prefix+"/") {
		return pkg[len(prefix)+1:]
	}
	return pkg
}
