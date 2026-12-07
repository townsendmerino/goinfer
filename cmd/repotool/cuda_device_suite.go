package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	cdsTokenDevice  = "SKIP-DEVICE:"
	cdsTokenHeavy   = "SKIP-HEAVY:"
	cdsTokenAsset   = "SKIP-ASSET:"
	cdsTokenMeasure = "SKIP-MEASURE:"
	cdsProgressS    = 60 * time.Second
)

var (
	cdsOptInTokens       = []string{cdsTokenHeavy, cdsTokenAsset, cdsTokenMeasure}
	cdsDeviceSkipRe      = regexp.MustCompile(`(?i)\bno (?:cuda )?device\b|did not go resident`)
	cdsMetalDeviceSkipRe = regexp.MustCompile(`(?i)\bno (?:(?:cuda|metal|gpu) )?device\b|did not go resident|not resident on metal|\bdevice: |EnableResident:`)
	cdsAssetSkipRe       = regexp.MustCompile(`(?i)GOINFER_HEAVY_TESTS|\bset GOINFER_|\bno [\w .-]*(?:checkpoint|fixture|model|asset)|not found|missing|under ~/models`)
)

type cdsEvent struct {
	Action  string `json:"Action"`
	Package string `json:"Package"`
	Test    string `json:"Test"`
	Output  string `json:"Output"`
}

type cdsTestKey struct {
	pkg  string
	test string
}

type cdsStateFile struct {
	Passed []string `json:"passed"`
}

func cdsHasOptInToken(text string) bool {
	for _, tok := range cdsOptInTokens {
		if strings.Contains(text, tok) {
			return true
		}
	}
	return false
}

func cdsIsDeviceSkip(text, backend string) bool {
	if strings.Contains(text, cdsTokenDevice) {
		return true
	}
	if cdsHasOptInToken(text) {
		return false
	}
	if backend == "cuda" {
		return cdsDeviceSkipRe.MatchString(text)
	}
	return cdsMetalDeviceSkipRe.MatchString(text)
}

func cdsIsAssetSkip(text string) bool {
	if cdsHasOptInToken(text) {
		return true
	}
	if strings.Contains(text, cdsTokenDevice) {
		return false
	}
	return cdsAssetSkipRe.MatchString(text)
}

func cdsClassifyNewSkips(
	status map[cdsTestKey]string,
	out map[cdsTestKey][]string,
	prevPassed map[string]bool,
	deviceSkipSet map[string]bool,
) (newSkips, badNewSkips []string) {
	keys := make([]cdsTestKey, 0, len(status))
	for k := range status {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].pkg != keys[j].pkg {
			return keys[i].pkg < keys[j].pkg
		}
		return keys[i].test < keys[j].test
	})
	for _, k := range keys {
		name := k.pkg + "." + k.test
		if status[k] == "skip" && prevPassed[name] && !deviceSkipSet[name] {
			newSkips = append(newSkips, name)
			if !cdsIsAssetSkip(strings.Join(out[k], "")) {
				badNewSkips = append(badNewSkips, name)
			}
		}
	}
	return newSkips, badNewSkips
}

func cdsNextState(events []cdsEvent, prevPassed map[string]bool) cdsStateFile {
	out := make(map[cdsTestKey][]string)
	status := make(map[cdsTestKey]string)
	for _, e := range events {
		k := cdsTestKey{pkg: e.Package, test: e.Test}
		if e.Action == "output" && k.test != "" {
			out[k] = append(out[k], e.Output)
		} else if (e.Action == "pass" || e.Action == "fail" || e.Action == "skip") && k.test != "" {
			status[k] = e.Action
		}
	}
	_, bad := cdsClassifyNewSkips(status, out, prevPassed, nil)
	ran := make(map[string]bool, len(status))
	nextSet := make(map[string]bool)
	for k, s := range status {
		name := k.pkg + "." + k.test
		ran[name] = true
		if s == "pass" {
			nextSet[name] = true
		}
	}
	for name := range prevPassed {
		if !ran[name] {
			nextSet[name] = true
		}
	}
	for _, name := range bad {
		nextSet[name] = true
	}
	passed := make([]string, 0, len(nextSet))
	for name := range nextSet {
		passed = append(passed, name)
	}
	sort.Strings(passed)
	return cdsStateFile{Passed: passed}
}

func cdsJudge(
	events []cdsEvent,
	exitCode int,
	tail []string,
	backend string,
	prevPassed map[string]bool,
) (bool, []string) {
	return cdsJudgeWith(events, exitCode, tail, backend, prevPassed, cdsIsDeviceSkip)
}

func cdsJudgeWith(
	events []cdsEvent,
	exitCode int,
	tail []string,
	backend string,
	prevPassed map[string]bool,
	deviceSkipFn func(text, backend string) bool,
) (bool, []string) {
	out := make(map[cdsTestKey][]string)
	status := make(map[cdsTestKey]string)
	var pkgFailed []string
	for _, e := range events {
		k := cdsTestKey{pkg: e.Package, test: e.Test}
		switch e.Action {
		case "output":
			if k.test != "" {
				out[k] = append(out[k], e.Output)
			}
		case "pass", "fail", "skip":
			if k.test != "" {
				status[k] = e.Action
			} else if e.Action == "fail" {
				pkgFailed = append(pkgFailed, k.pkg)
			}
		}
	}

	var failed, deviceSkips, otherSkips []string
	passed := 0
	deviceSkipSet := make(map[string]bool)
	for k, s := range status {
		name := k.pkg + "." + k.test
		switch s {
		case "fail":
			failed = append(failed, name)
		case "pass":
			passed++
		case "skip":
			if deviceSkipFn(strings.Join(out[k], ""), backend) {
				deviceSkips = append(deviceSkips, name)
				deviceSkipSet[name] = true
			} else {
				otherSkips = append(otherSkips, name)
			}
		}
	}
	sort.Strings(failed)
	sort.Strings(deviceSkips)

	newSkips, badNewSkips := cdsClassifyNewSkips(status, out, prevPassed, deviceSkipSet)
	badSet := make(map[string]bool, len(badNewSkips))
	for _, n := range badNewSkips {
		badSet[n] = true
	}
	var assetNewSkips []string
	for _, n := range newSkips {
		if !badSet[n] {
			assetNewSkips = append(assetNewSkips, n)
		}
	}

	pkgFailedSet := make(map[string]bool, len(pkgFailed))
	for _, p := range pkgFailed {
		pkgFailedSet[p] = true
	}
	uniquePkgFailed := make([]string, 0, len(pkgFailedSet))
	for p := range pkgFailedSet {
		uniquePkgFailed = append(uniquePkgFailed, p)
	}
	sort.Strings(uniquePkgFailed)

	red := len(failed) > 0 || len(pkgFailed) > 0 || len(deviceSkips) > 0 || len(badNewSkips) > 0 || exitCode != 0 || passed == 0
	var lines []string
	if exitCode != 0 && len(failed) == 0 && len(pkgFailed) == 0 {
		lines = append(lines, fmt.Sprintf("go test exited %d with no failed test in its output; its last lines:", exitCode))
		start := max(0, len(tail)-10)
		lines = append(lines, tail[start:]...)
	}
	lines = append(lines, fmt.Sprintf("%s-device-suite: %d passed, %d failed, %d device skips, %d other skips, %d failed package(s)",
		backend, passed, len(failed), len(deviceSkips), len(otherSkips), len(pkgFailed)))
	if passed == 0 {
		lines = append(lines, "RED: no test passed, so nothing ran")
	}

	type section struct {
		title string
		names []string
	}
	sections := []section{
		{"FAILED TESTS", failed},
		{"DEVICE SKIPS (a skip is a failure here)", deviceSkips},
		{"FAILED PACKAGES", uniquePkgFailed},
		{"NEW SKIPS, passed last time, skipped now for a reason that is not an asset or an opt-in (a skip is a failure here)", badNewSkips},
		{"NEW SKIPS, asset or opt-in wording (counted, not red)", assetNewSkips},
	}
	for _, sec := range sections {
		if len(sec.names) == 0 {
			continue
		}
		lines = append(lines, fmt.Sprintf("%s (%d):", sec.title, len(sec.names)))
		limit := min(40, len(sec.names))
		for _, n := range sec.names[:limit] {
			lines = append(lines, "  "+n)
		}
		if len(sec.names) > 40 {
			lines = append(lines, fmt.Sprintf("  ... and %d more (the raw log has them)", len(sec.names)-40))
		}
	}
	if red {
		lines = append(lines, "VERDICT: RED")
	} else {
		lines = append(lines, "VERDICT: GREEN")
	}
	return red, lines
}

func runCUDADeviceSuite(args []string) int {
	return runCUDADeviceSuiteWith(args, os.Stdout)
}

func runCUDADeviceSuiteWith(args []string, out io.Writer) int {
	fs := flag.NewFlagSet("cuda-device-suite", flag.ContinueOnError)
	cwd := fs.String("cwd", ".", "working directory for the command")
	statePath := fs.String("state", "", "JSON file of names that passed last run")
	backend := fs.String("backend", "cuda", "backend name: cuda or metal")
	rawPath := fs.String("raw", "", "write the command's output here, verbatim")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *backend != "cuda" && *backend != "metal" {
		fmt.Fprintf(os.Stderr, "cuda-device-suite: unsupported --backend %q (must be cuda or metal)\n", *backend)
		return 2
	}
	cmdArgs := fs.Args()
	if len(cmdArgs) > 0 && cmdArgs[0] == "--" {
		cmdArgs = cmdArgs[1:]
	}
	if len(cmdArgs) == 0 {
		fmt.Fprintln(os.Stderr, "cuda-device-suite: no command")
		return 2
	}

	t0 := time.Now()
	cmd := exec.Command(cmdArgs[0], cmdArgs[1:]...)
	cmd.Dir = *cwd
	pr, pw, err := os.Pipe()
	if err != nil {
		fmt.Fprintf(os.Stderr, "cuda-device-suite: pipe: %v\n", err)
		return 1
	}
	cmd.Stdout = pw
	cmd.Stderr = pw
	if err := cmd.Start(); err != nil {
		pr.Close()
		pw.Close()
		fmt.Fprintf(os.Stderr, "cuda-device-suite: start: %v\n", err)
		return 1
	}
	pw.Close()

	var rawFile *os.File
	if *rawPath != "" {
		rawFile, err = os.Create(*rawPath)
		if err != nil {
			pr.Close()
			_ = cmd.Wait()
			fmt.Fprintf(os.Stderr, "cuda-device-suite: create raw log: %v\n", err)
			return 1
		}
		defer rawFile.Close()
	}

	var mu sync.Mutex
	doneCount := 0
	lastTest := ""
	stopCh := make(chan struct{})
	go func() {
		ticker := time.NewTicker(cdsProgressS)
		defer ticker.Stop()
		for {
			select {
			case <-stopCh:
				return
			case <-ticker.C:
				mu.Lock()
				d, l := doneCount, lastTest
				mu.Unlock()
				fmt.Fprintf(out, "... %s-device-suite: %.0fs elapsed, %d tests finished, last: %s\n",
					*backend, time.Since(t0).Seconds(), d, l)
			}
		}
	}()

	var events []cdsEvent
	var tail []string
	reader := bufio.NewReaderSize(pr, 256*1024)
	for {
		line, readErr := reader.ReadString('\n')
		if len(line) > 0 {
			if rawFile != nil {
				_, _ = rawFile.WriteString(line)
			}
			var e cdsEvent
			if json.Unmarshal([]byte(line), &e) == nil && (e.Action != "" || e.Package != "" || e.Test != "") {
				events = append(events, e)
				if (e.Action == "pass" || e.Action == "fail" || e.Action == "skip") && e.Test != "" {
					mu.Lock()
					doneCount++
					lastTest = e.Test
					mu.Unlock()
					if e.Action == "fail" {
						fmt.Fprintf(out, "--- FAIL: %s.%s\n", e.Package, e.Test)
					}
				}
			} else {
				tail = append(tail, strings.TrimRight(line, "\r\n"))
				if len(tail) > 50 {
					tail = tail[len(tail)-50:]
				}
			}
		}
		if readErr != nil {
			break
		}
	}
	pr.Close()

	waitErr := cmd.Wait()
	close(stopCh)
	rc := 0
	if waitErr != nil {
		if ee, ok := waitErr.(*exec.ExitError); ok {
			rc = ee.ExitCode()
		} else {
			rc = 1
		}
	}

	var prevPassed map[string]bool
	if *statePath != "" {
		if raw, err := os.ReadFile(*statePath); err == nil {
			var sf cdsStateFile
			if json.Unmarshal(raw, &sf) == nil {
				prevPassed = make(map[string]bool, len(sf.Passed))
				for _, n := range sf.Passed {
					prevPassed[n] = true
				}
			}
		}
	}

	red, lines := cdsJudge(events, rc, tail, *backend, prevPassed)
	if *statePath != "" {
		anyPass := false
		for _, e := range events {
			if e.Action == "pass" && e.Test != "" {
				anyPass = true
				break
			}
		}
		if anyPass {
			if b, err := json.Marshal(cdsNextState(events, prevPassed)); err == nil {
				_ = os.WriteFile(*statePath, b, 0o644)
			}
		}
	}
	fmt.Fprintf(out, "finished in %.0fs\n", time.Since(t0).Seconds())
	fmt.Fprintln(out, strings.Join(lines, "\n"))
	if red {
		return 1
	}
	return 0
}
