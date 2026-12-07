package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"
)

var (
	flakesArtifacts = map[string]string{
		"root-windows":       "root-windows-test-json",
		"root-windows-arm64": "root-windows-arm64-test-json",
	}
	flakesTSRe   = regexp.MustCompile(`^\d{4}-\d\d-\d\dT[\d:.]+Z `)
	flakesANSIRe = regexp.MustCompile(`\x1b\[[0-9;?]*[ -/]*[@-~]`)
	flakesFailRe = regexp.MustCompile(`--- FAIL: (Test[A-Za-z0-9_]+(?:/[^\s"\\]+)?)`)
)

const flakesTailLines = 15

type flakesRun struct {
	ID         int64  `json:"id"`
	RunAttempt int    `json:"run_attempt"`
	HeadSHA    string `json:"head_sha"`
	Event      string `json:"event"`
	HeadBranch string `json:"head_branch"`
}

type flakesJobStep struct {
	Name       string `json:"name"`
	Conclusion string `json:"conclusion"`
}

type flakesJob struct {
	ID         int64           `json:"id"`
	Name       string          `json:"name"`
	Conclusion string          `json:"conclusion"`
	Steps      []flakesJobStep `json:"steps"`
}

type flakesRecord struct {
	Lane                  string   `json:"lane"`
	Run                   int64    `json:"run"`
	Attempt               int      `json:"attempt"`
	SHA                   string   `json:"sha"`
	Event                 string   `json:"event"`
	Branch                string   `json:"branch"`
	FailedStep            *string  `json:"failed_step"`
	Tests                 []string `json:"tests"`
	LogTail               string   `json:"log_tail"`
	RerunPassed           *bool    `json:"rerun_passed"`
	OtherLanesFailedOnSHA []string `json:"other_lanes_failed_on_sha"`
}

func runCIFlakes(args []string) int {
	fs := flag.NewFlagSet("ci-flakes", flag.ContinueOnError)
	repo := fs.String("repo", "", "owner/name")
	hours := fs.Int("hours", 24, "lookback window in hours")
	outDir := fs.String("out", ".", "output directory")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *repo == "" {
		fmt.Fprintln(os.Stderr, "usage: repotool ci-flakes --repo <owner/name> [--hours 24] [--out DIR]")
		return 2
	}
	since := time.Now().UTC().Add(-time.Duration(*hours) * time.Hour).Format("2006-01-02T15:04:05Z")
	runs, err := flakesFetchRuns(*repo, since)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ci-flakes: %v\n", err)
		return 1
	}
	jobs := make(map[[2]int64][]flakesJob)
	for _, r := range runs {
		last := max(r.RunAttempt, 1)
		for a := 1; a <= last; a++ {
			js, err := flakesFetchJobs(*repo, r.ID, a)
			if err != nil {
				fmt.Fprintf(os.Stderr, "ci-flakes: %v\n", err)
				return 1
			}
			jobs[[2]int64{r.ID, int64(a)}] = js
		}
	}
	records := flakesBuildRecords(runs, jobs, flakesTestsFor(*repo))
	md := flakesMarkdown(records, since)
	if err := os.MkdirAll(*outDir, 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "ci-flakes: %v\n", err)
		return 1
	}
	rawJSON, err := json.MarshalIndent(struct {
		Since   string         `json:"since"`
		Runs    int            `json:"runs"`
		Records []flakesRecord `json:"records"`
	}{Since: since, Runs: len(runs), Records: records}, "", " ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "ci-flakes: %v\n", err)
		return 1
	}
	if err := os.WriteFile(filepath.Join(*outDir, "ci-flakes.json"), rawJSON, 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "ci-flakes: %v\n", err)
		return 1
	}
	if err := os.WriteFile(filepath.Join(*outDir, "ci-flakes.md"), []byte(md), 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "ci-flakes: %v\n", err)
		return 1
	}
	if summary := os.Getenv("GITHUB_STEP_SUMMARY"); summary != "" {
		if f, err := os.OpenFile(summary, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644); err == nil {
			_, _ = f.WriteString(md)
			_ = f.Close()
		}
	}
	fmt.Print(md)
	return 0
}

func failedTestsFromTestJSON(text string) []string {
	tests := make(map[string]bool)
	pkgsFailed := make(map[string]bool)
	pkgsWithTest := make(map[string]bool)
	for _, ln := range strings.Split(text, "\n") {
		ln = strings.TrimSpace(ln)
		if !strings.HasPrefix(ln, "{") {
			continue
		}
		var ev struct {
			Action  string `json:"Action"`
			Package string `json:"Package"`
			Test    string `json:"Test"`
		}
		if err := json.Unmarshal([]byte(ln), &ev); err != nil || ev.Action != "fail" {
			continue
		}
		if ev.Test != "" {
			tests[ev.Test] = true
			pkgsWithTest[ev.Package] = true
		} else if ev.Package != "" {
			pkgsFailed[ev.Package] = true
		}
	}
	out := make([]string, 0, len(tests)+len(pkgsFailed))
	for t := range tests {
		out = append(out, t)
	}
	sort.Strings(out)
	var pkgOnly []string
	for p := range pkgsFailed {
		if !pkgsWithTest[p] {
			pkgOnly = append(pkgOnly, p+" (package)")
		}
	}
	sort.Strings(pkgOnly)
	return append(out, pkgOnly...)
}

func failedTestsFromLog(text string) ([]string, string) {
	rawLines := strings.Split(text, "\n")
	lines := make([]string, len(rawLines))
	seen := make(map[string]bool)
	for i, l := range rawLines {
		l = flakesTSRe.ReplaceAllString(l, "")
		l = flakesANSIRe.ReplaceAllString(l, "")
		lines[i] = l
		for _, m := range flakesFailRe.FindAllStringSubmatch(l, -1) {
			seen[m[1]] = true
		}
	}
	if len(seen) > 0 {
		out := make([]string, 0, len(seen))
		for t := range seen {
			out = append(out, t)
		}
		sort.Strings(out)
		return out, ""
	}
	end := len(lines)
	for i, l := range lines {
		if strings.HasPrefix(l, "##[error]") {
			end = i
			break
		}
	}
	start := max(0, end-flakesTailLines)
	stop := min(len(lines), end+1)
	var tail []string
	for _, l := range lines[start:stop] {
		if !strings.HasPrefix(l, "##[") {
			tail = append(tail, l)
		}
	}
	if end < len(lines) {
		tail = append(tail, lines[end])
	}
	return nil, strings.TrimSpace(strings.Join(tail, "\n"))
}

func flakesBuildRecords(runs []flakesRun, jobs map[[2]int64][]flakesJob, testsFor func(flakesRun, flakesJob) ([]string, string)) []flakesRecord {
	failedBySHA := make(map[string]map[string]bool)
	for _, r := range runs {
		last := max(r.RunAttempt, 1)
		for a := 1; a <= last; a++ {
			for _, j := range jobs[[2]int64{r.ID, int64(a)}] {
				if j.Conclusion == "failure" {
					if failedBySHA[r.HeadSHA] == nil {
						failedBySHA[r.HeadSHA] = make(map[string]bool)
					}
					failedBySHA[r.HeadSHA][j.Name] = true
				}
			}
		}
	}
	sortedRuns := append([]flakesRun(nil), runs...)
	sort.Slice(sortedRuns, func(i, j int) bool { return sortedRuns[i].ID < sortedRuns[j].ID })

	out := make([]flakesRecord, 0)
	for _, r := range sortedRuns {
		last := max(r.RunAttempt, 1)
		for a := 1; a <= last; a++ {
			js := append([]flakesJob(nil), jobs[[2]int64{r.ID, int64(a)}]...)
			sort.Slice(js, func(i, j int) bool { return js[i].Name < js[j].Name })
			for _, j := range js {
				if j.Conclusion != "failure" {
					continue
				}
				var later []string
				for b := a + 1; b <= last; b++ {
					for _, x := range jobs[[2]int64{r.ID, int64(b)}] {
						if x.Name == j.Name {
							later = append(later, x.Conclusion)
						}
					}
				}
				var rerunPassed *bool
				if len(later) > 0 {
					passed := false
					for _, c := range later {
						if c == "success" {
							passed = true
							break
						}
					}
					rerunPassed = &passed
				}
				var failedStep *string
				for _, s := range j.Steps {
					if s.Conclusion == "failure" {
						name := s.Name
						failedStep = &name
						break
					}
				}
				tests, tail := testsFor(r, j)
				if tests == nil {
					tests = []string{}
				}
				others := make([]string, 0)
				for lane := range failedBySHA[r.HeadSHA] {
					if lane != j.Name {
						others = append(others, lane)
					}
				}
				sort.Strings(others)
				out = append(out, flakesRecord{
					Lane:                  j.Name,
					Run:                   r.ID,
					Attempt:               a,
					SHA:                   r.HeadSHA,
					Event:                 r.Event,
					Branch:                r.HeadBranch,
					FailedStep:            failedStep,
					Tests:                 tests,
					LogTail:               tail,
					RerunPassed:           rerunPassed,
					OtherLanesFailedOnSHA: others,
				})
			}
		}
	}
	return out
}

func flakesMarkdown(records []flakesRecord, since string) string {
	lines := []string{fmt.Sprintf("### ci failures since %s", since), ""}
	if len(records) == 0 {
		lines = append(lines, "No failed ci job in the window.")
		return strings.Join(lines, "\n") + "\n"
	}
	lines = append(lines,
		"| lane | run (attempt) | sha | event | failing tests or step | re-run passed | other lanes red on sha |",
		"|---|---|---|---|---|---|---|",
	)
	solo := 0
	for _, r := range records {
		var what string
		if len(r.Tests) > 0 {
			n := min(5, len(r.Tests))
			what = strings.Join(r.Tests[:n], ", ")
			if len(r.Tests) > 5 {
				what += fmt.Sprintf(" (+%d)", len(r.Tests)-5)
			}
		} else {
			last := ""
			tailLines := strings.Split(r.LogTail, "\n")
			for i := len(tailLines) - 1; i >= 0; i-- {
				l := tailLines[i]
				if l != "" && !strings.HasPrefix(l, "##[") {
					last = l
					break
				}
			}
			stepName := "?"
			if r.FailedStep != nil && *r.FailedStep != "" {
				stepName = *r.FailedStep
			}
			what = "step: " + stepName
			if last != "" {
				if len(last) > 100 {
					last = last[:100]
				}
				last = strings.ReplaceAll(strings.ReplaceAll(last, "|", "/"), "`", "")
				what += ": `" + last + "`"
			}
		}
		rerun := "not re-run"
		if r.RerunPassed != nil {
			if *r.RerunPassed {
				rerun = "yes"
			} else {
				rerun = "no"
			}
		}
		others := "none (solo)"
		if len(r.OtherLanesFailedOnSHA) > 0 {
			others = strings.Join(r.OtherLanesFailedOnSHA, ", ")
		} else {
			solo++
		}
		shortSHA := r.SHA
		if len(shortSHA) > 9 {
			shortSHA = shortSHA[:9]
		}
		lines = append(lines, fmt.Sprintf("| %s | %d (%d) | %s | %s | %s | %s | %s |",
			r.Lane, r.Run, r.Attempt, shortSHA, r.Event, what, rerun, others))
	}
	lines = append(lines, "", fmt.Sprintf("%d failed job attempts, %d solo (no other lane red on the same sha).", len(records), solo))
	return strings.Join(lines, "\n") + "\n"
}

func flakesFetchRuns(repo, since string) ([]flakesRun, error) {
	var out []flakesRun
	for page := 1; ; page++ {
		raw, err := exec.Command("gh", "api", fmt.Sprintf("repos/%s/actions/workflows/ci.yml/runs?created=%%3E%%3D%s&status=completed&per_page=100&page=%d", repo, since, page)).Output()
		if err != nil {
			return nil, err
		}
		var resp struct {
			WorkflowRuns []flakesRun `json:"workflow_runs"`
		}
		if err := json.Unmarshal(raw, &resp); err != nil {
			return nil, err
		}
		out = append(out, resp.WorkflowRuns...)
		if len(resp.WorkflowRuns) < 100 {
			return out, nil
		}
	}
}

func flakesFetchJobs(repo string, runID int64, attempt int) ([]flakesJob, error) {
	var out []flakesJob
	for page := 1; ; page++ {
		raw, err := exec.Command("gh", "api", fmt.Sprintf("repos/%s/actions/runs/%d/attempts/%d/jobs?per_page=100&page=%d", repo, runID, attempt, page)).Output()
		if err != nil {
			return nil, err
		}
		var resp struct {
			Jobs []flakesJob `json:"jobs"`
		}
		if err := json.Unmarshal(raw, &resp); err != nil {
			return nil, err
		}
		out = append(out, resp.Jobs...)
		if len(resp.Jobs) < 100 {
			return out, nil
		}
	}
}

func flakesTestsFor(repo string) func(flakesRun, flakesJob) ([]string, string) {
	return func(r flakesRun, j flakesJob) ([]string, string) {
		if art, ok := flakesArtifacts[j.Name]; ok {
			if d, err := os.MkdirTemp("", "ci-flakes-*"); err == nil {
				defer os.RemoveAll(d)
				if err := exec.Command("gh", "run", "download", fmt.Sprintf("%d", r.ID), "-R", repo, "-n", art, "-D", d).Run(); err == nil {
					if raw, err := os.ReadFile(filepath.Join(d, "test.json")); err == nil {
						if ts := failedTestsFromTestJSON(string(raw)); len(ts) > 0 {
							return ts, ""
						}
					}
				}
			}
		}
		path := fmt.Sprintf("repos/%s/actions/jobs/%d/logs", repo, j.ID)
		cmd := exec.Command("gh", "api", "--allow-escape-sequences", path)
		out, err := cmd.Output()
		if err != nil {
			if ee, ok := err.(*exec.ExitError); ok && strings.Contains(string(ee.Stderr), "unknown flag") {
				out, err = exec.Command("gh", "api", path).Output()
			}
		}
		if err != nil {
			why := err.Error()
			if ee, ok := err.(*exec.ExitError); ok && len(ee.Stderr) > 0 {
				why = strings.TrimSpace(string(ee.Stderr))
			}
			if len(why) > 200 {
				why = why[:200]
			}
			return nil, fmt.Sprintf("(log unavailable: %s)", why)
		}
		return failedTestsFromLog(string(out))
	}
}
