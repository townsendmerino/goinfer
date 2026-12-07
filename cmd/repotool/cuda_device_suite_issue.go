package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	cdiTailLines = 40
)

var (
	cdiVerdictRe   = regexp.MustCompile(`^VERDICT: (RED|GREEN)\s*$`)
	cdiSuiteLineRe = regexp.MustCompile(`^[a-z]+-device-suite: `)
)

func cdiParseVerdict(lines []string) string {
	for i := len(lines) - 1; i >= 0; i-- {
		if m := cdiVerdictRe.FindStringSubmatch(lines[i]); m != nil {
			return m[1]
		}
	}
	return ""
}

func cdiNamesBlock(lines []string) []string {
	for i := len(lines) - 1; i >= 0; i-- {
		if cdiSuiteLineRe.MatchString(lines[i]) {
			return lines[i:]
		}
	}
	return nil
}

func cdiScrub(text string) string {
	return strings.ReplaceAll(text, "/home/francis", "~")
}

func cdiOpenIssues(gh *ghClient, titlePrefix string) ([]int, error) {
	q := fmt.Sprintf(`"%s" in:title`, strings.TrimSpace(titlePrefix))
	out, err := gh.run("issue", "list", "--state", "open", "--search", q, "--json", "number,title", "--limit", "30")
	if err != nil {
		return nil, err
	}
	var all []ghIssue
	if strings.TrimSpace(out) != "" {
		if err := json.Unmarshal([]byte(out), &all); err != nil {
			return nil, fmt.Errorf("parse gh issue list: %w", err)
		}
	}
	var nums []int
	for _, iss := range all {
		if strings.HasPrefix(iss.Title, titlePrefix) {
			nums = append(nums, iss.Number)
		}
	}
	sort.Sort(sort.Reverse(sort.IntSlice(nums)))
	return nums, nil
}

func cdiStatusBody(box, backend, verdict, sha string, lines []string, now string) string {
	names := cdiNamesBlock(lines)
	return fmt.Sprintf("completed: %s\nbox: %s\nbackend: %s\nverdict: %s\nsha: %s\n\n"+
		"Rewritten by every completed run of the device suite; a run that dies before a verdict leaves it as it was.\n\n```\n%s\n```\n",
		now, box, backend, verdict, sha, strings.Join(names, "\n"))
}

func cdiHeartbeat(gh *ghClient, box, backend, verdict, sha string, lines []string, now string) error {
	title := hbStatusPrefix + box
	q := fmt.Sprintf(`"%s" in:title`, title)
	out, err := gh.run("issue", "list", "--state", "open", "--search", q, "--json", "number,title", "--limit", "30")
	if err != nil {
		return err
	}
	var all []ghIssue
	if strings.TrimSpace(out) != "" {
		if err := json.Unmarshal([]byte(out), &all); err != nil {
			return fmt.Errorf("parse gh issue list: %w", err)
		}
	}
	var nums []int
	for _, iss := range all {
		if iss.Title == title {
			nums = append(nums, iss.Number)
		}
	}
	sort.Ints(nums)
	bodyFile, err := writeTempBodyFile(cdiStatusBody(box, backend, verdict, sha, lines, now))
	if err != nil {
		return err
	}
	defer os.Remove(bodyFile)
	if len(nums) > 0 {
		_, err = gh.run("issue", "edit", strconv.Itoa(nums[0]), "--body-file", bodyFile)
	} else {
		_, err = gh.run("issue", "create", "--title", title, "--body-file", bodyFile)
	}
	return err
}

func cdiBodyFor(sha string, lines []string, name string) string {
	names := cdiNamesBlock(lines)
	if len(names) == 0 {
		names = []string{"(the runner printed no summary)"}
	}
	tail := lines
	if len(tail) > cdiTailLines {
		tail = tail[len(tail)-cdiTailLines:]
	}
	docDir := "cuda-device-suite-2026-10-18"
	if strings.HasPrefix(name, "metal") {
		docDir = "metal-device-suite-2026-11-17"
	}
	body := fmt.Sprintf("Revision `%s` of `origin/main`, run by the device job `%s` with the device present "+
		"(docs/measurements/%s/README.md).\n\n```\n%s\n```\n\nLast %d lines of the log:\n\n```\n%s\n```\n",
		sha, name, docDir, strings.Join(names, "\n"), len(tail), strings.Join(tail, "\n"))
	return cdiScrub(body)
}

func cdiReport(verdict, sha string, lines []string, gh *ghClient, titlePrefix string) (string, error) {
	openNow, err := cdiOpenIssues(gh, titlePrefix)
	if err != nil {
		return "", err
	}
	suiteName := strings.TrimSuffix(titlePrefix, " red on ")
	if verdict == "RED" {
		bodyFile, err := writeTempBodyFile(cdiBodyFor(sha, lines, suiteName))
		if err != nil {
			return "", err
		}
		defer os.Remove(bodyFile)
		if len(openNow) > 0 {
			if _, err := gh.run("issue", "comment", strconv.Itoa(openNow[0]), "--body-file", bodyFile); err != nil {
				return "", err
			}
			return fmt.Sprintf("commented on #%d", openNow[0]), nil
		}
		if _, err := gh.run("issue", "create", "--title", titlePrefix+sha, "--body-file", bodyFile); err != nil {
			return "", err
		}
		return "opened an issue", nil
	}
	var done []string
	for _, n := range openNow {
		comment := fmt.Sprintf("%s is green on `%s`.", suiteName, sha)
		if _, err := gh.run("issue", "close", strconv.Itoa(n), "--comment", comment); err != nil {
			return "", err
		}
		done = append(done, fmt.Sprintf("#%d", n))
	}
	if len(done) > 0 {
		return "closed " + strings.Join(done, ", "), nil
	}
	return "green, nothing open", nil
}

func runCUDADeviceSuiteIssue(args []string) int {
	return runCUDADeviceSuiteIssueWith(args, os.Stdout, cdiParseVerdict)
}

func runCUDADeviceSuiteIssueWith(
	args []string,
	out io.Writer,
	parseVerdictFn func([]string) string,
) int {
	fs := flag.NewFlagSet("cuda-device-suite-issue", flag.ContinueOnError)
	verdictLog := fs.String("verdict-log", "", "path to runner verdict log (required)")
	sha := fs.String("sha", "", "short git sha (required)")
	repo := fs.String("repo", "townsendmerino/goinfer", "GitHub repository owner/name")
	ghBin := fs.String("gh", "gh", "gh binary path")
	box := fs.String("box", "", "also rewrite the standing 'device-suite status: <box>' issue (the run-completed heartbeat)")
	backend := fs.String("backend", "cuda", "cuda or metal: names the red issue and the runner's summary line")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *verdictLog == "" || *sha == "" {
		fmt.Fprintln(os.Stderr, "cuda-device-suite-issue: --verdict-log and --sha are required")
		return 2
	}
	raw, err := os.ReadFile(*verdictLog)
	if err != nil {
		fmt.Fprintf(out, "issue update failed: %v\n", err)
		return 1
	}
	lines := strings.Split(strings.ReplaceAll(string(raw), "\r\n", "\n"), "\n")
	if len(lines) > 0 && lines[len(lines)-1] == "" {
		lines = lines[:len(lines)-1]
	}
	verdict := parseVerdictFn(lines)
	if verdict == "" {
		fmt.Fprintln(out, "no VERDICT line in the log; no issue opened or closed")
		return 2
	}
	gh := &ghClient{bin: *ghBin, repo: *repo}
	titlePrefix := *backend + "-device-suite red on "
	msg, err := cdiReport(verdict, *sha, lines, gh, titlePrefix)
	if err != nil {
		fmt.Fprintf(out, "issue update failed: %v\n", err)
		return 1
	}
	fmt.Fprintf(out, "%s: %s\n", verdict, msg)
	if *box != "" {
		now := time.Now().UTC().Format("2006-01-02T15:04:05Z")
		if err := cdiHeartbeat(gh, *box, *backend, verdict, *sha, lines, now); err != nil {
			fmt.Fprintf(out, "issue update failed: %v\n", err)
			return 1
		}
		fmt.Fprintf(out, "heartbeat written for %s\n", *box)
	}
	return 0
}
