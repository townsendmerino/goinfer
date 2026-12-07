package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	hbStatusPrefix = "device-suite status: "
	hbStalePrefix  = "device-suite heartbeat stale: "
)

var (
	hbDefaultExpect = []string{"nobara", "mac"}
	hbCompletedRe   = regexp.MustCompile(`(?m)^completed: (\S+)\s*$`)
)

type stringSliceFlag []string

func (s *stringSliceFlag) String() string { return strings.Join(*s, ",") }
func (s *stringSliceFlag) Set(v string) error {
	*s = append(*s, v)
	return nil
}

type ghIssue struct {
	Number int    `json:"number"`
	Title  string `json:"title"`
	Body   string `json:"body"`
}

type ghClient struct {
	bin  string
	repo string
}

func (g *ghClient) run(args ...string) (string, error) {
	full := append(append([]string(nil), args...), "--repo", g.repo)
	cmd := exec.Command(g.bin, full...)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if len(msg) > 300 {
			msg = msg[:300]
		}
		head := strings.Join(args[:min(2, len(args))], " ")
		return "", fmt.Errorf("gh %s failed: %s", head, msg)
	}
	return stdout.String(), nil
}

func (g *ghClient) issues(prefix string) ([]ghIssue, error) {
	q := fmt.Sprintf(`"%s" in:title`, strings.TrimSpace(prefix))
	out, err := g.run("issue", "list", "--state", "open", "--search", q, "--json", "number,title,body", "--limit", "50")
	if err != nil {
		return nil, err
	}
	var all []ghIssue
	if strings.TrimSpace(out) != "" {
		if err := json.Unmarshal([]byte(out), &all); err != nil {
			return nil, fmt.Errorf("parse gh issue list: %w", err)
		}
	}
	var matched []ghIssue
	for _, iss := range all {
		if strings.HasPrefix(iss.Title, prefix) {
			matched = append(matched, iss)
		}
	}
	return matched, nil
}

func writeTempBodyFile(text string) (string, error) {
	f, err := os.CreateTemp("", "repotool-body-*.md")
	if err != nil {
		return "", err
	}
	name := f.Name()
	if _, err := f.WriteString(text); err != nil {
		f.Close()
		os.Remove(name)
		return "", err
	}
	if err := f.Close(); err != nil {
		os.Remove(name)
		return "", err
	}
	return name, nil
}

func hbParseTime(s string) (time.Time, error) {
	return time.Parse("2006-01-02T15:04:05Z", s)
}

func hbCompletedAt(body string) (time.Time, bool) {
	m := hbCompletedRe.FindStringSubmatch(body)
	if m == nil {
		return time.Time{}, false
	}
	t, err := hbParseTime(m[1])
	if err != nil {
		return time.Time{}, false
	}
	return t, true
}

type hbBoxResult struct {
	box   string
	fresh bool
	text  string
}

func hbJudge(statusIssues []ghIssue, expect []string, now time.Time, maxAgeH float64) []hbBoxResult {
	newest := make(map[string]time.Time)
	for _, iss := range statusIssues {
		if !strings.HasPrefix(iss.Title, hbStatusPrefix) {
			continue
		}
		t, ok := hbCompletedAt(iss.Body)
		if !ok {
			continue
		}
		box := strings.TrimPrefix(iss.Title, hbStatusPrefix)
		if prev, exists := newest[box]; !exists || t.After(prev) {
			newest[box] = t
		}
	}
	res := make([]hbBoxResult, 0, len(expect))
	for _, box := range expect {
		t, ok := newest[box]
		if !ok {
			res = append(res, hbBoxResult{
				box:   box,
				fresh: false,
				text:  fmt.Sprintf("no completed run on record for %s: no `%s%s` issue with a `completed:` line", box, hbStatusPrefix, box),
			})
			continue
		}
		age := now.Sub(t).Hours()
		res = append(res, hbBoxResult{
			box:   box,
			fresh: age <= maxAgeH,
			text:  fmt.Sprintf("%s: last completed run %s UTC, %.1f h ago (limit %g h)", box, t.UTC().Format("2006-01-02 15:04"), age, maxAgeH),
		})
	}
	return res
}

func hbAct(gh *ghClient, results []hbBoxResult) error {
	staleList, err := gh.issues(hbStalePrefix)
	if err != nil {
		return err
	}
	sort.Slice(staleList, func(i, j int) bool { return staleList[i].Number < staleList[j].Number })
	openStale := make(map[string]int, len(staleList))
	for _, iss := range staleList {
		box := strings.TrimPrefix(iss.Title, hbStalePrefix)
		openStale[box] = iss.Number
	}
	for _, r := range results {
		n := openStale[r.box]
		if r.fresh && n != 0 {
			if _, err := gh.run("issue", "close", strconv.Itoa(n), "--comment", "Heartbeat is fresh again. "+r.text); err != nil {
				return err
			}
		} else if !r.fresh {
			bodyText := fmt.Sprintf("%s\n\nThe device suite for `%s` has not recorded a completed run inside its window, so its state is unknown: "+
				"treat it as red before a tag. Check the box's timer and queue (docs/measurements/cuda-device-suite-2026-10-18/README.md).\n", r.text, r.box)
			bodyFile, err := writeTempBodyFile(bodyText)
			if err != nil {
				return err
			}
			var runErr error
			if n != 0 {
				_, runErr = gh.run("issue", "comment", strconv.Itoa(n), "--body-file", bodyFile)
			} else {
				_, runErr = gh.run("issue", "create", "--title", hbStalePrefix+r.box, "--body-file", bodyFile)
			}
			os.Remove(bodyFile)
			if runErr != nil {
				return runErr
			}
		}
	}
	return nil
}

func runDeviceSuiteHeartbeat(args []string) int {
	return runDeviceSuiteHeartbeatWith(args, os.Stdout, hbJudge)
}

func runDeviceSuiteHeartbeatWith(
	args []string,
	out io.Writer,
	judgeFn func([]ghIssue, []string, time.Time, float64) []hbBoxResult,
) int {
	fs := flag.NewFlagSet("device-suite-heartbeat", flag.ContinueOnError)
	var expect stringSliceFlag
	fs.Var(&expect, "expect", "a box that must have a fresh heartbeat (repeatable; default nobara and mac)")
	maxAgeH := fs.Float64("max-age-h", 36, "maximum allowed heartbeat age in hours")
	repo := fs.String("repo", "townsendmerino/goinfer", "GitHub repository owner/name")
	ghBin := fs.String("gh", "gh", "gh binary path")
	nowStr := fs.String("now", "", "UTC time, YYYY-MM-DDTHH:MM:SSZ (tests)")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	var now time.Time
	if *nowStr != "" {
		var err error
		now, err = hbParseTime(*nowStr)
		if err != nil {
			fmt.Fprintf(out, "heartbeat check failed: invalid --now %q: %v\n", *nowStr, err)
			return 2
		}
	} else {
		now = time.Now().UTC()
	}
	boxes := []string(expect)
	if len(boxes) == 0 {
		boxes = hbDefaultExpect
	}
	gh := &ghClient{bin: *ghBin, repo: *repo}
	statusIssues, err := gh.issues(hbStatusPrefix)
	if err != nil {
		fmt.Fprintf(out, "heartbeat check failed: %v\n", err)
		return 3
	}
	results := judgeFn(statusIssues, boxes, now, *maxAgeH)
	for _, r := range results {
		fmt.Fprintln(out, r.text)
	}
	if err := hbAct(gh, results); err != nil {
		fmt.Fprintf(out, "heartbeat check failed: %v\n", err)
		return 3
	}
	for _, r := range results {
		if !r.fresh {
			return 1
		}
	}
	return 0
}
