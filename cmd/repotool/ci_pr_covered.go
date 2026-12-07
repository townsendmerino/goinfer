package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

const (
	ciTreeArtifact     = "ci-tree"
	ciTreeArtifactFile = "ci-tree.txt"
)

type prCoveredPull struct {
	Number         int     `json:"number"`
	MergedAt       *string `json:"merged_at"`
	MergeCommitSHA string  `json:"merge_commit_sha"`
	Head           struct {
		SHA string `json:"sha"`
	} `json:"head"`
}

type prCoveredRun struct {
	ID         int64  `json:"id"`
	HeadSHA    string `json:"head_sha"`
	Status     string `json:"status"`
	Conclusion string `json:"conclusion"`
	CreatedAt  string `json:"created_at"`
}

func runCIPRCovered(args []string) int {
	fs := flag.NewFlagSet("ci-pr-covered", flag.ContinueOnError)
	repo := fs.String("repo", "", "owner/name")
	sha := fs.String("sha", "", "full commit sha")
	ref := fs.String("ref", os.Getenv("GITHUB_REF"), "git ref")
	event := fs.String("event", os.Getenv("GITHUB_EVENT_NAME"), "github event")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *repo == "" || *sha == "" {
		fmt.Fprintln(os.Stderr, "usage: repotool ci-pr-covered --repo <owner/name> --sha <full sha> [--ref ...] [--event ...]")
		return 2
	}

	gitFn := func(gArgs ...string) (string, error) {
		out, err := exec.Command("git", gArgs...).Output()
		if err != nil {
			return "", err
		}
		return strings.TrimSpace(string(out)), nil
	}
	apiFn := func(path string) ([]byte, error) {
		return exec.Command("gh", "api", fmt.Sprintf("repos/%s/%s", *repo, path)).Output()
	}
	dlFn := func(runID int64) (string, bool) {
		d, err := os.MkdirTemp("", "ci-tree-*")
		if err != nil {
			return "", false
		}
		defer os.RemoveAll(d)
		cmd := exec.Command("gh", "run", "download", fmt.Sprintf("%d", runID), "-R", *repo, "-n", ciTreeArtifact, "-D", d)
		if err := cmd.Run(); err != nil {
			return "", false
		}
		raw, err := os.ReadFile(filepath.Join(d, ciTreeArtifactFile))
		if err != nil {
			return "", false
		}
		return string(raw), true
	}

	covered, reason := evaluatePRCovered(*sha, *ref, *event, gitFn, apiFn, dlFn)
	v := "false"
	if covered {
		v = "true"
	}
	fmt.Printf("pr_covered=%s: %s\n", v, reason)
	for _, kv := range [][2]string{
		{"GITHUB_OUTPUT", fmt.Sprintf("pr_covered=%s\n", v)},
		{"GITHUB_STEP_SUMMARY", fmt.Sprintf("**pr_covered=%s**: %s\n", v, reason)},
	} {
		if p := os.Getenv(kv[0]); p != "" {
			if f, err := os.OpenFile(p, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644); err == nil {
				_, _ = f.WriteString(kv[1])
				_ = f.Close()
			}
		}
	}
	return 0
}

func evaluatePRCovered(
	sha, ref, event string,
	gitFn func(...string) (string, error),
	apiFn func(string) ([]byte, error),
	dlFn func(int64) (string, bool),
) (bool, string) {
	if event != "push" || ref != "refs/heads/main" {
		return false, fmt.Sprintf("not a push to main (event=%s, ref=%s)", event, ref)
	}
	revOut, err := gitFn("rev-list", "--parents", "-n", "1", sha)
	if err != nil {
		return false, fmt.Sprintf("error: git rev-list: %v", err)
	}
	fields := strings.Fields(revOut)
	var parents []string
	if len(fields) > 1 {
		parents = fields[1:]
	}
	if len(parents) != 2 {
		return false, fmt.Sprintf("not a two-parent merge commit (%d parent(s): a squash, rebase merge or direct push)", len(parents))
	}
	headTree, err := gitFn("rev-parse", sha+"^{tree}")
	if err != nil {
		return false, fmt.Sprintf("error: git rev-parse: %v", err)
	}

	rawPRs, err := apiFn(fmt.Sprintf("commits/%s/pulls", sha))
	if err != nil {
		return false, fmt.Sprintf("error: api pulls: %v", err)
	}
	var prs []prCoveredPull
	if err := json.Unmarshal(rawPRs, &prs); err != nil {
		return false, fmt.Sprintf("error: decode pulls: %v", err)
	}
	var pr *prCoveredPull
	for i := range prs {
		if prs[i].MergedAt != nil && *prs[i].MergedAt != "" && prs[i].MergeCommitSHA == sha && prs[i].Head.SHA == parents[1] {
			pr = &prs[i]
			break
		}
	}
	if pr == nil {
		return false, "no merged pull request has this commit as its merge commit with the second parent as its head"
	}
	head := parents[1]

	rawRuns, err := apiFn(fmt.Sprintf("actions/workflows/ci.yml/runs?event=pull_request&head_sha=%s&per_page=50", head))
	if err != nil {
		return false, fmt.Sprintf("error: api runs: %v", err)
	}
	var runsResp struct {
		WorkflowRuns []prCoveredRun `json:"workflow_runs"`
	}
	if err := json.Unmarshal(rawRuns, &runsResp); err != nil {
		return false, fmt.Sprintf("error: decode runs: %v", err)
	}
	var best *prCoveredRun
	for i := range runsResp.WorkflowRuns {
		r := &runsResp.WorkflowRuns[i]
		if r.HeadSHA != head {
			continue
		}
		if best == nil || r.CreatedAt > best.CreatedAt || (r.CreatedAt == best.CreatedAt && r.ID > best.ID) {
			best = r
		}
	}
	if best == nil {
		shortHead := head
		if len(shortHead) > 12 {
			shortHead = shortHead[:12]
		}
		return false, fmt.Sprintf("PR #%d: no pull_request ci run on its head %s", pr.Number, shortHead)
	}
	if best.Status != "completed" || best.Conclusion != "success" {
		return false, fmt.Sprintf("PR #%d: its last ci run %d is %s/%s, not completed/success", pr.Number, best.ID, best.Status, best.Conclusion)
	}

	text, ok := dlFn(best.ID)
	if !ok {
		return false, fmt.Sprintf("PR #%d: run %d has no %s artifact", pr.Number, best.ID, ciTreeArtifact)
	}
	rec := make(map[string]string)
	for _, ln := range strings.Split(text, "\n") {
		if k, v, found := strings.Cut(ln, "="); found {
			rec[k] = strings.TrimRight(v, "\r")
		}
	}
	backendOnly := rec["backend_only"]
	if backendOnly == "" {
		backendOnly = "false"
	}
	if rec["docs_only"] != "false" || backendOnly != "false" {
		return false, fmt.Sprintf("PR #%d: run %d did not run the full matrix (docs_only=%s, backend_only=%s)", pr.Number, best.ID, rec["docs_only"], rec["backend_only"])
	}
	if rec["tree"] != headTree {
		return false, fmt.Sprintf("PR #%d: run %d tested tree %s, this push is tree %s", pr.Number, best.ID, rec["tree"], headTree)
	}
	return true, fmt.Sprintf("PR #%d: run %d passed on tree %s, the tree of this push", pr.Number, best.ID, headTree)
}
