package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

var (
	ciHygieneRe    = regexp.MustCompile(`(?i)gofmt|staticcheck|^vet|^build|cleanliness|lint|apidiff`)
	ciSkipRe       = regexp.MustCompile(`(?i)^test|^install|^workspace|^checkout|^setup|^sampler gates`)
	ciWorkspaceRe  = regexp.MustCompile(`(?i)^workspace`)
	ciRunnerOnlyRe = regexp.MustCompile(`\bgh\b|GITHUB_|actions/`)
)

type ciStep struct {
	name string
	run  string
}

type ciJob struct {
	name  string
	steps []ciStep
}

func yamlIndent(line string) int {
	n := 0
	for n < len(line) && line[n] == ' ' {
		n++
	}
	return n
}

func yamlUnquoteScalar(s string) string {
	s = strings.TrimSpace(s)
	if len(s) >= 2 {
		if s[0] == '"' && s[len(s)-1] == '"' {
			inner := s[1 : len(s)-1]
			inner = strings.ReplaceAll(inner, `\"`, `"`)
			inner = strings.ReplaceAll(inner, `\\`, `\`)
			return inner
		}
		if s[0] == '\'' && s[len(s)-1] == '\'' {
			return strings.ReplaceAll(s[1:len(s)-1], "''", "'")
		}
	}
	return s
}

func yamlStripInlineComment(s string) string {
	inSingle, inDouble := false, false
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c == '\'' && !inDouble {
			inSingle = !inSingle
		} else if c == '"' && !inSingle && (i == 0 || s[i-1] != '\\') {
			inDouble = !inDouble
		} else if c == '#' && !inSingle && !inDouble && (i == 0 || s[i-1] == ' ' || s[i-1] == '\t') {
			return strings.TrimRight(s[:i], " \t")
		}
	}
	return strings.TrimRight(s, " \t")
}

// parseCIJobs parses the `jobs:` -> `<job>:` -> `steps:` structure of a GitHub Actions
// workflow YAML file, extracting each step's `name` and `run` fields in declaration order.
func parseCIJobs(text string) []ciJob {
	lines := strings.Split(strings.ReplaceAll(text, "\r\n", "\n"), "\n")
	var jobs []ciJob

	inJobs := false
	jobsIndent := -1
	jobIndent := -1
	stepsIndent := -1
	inSteps := false
	itemIndent := -1

	var curJob *ciJob
	var curStep *ciStep

	flushStep := func() {
		if curJob != nil && curStep != nil {
			curJob.steps = append(curJob.steps, *curStep)
			curStep = nil
		}
	}
	flushJob := func() {
		flushStep()
		if curJob != nil {
			jobs = append(jobs, *curJob)
			curJob = nil
		}
	}

	readBlockScalar := func(startIdx, minIndent int) (string, int) {
		var blockLines []string
		blockIndent := -1
		j := startIdx
		for ; j < len(lines); j++ {
			ln := lines[j]
			if strings.TrimSpace(ln) == "" {
				blockLines = append(blockLines, "")
				continue
			}
			ind := yamlIndent(ln)
			if ind <= minIndent {
				break
			}
			if blockIndent < 0 {
				blockIndent = ind
			}
			if len(ln) >= blockIndent {
				blockLines = append(blockLines, ln[blockIndent:])
			} else {
				blockLines = append(blockLines, strings.TrimLeft(ln, " "))
			}
		}
		return strings.TrimSpace(strings.Join(blockLines, "\n")), j - 1
	}

	for i := 0; i < len(lines); i++ {
		raw := lines[i]
		trimmed := strings.TrimSpace(raw)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		ind := yamlIndent(raw)

		if !inJobs {
			if ind == 0 && (trimmed == "jobs:" || strings.HasPrefix(trimmed, "jobs: ")) {
				inJobs = true
				jobsIndent = ind
			}
			continue
		}

		// Left the top-level jobs: mapping.
		if ind <= jobsIndent {
			flushJob()
			break
		}

		// A new job key directly under jobs:.
		if jobIndent < 0 || ind == jobIndent {
			if strings.HasSuffix(yamlStripInlineComment(trimmed), ":") && !strings.HasPrefix(trimmed, "-") {
				flushJob()
				jobIndent = ind
				key := strings.TrimSuffix(yamlStripInlineComment(trimmed), ":")
				curJob = &ciJob{name: yamlUnquoteScalar(key)}
				inSteps = false
				stepsIndent = -1
				itemIndent = -1
				continue
			}
		}

		if curJob == nil {
			continue
		}

		// Inside a job, look for `steps:`.
		if !inSteps {
			if ind > jobIndent && (trimmed == "steps:" || strings.HasPrefix(trimmed, "steps: ")) {
				inSteps = true
				stepsIndent = ind
				itemIndent = -1
			}
			continue
		}

		// Left the job's steps: sequence.
		if ind <= stepsIndent {
			flushStep()
			inSteps = false
			stepsIndent = -1
			itemIndent = -1
			continue
		}

		// Check for a new sequence item `- ...`.
		content := trimmed
		fieldIndent := ind
		if strings.HasPrefix(trimmed, "- ") || trimmed == "-" {
			if itemIndent < 0 || ind == itemIndent {
				flushStep()
				itemIndent = ind
				curStep = &ciStep{}
				if trimmed == "-" {
					continue
				}
				content = strings.TrimSpace(trimmed[2:])
				fieldIndent = ind + 2
			}
		}

		if curStep == nil {
			continue
		}
		// Only handle direct keys of the step mapping (not nested `with:` or `env:` keys).
		if fieldIndent > itemIndent+2 {
			continue
		}

		if strings.HasPrefix(content, "name:") {
			val := strings.TrimSpace(content[len("name:"):])
			if val == "|" || val == "|-" || val == "|+" || val == ">" || val == ">-" || val == ">+" {
				s, nextI := readBlockScalar(i+1, fieldIndent)
				curStep.name = s
				i = nextI
			} else {
				curStep.name = yamlUnquoteScalar(yamlStripInlineComment(val))
			}
		} else if strings.HasPrefix(content, "run:") {
			val := strings.TrimSpace(content[len("run:"):])
			if val == "|" || val == "|-" || val == "|+" || val == ">" || val == ">-" || val == ">+" {
				s, nextI := readBlockScalar(i+1, fieldIndent)
				curStep.run = s
				i = nextI
			} else {
				curStep.run = yamlUnquoteScalar(yamlStripInlineComment(val))
			}
		}
	}
	flushJob()
	return jobs
}

func runCIChecks(args []string) int {
	return runCIChecksWith(args, os.Stdout, os.Stderr)
}

func runCIChecksWith(args []string, out, errOut io.Writer) int {
	fs := flag.NewFlagSet("ci-checks", flag.ContinueOnError)
	ciPath := fs.String("ci", "", "path to .github/workflows/ci.yml (default: repo root)")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	target := *ciPath
	if target == "" {
		target = filepath.Join(ccRepoRoot(), ".github", "workflows", "ci.yml")
	}
	raw, err := os.ReadFile(target)
	if err != nil {
		fmt.Fprintf(errOut, "ci_checks: %s not found\n", target)
		return 2
	}

	jobs := parseCIJobs(string(raw))
	rows := 0
	for _, job := range jobs {
		usesWorkspace := false
		for _, st := range job.steps {
			if ciWorkspaceRe.MatchString(strings.TrimSpace(st.name)) {
				usesWorkspace = true
				break
			}
		}
		env := "GOWORK=off"
		if usesWorkspace {
			env = "-"
		}
		for _, st := range job.steps {
			name := strings.TrimSpace(st.name)
			run := st.run
			if name == "" || run == "" {
				continue
			}
			if ciSkipRe.MatchString(name) || !ciHygieneRe.MatchString(name) {
				continue
			}
			kind := "local"
			if ciRunnerOnlyRe.MatchString(run) {
				kind = "runner:uses GitHub Actions context"
			}
			cmd := strings.ReplaceAll(strings.TrimSpace(run), "\n", `\n`)
			fmt.Fprintf(out, "%s\t%s\t%s\t%s\t%s\n", job.name, name, kind, env, cmd)
			rows++
		}
	}
	if rows == 0 {
		fmt.Fprintln(errOut, "ci_checks: derived ZERO hygiene steps — the workflow shape changed and the selector no longer matches. Refusing to report an empty set.")
		return 1
	}
	return 0
}
