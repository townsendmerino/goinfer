package main

import (
	"flag"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

var (
	changelogNameRe    = regexp.MustCompile(`^\d{4}-\d{2}-\d{2}-[a-z0-9][a-z0-9._-]*\.md$`)
	changelogVersionRe = regexp.MustCompile(`^v\d+\.\d+\.\d+$`)
	changelogDateRe    = regexp.MustCompile(`^\d{4}-\d{2}-\d{2}$`)
)

const (
	changelogUnreleased    = "## [Unreleased]\n"
	changelogPointerPrefix = "Each unreleased change is a file in"
)

func runChangelog(args []string) int {
	if len(args) < 1 {
		fmt.Fprintln(os.Stderr, "usage: repotool changelog <render|release vX.Y.Z --date YYYY-MM-DD>")
		return 2
	}
	root, err := os.Getwd()
	if err != nil {
		fmt.Fprintf(os.Stderr, "changelog: %v\n", err)
		return 1
	}
	switch args[0] {
	case "render":
		out, err := changelogRender(root)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		fmt.Print(out)
		return 0
	case "release":
		fs := flag.NewFlagSet("changelog release", flag.ContinueOnError)
		date := fs.String("date", "", "release date YYYY-MM-DD")
		// Allow positional version before or after --date (matching argparse).
		var version string
		var rest []string
		for i := 1; i < len(args); i++ {
			if args[i] == "--date" || args[i] == "-date" {
				rest = append(rest, args[i])
				if i+1 < len(args) {
					i++
					rest = append(rest, args[i])
				}
			} else if strings.HasPrefix(args[i], "--date=") || strings.HasPrefix(args[i], "-date=") {
				rest = append(rest, args[i])
			} else if version == "" {
				version = args[i]
			} else {
				rest = append(rest, args[i])
			}
		}
		if err := fs.Parse(rest); err != nil {
			return 2
		}
		if version == "" && fs.NArg() > 0 {
			version = fs.Arg(0)
		}
		if err := changelogRelease(root, version, *date); err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		return 0
	default:
		fmt.Fprintf(os.Stderr, "changelog: unknown subcommand %q\n", args[0])
		return 2
	}
}

func changelogFragments(root string) ([]string, error) {
	dir := filepath.Join(root, "changelog.d")
	entries, err := os.ReadDir(dir)
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var out, bad []string
	for _, e := range entries {
		name := e.Name()
		if name == "README.md" {
			continue
		}
		if changelogNameRe.MatchString(name) {
			out = append(out, filepath.Join(dir, name))
		} else {
			bad = append(bad, name)
		}
	}
	if len(bad) > 0 {
		sort.Strings(bad)
		return nil, fmt.Errorf("changelog: not a fragment name (want YYYY-MM-DD-<slug>.md): %s", strings.Join(bad, ", "))
	}
	sort.Slice(out, func(i, j int) bool {
		return filepath.Base(out[i]) > filepath.Base(out[j])
	})
	return out, nil
}

func changelogRender(root string) (string, error) {
	frags, err := changelogFragments(root)
	if err != nil {
		return "", err
	}
	if len(frags) == 0 {
		return "", nil
	}
	var texts []string
	for _, p := range frags {
		raw, err := os.ReadFile(p)
		if err != nil {
			return "", err
		}
		t := string(raw)
		bullets := 0
		for _, ln := range strings.Split(strings.TrimSuffix(t, "\n"), "\n") {
			if strings.HasPrefix(ln, "- ") {
				bullets++
			}
		}
		if !strings.HasPrefix(t, "- ") || !strings.HasSuffix(t, "\n") || bullets != 1 {
			return "", fmt.Errorf("changelog: %s: a fragment is one `- ` entry ending in a newline", filepath.Base(p))
		}
		texts = append(texts, t)
	}
	return "\n" + strings.Join(texts, "") + "\n", nil
}

func changelogRelease(root, version, date string) error {
	if !changelogVersionRe.MatchString(version) || !changelogDateRe.MatchString(date) {
		return fmt.Errorf("changelog: release wants vX.Y.Z and --date YYYY-MM-DD")
	}
	body, err := changelogRender(root)
	if err != nil {
		return err
	}
	if body == "" {
		return fmt.Errorf("changelog: no fragments in changelog.d/; nothing to release")
	}
	path := filepath.Join(root, "CHANGELOG.md")
	raw, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	doc := string(raw)
	if strings.Contains(doc, fmt.Sprintf("## [%s]", version)) {
		return fmt.Errorf("changelog: CHANGELOG.md already has a [%s] section", version)
	}
	i := strings.Index(doc, changelogUnreleased)
	if i < 0 {
		return fmt.Errorf("changelog: CHANGELOG.md has no `## [Unreleased]` section")
	}
	after := i + len(changelogUnreleased)
	j := strings.Index(doc[after:], "\n## [")
	if j < 0 {
		j = len(doc)
	} else {
		j = after + j + 1
	}
	for _, ln := range strings.Split(doc[after:j], "\n") {
		if strings.TrimSpace(ln) != "" && !strings.HasPrefix(ln, changelogPointerPrefix) {
			snippet := ln
			if len(snippet) > 60 {
				snippet = snippet[:60]
			}
			return fmt.Errorf("changelog: CHANGELOG.md's [Unreleased] holds more than the pointer (%q); move each entry into changelog.d/ first, or the release would leave it behind", snippet)
		}
	}
	updated := doc[:j] + fmt.Sprintf("## [%s] — %s\n", version, date) + body + doc[j:]
	if err := os.WriteFile(path, []byte(updated), 0o644); err != nil {
		return err
	}
	frags, err := changelogFragments(root)
	if err != nil {
		return err
	}
	for _, p := range frags {
		rel, err := filepath.Rel(root, p)
		if err != nil {
			return err
		}
		cmd := exec.Command("git", "rm", "-q", "--", rel)
		cmd.Dir = root
		if out, err := cmd.CombinedOutput(); err != nil {
			return fmt.Errorf("git rm %s: %v (%s)", rel, err, strings.TrimSpace(string(out)))
		}
	}
	count := strings.Count(body, "\n- ")
	fmt.Printf("changelog: wrote [%s] — %s from %d entries; the fragments are removed (staged)\n", version, date, count)
	return nil
}
