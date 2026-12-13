package site

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A time to first token claim must carry its record's medians, runs, raw ratio and date, each median must be the
// median of its runs, and the shown ratio must be the raw one rounded; each case corrupts one thing on a synthetic
// record and must be refused.
func TestTTFTClaims_refuse(t *testing.T) {
	root := t.TempDir()
	p := filepath.Join(root, "docs", "measurements", "r.md")
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	rec := "# R\n\n## Cell d (2026-11-20)\n\nRun 2026-11-20.\n\n| K | goinfer runs | median | Ollama runs | median | median r |\n|---|---|---|---|---|---|\n" +
		"| 512 | 91.0 / 93.6 / 92.9 / 90.3 / 93.6 / 92.6 | 92.8 | 461.7 / 421.3 / 404.9 / 464.7 / 449.5 / 424.1 | 436.8 | 4.691 |\n\n## Other\n\n4.7 99.9\n"
	if err := os.WriteFile(p, []byte(rec), 0o644); err != nil {
		t.Fatal(err)
	}
	good := TTFTClaim{ID: "d", Checkpoint: "c", Machine: "cuda", Prompt: 512, Value: 92.8, Peer: 436.8,
		Runs: "91.0 / 93.6 / 92.9 / 90.3 / 93.6 / 92.6", PeerRuns: "461.7 / 421.3 / 404.9 / 464.7 / 449.5 / 424.1",
		RatioRaw: "4.691", Ratio: "4.69× faster, not graded", Verdict: "unclear", Date: "2026-11-20",
		Source: Source{Path: "docs/measurements/r.md", Heading: "Cell d (2026-11-20)"}}
	check := func(c TTFTClaim) error { return CheckClaims(root, &Inputs{Claims: Claims{TTFT: []TTFTClaim{c}}}) }
	if err := check(good); err != nil {
		t.Fatalf("the good claim was refused: %v", err)
	}
	for _, tc := range []struct {
		name, want string
		edit       func(c *TTFTClaim)
	}{
		{"a median the record does not carry", `value "92.7" is not under`, func(c *TTFTClaim) { c.Value = 92.7 }},
		// The first three runs are in the record too, and their median is 92.9.
		{"a median that is not its runs' median", "but the median of its runs", func(c *TTFTClaim) { c.Runs = "91.0 / 93.6 / 92.9" }},
		{"a peer median from outside the section", `peer "99.9" is not under`, func(c *TTFTClaim) { c.Peer = 99.9 }},
		{"a date the section lacks", `date "2026-11-21"`, func(c *TTFTClaim) { c.Date = "2026-11-21" }},
		{"an unclear ratio that is not the raw one rounded", "does not carry its raw ratio", func(c *TTFTClaim) { c.Ratio = "4.7× faster, not graded" }},
		{"an ahead ratio that is not the raw one rounded", "rounds to 4.69×", func(c *TTFTClaim) { c.Verdict, c.Ratio = "ahead", "4.70×" }},
		{"an unknown verdict", `verdict "ambiguous"`, func(c *TTFTClaim) { c.Verdict = "ambiguous" }},
	} {
		c := good
		tc.edit(&c)
		err := check(c)
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: want an error containing %q, got %v", tc.name, tc.want, err)
		}
	}
}

// The median of an even number of runs is the mean of the middle two, which is how the harness prints it.
func TestRunsMedian(t *testing.T) {
	for runs, want := range map[string]float64{"3 / 1 / 2": 2, "4 / 1 / 3 / 2": 2.5, "5": 5} {
		if got, err := runsMedian(runs); err != nil || got != want {
			t.Errorf("runsMedian(%q) = %v, %v; want %v", runs, got, err, want)
		}
	}
	if _, err := runsMedian("1 / x"); err == nil {
		t.Error(`runsMedian("1 / x"): want an error`)
	}
}
