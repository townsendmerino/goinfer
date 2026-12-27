package main

import (
	"cmp"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
)

const (
	benchmarksTLDRBegin = "<!-- begin generated benchmarks-tldr -->"
	benchmarksTLDREnd   = "<!-- end generated benchmarks-tldr -->"
)

type tldrConfig struct {
	Rows []tldrRowSpec `json:"rows"`
}

type tldrRowSpec struct {
	Surface string         `json:"surface"`
	Setting string         `json:"setting"`
	Date    string         `json:"date"`
	Build   string         `json:"build"`
	Source  string         `json:"source"`
	Cells   []tldrCellSpec `json:"cells"`
}

type tldrCellSpec struct {
	Label     string   `json:"label,omitempty"`
	Kind      string   `json:"kind"`
	GradeFile string   `json:"grade_file,omitempty"`
	Model     string   `json:"model,omitempty"`
	Depth     int      `json:"depth,omitempty"`
	K         int      `json:"k,omitempty"`
	Config    string   `json:"config,omitempty"`
	Peers     []string `json:"peers,omitempty"`
	Request   string   `json:"request,omitempty"`
	Backend   string   `json:"backend,omitempty"`
	GapReason string   `json:"gap_reason,omitempty"`
}

type tldrPeerGradeRecord struct {
	File    string    `json:"file"`
	Model   string    `json:"model"`
	Depth   int       `json:"depth"`
	K       int       `json:"K"`
	Config  string    `json:"config"`
	Peer    string    `json:"peer"`
	Median  float64   `json:"median"`
	Outcome string    `json:"outcome"`
	Why     string    `json:"why"`
	Request string    `json:"request"`
	Pairs   []float64 `json:"pairs"`
}

type tldrASRReading struct {
	ratio   float64
	outcome string
}

type tldrStore struct {
	root        string
	peerRecords map[string][]tldrPeerGradeRecord
	asrRecords  map[string]map[string]tldrASRReading
}

func newTLDRStore(root string) *tldrStore {
	return &tldrStore{
		root:        root,
		peerRecords: make(map[string][]tldrPeerGradeRecord),
		asrRecords:  make(map[string]map[string]tldrASRReading),
	}
}

func runBenchmarksTLDR(args []string) int {
	return runBenchmarksTLDRIO(args, os.Stdout, os.Stderr)
}

func runBenchmarksTLDRIO(args []string, out, errOut io.Writer) int {
	fs := flag.NewFlagSet("benchmarks-tldr", flag.ContinueOnError)
	fs.SetOutput(errOut)
	root := fs.String("root", ".", "repository root")
	cfgRel := fs.String("config", "docs/benchmarks-tldr.json", "TL;DR source config relative to -root")
	docRel := fs.String("doc", "docs/benchmarks.md", "benchmarks doc relative to -root")
	write := fs.Bool("write", false, "rewrite the generated block in -doc")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		fmt.Fprintln(errOut, "usage: repotool benchmarks-tldr [-root DIR] [-config FILE] [-doc FILE] [-write]")
		return 2
	}

	rendered, err := renderBenchmarksTLDR(*root, *cfgRel)
	if err != nil {
		fmt.Fprintf(errOut, "benchmarks-tldr: %v\n", err)
		fmt.Fprintln(out, "VERDICT: FAIL — benchmarks-tldr")
		return 1
	}
	docPath := filepath.Join(*root, filepath.FromSlash(*docRel))
	if err := syncBenchmarksTLDR(docPath, rendered, *write); err != nil {
		fmt.Fprintf(errOut, "benchmarks-tldr: %v\n", err)
		fmt.Fprintln(out, "VERDICT: FAIL — benchmarks-tldr")
		return 1
	}
	if *write {
		fmt.Fprintf(out, "VERDICT: PASS — benchmarks-tldr wrote %s\n", *docRel)
	} else {
		fmt.Fprintf(out, "VERDICT: PASS — benchmarks-tldr verified %s\n", *docRel)
	}
	return 0
}

// renderBenchmarksTLDR builds the Markdown scorecard table between the
// generated markers by reading every ratio and graded outcome from its
// committed grader output.
func renderBenchmarksTLDR(root, cfgRel string) (string, error) {
	cfgPath := filepath.Join(root, filepath.FromSlash(cfgRel))
	raw, err := os.ReadFile(cfgPath)
	if err != nil {
		return "", fmt.Errorf("read config %s: %w", cfgRel, err)
	}
	var cfg tldrConfig
	dec := json.NewDecoder(strings.NewReader(string(raw)))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&cfg); err != nil {
		return "", fmt.Errorf("parse config %s: %w", cfgRel, err)
	}
	if len(cfg.Rows) == 0 {
		return "", fmt.Errorf("config %s declares no rows", cfgRel)
	}

	store := newTLDRStore(root)
	var b strings.Builder
	b.WriteString("| surface | setting | readings (goinfer ÷ peer) | date & build | source |\n")
	b.WriteString("|---|---|---|---|---|\n")
	for i, row := range cfg.Rows {
		if strings.TrimSpace(row.Surface) == "" || strings.TrimSpace(row.Setting) == "" || strings.TrimSpace(row.Source) == "" {
			return "", fmt.Errorf("row %d: surface, setting and source are required", i)
		}
		if len(row.Cells) == 0 {
			return "", fmt.Errorf("row %d (%s): no cells configured", i, row.Surface)
		}
		parts := make([]string, 0, len(row.Cells))
		for j, cell := range row.Cells {
			text, err := store.formatCell(cell)
			if err != nil {
				return "", fmt.Errorf("row %d (%s) cell %d: %w", i, row.Surface, j, err)
			}
			parts = append(parts, text)
		}
		dateBuild := strings.TrimSpace(row.Date)
		if build := strings.TrimSpace(row.Build); build != "" && build != "—" {
			if dateBuild == "" || dateBuild == "—" {
				dateBuild = build
			} else {
				dateBuild += ", " + build
			}
		} else if dateBuild == "" {
			dateBuild = "—"
		}
		fmt.Fprintf(&b, "| %s | %s | %s | %s | %s |\n",
			escapeTablePipe(row.Surface),
			escapeTablePipe(row.Setting),
			escapeTablePipe(strings.Join(parts, " · ")),
			escapeTablePipe(dateBuild),
			escapeTablePipe(row.Source),
		)
	}
	return strings.TrimRight(b.String(), "\n"), nil
}

func escapeTablePipe(s string) string {
	return strings.ReplaceAll(s, "|", `\|`)
}

func (s *tldrStore) formatCell(c tldrCellSpec) (string, error) {
	switch c.Kind {
	case "gap":
		reason := strings.TrimSpace(c.GapReason)
		if reason == "" {
			return "", errors.New("gap cell requires gap_reason")
		}
		if c.GradeFile != "" {
			return "", errors.New("gap cell must not set grade_file")
		}
		if strings.TrimSpace(c.Label) == "" {
			return fmt.Sprintf("— *(gap: %s)*", reason), nil
		}
		return fmt.Sprintf("%s: — *(gap: %s)*", c.Label, reason), nil
	case "peer_decode":
		return s.formatPeerSuiteCell(c, "decode.json")
	case "peer_prefill":
		return s.formatPeerSuiteCell(c, "prefill.json")
	case "long_kept":
		return s.formatLongKeptCell(c)
	case "asr_text":
		return s.formatASRCell(c)
	default:
		return "", fmt.Errorf("unknown cell kind %q", c.Kind)
	}
}

func (s *tldrStore) formatPeerSuiteCell(c tldrCellSpec, wantFile string) (string, error) {
	if c.Label == "" || c.GradeFile == "" || c.Model == "" || len(c.Peers) == 0 {
		return "", errors.New("peer suite cell requires label, grade_file, model and peers")
	}
	if wantFile == "decode.json" && c.Depth <= 0 {
		return "", errors.New("peer_decode cell requires depth > 0")
	}
	if wantFile == "prefill.json" && c.K <= 0 {
		return "", errors.New("peer_prefill cell requires k > 0")
	}
	wantCfg := cmp.Or(c.Config, "greedy")
	recs, err := s.loadPeerRecords(c.GradeFile)
	if err != nil {
		return "", err
	}
	ratios := make([]string, 0, len(c.Peers))
	outcomes := make([]string, 0, len(c.Peers))
	for _, peer := range c.Peers {
		var matched *tldrPeerGradeRecord
		for i := range recs {
			r := &recs[i]
			if r.File != wantFile || r.Model != c.Model || r.Peer != peer {
				continue
			}
			if wantFile == "decode.json" && (r.Depth != c.Depth || r.Config != wantCfg) {
				continue
			}
			if wantFile == "prefill.json" && r.K != c.K {
				continue
			}
			matched = r
			break
		}
		if matched == nil {
			return "", fmt.Errorf("%s: missing %s record for model=%q depth=%d k=%d peer=%q", c.GradeFile, wantFile, c.Model, c.Depth, c.K, peer)
		}
		label, err := formatTLDRGradeOutcome(matched.Outcome, matched.Why)
		if err != nil {
			return "", fmt.Errorf("%s (%s vs %s): %w", c.GradeFile, c.Model, peer, err)
		}
		if matched.Median <= 0 {
			return "", fmt.Errorf("%s (%s vs %s): non-positive median %v", c.GradeFile, c.Model, peer, matched.Median)
		}
		ratios = append(ratios, fmt.Sprintf("%.2f×", matched.Median))
		outcomes = append(outcomes, label)
	}
	return fmt.Sprintf("%s %s (%s)", c.Label, strings.Join(ratios, " / "), collapseOutcomes(outcomes)), nil
}

func (s *tldrStore) formatLongKeptCell(c tldrCellSpec) (string, error) {
	if c.Label == "" || c.GradeFile == "" || c.Request == "" {
		return "", errors.New("long_kept cell requires label, grade_file and request")
	}
	recs, err := s.loadPeerRecords(c.GradeFile)
	if err != nil {
		return "", err
	}
	for _, r := range recs {
		if r.Request != c.Request {
			continue
		}
		label, err := formatTLDRGradeOutcome(r.Outcome, r.Why)
		if err != nil {
			return "", fmt.Errorf("%s (%s): %w", c.GradeFile, c.Request, err)
		}
		med, err := medianOfPositive(r.Pairs)
		if err != nil {
			return "", fmt.Errorf("%s (%s): %w", c.GradeFile, c.Request, err)
		}
		return fmt.Sprintf("%s %.2f× (%s)", c.Label, med, label), nil
	}
	return "", fmt.Errorf("%s: missing request %q", c.GradeFile, c.Request)
}

func (s *tldrStore) formatASRCell(c tldrCellSpec) (string, error) {
	if c.Label == "" || c.GradeFile == "" || c.Model == "" || c.Backend == "" {
		return "", errors.New("asr_text cell requires label, grade_file, model and backend")
	}
	byKey, err := s.loadASRRecords(c.GradeFile)
	if err != nil {
		return "", err
	}
	key := c.Model + "@" + c.Backend
	rec, ok := byKey[key]
	if !ok {
		return "", fmt.Errorf("%s: missing ASR block %q on %q", c.GradeFile, c.Model, c.Backend)
	}
	label, err := formatTLDRGradeOutcome(rec.outcome, "")
	if err != nil {
		return "", fmt.Errorf("%s (%s): %w", c.GradeFile, key, err)
	}
	return fmt.Sprintf("%s %.2f× (%s)", c.Label, rec.ratio, label), nil
}

func (s *tldrStore) loadPeerRecords(rel string) ([]tldrPeerGradeRecord, error) {
	if recs, ok := s.peerRecords[rel]; ok {
		return recs, nil
	}
	raw, err := os.ReadFile(filepath.Join(s.root, filepath.FromSlash(rel)))
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", rel, err)
	}
	var recs []tldrPeerGradeRecord
	lineNo := 0
	for line := range strings.SplitSeq(strings.ReplaceAll(string(raw), "\r\n", "\n"), "\n") {
		lineNo++
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		var rec tldrPeerGradeRecord
		if err := json.Unmarshal([]byte(trimmed), &rec); err != nil {
			return nil, fmt.Errorf("parse %s line %d: %w", rel, lineNo, err)
		}
		recs = append(recs, rec)
	}
	s.peerRecords[rel] = recs
	return recs, nil
}

var (
	tldrASRHeaderRe = regexp.MustCompile(`^([A-Za-z0-9._-]+)\s+on\s+([A-Za-z0-9._-]+)$`)
	tldrASRRatioRe  = regexp.MustCompile(`^\s+r\s*=\s*([0-9.]+)\s*->\s*([A-Z-]+)\s*$`)
)

func (s *tldrStore) loadASRRecords(rel string) (map[string]tldrASRReading, error) {
	if recs, ok := s.asrRecords[rel]; ok {
		return recs, nil
	}
	raw, err := os.ReadFile(filepath.Join(s.root, filepath.FromSlash(rel)))
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", rel, err)
	}
	out := make(map[string]tldrASRReading)
	var curKey string
	for line := range strings.SplitSeq(strings.ReplaceAll(string(raw), "\r\n", "\n"), "\n") {
		if strings.HasPrefix(line, "Every pass,") {
			break
		}
		if m := tldrASRHeaderRe.FindStringSubmatch(strings.TrimSpace(line)); m != nil && !strings.HasPrefix(line, " ") {
			curKey = m[1] + "@" + m[2]
			continue
		}
		if curKey == "" {
			continue
		}
		if m := tldrASRRatioRe.FindStringSubmatch(line); m != nil {
			val, err := strconv.ParseFloat(m[1], 64)
			if err != nil || val <= 0 {
				return nil, fmt.Errorf("parse %s (%s): invalid ratio %q", rel, curKey, m[1])
			}
			out[curKey] = tldrASRReading{ratio: val, outcome: m[2]}
			curKey = ""
		}
	}
	s.asrRecords[rel] = out
	return out, nil
}

func formatTLDRGradeOutcome(outcome, why string) (string, error) {
	switch outcome {
	case "AHEAD", "LEVEL", "BEHIND":
		return outcome, nil
	case "AMBIGUOUS", "AMBIGUOUS-HIGH", "AMBIGUOUS-LOW":
		return "no claim", nil
	case "VOID":
		if why != "" {
			return "", fmt.Errorf("VOID cell cannot be published as a reading (%s); record an explicit gap cell instead", why)
		}
		return "", errors.New("VOID cell cannot be published as a reading; record an explicit gap cell instead")
	default:
		return "", fmt.Errorf("unrecognized outcome %q", outcome)
	}
}

func collapseOutcomes(outcomes []string) string {
	if len(outcomes) == 0 {
		return ""
	}
	allSame := true
	for _, o := range outcomes[1:] {
		if o != outcomes[0] {
			allSame = false
			break
		}
	}
	if allSame {
		return outcomes[0]
	}
	return strings.Join(outcomes, " / ")
}

func medianOfPositive(vals []float64) (float64, error) {
	if len(vals) == 0 {
		return 0, errors.New("empty pairs slice")
	}
	cp := slices.Clone(vals)
	slices.Sort(cp)
	if cp[0] <= 0 {
		return 0, fmt.Errorf("non-positive pair ratio %v", cp[0])
	}
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return cp[mid], nil
	}
	return (cp[mid-1] + cp[mid]) / 2, nil
}

func syncBenchmarksTLDR(docPath, generated string, write bool) error {
	raw, err := os.ReadFile(docPath)
	if err != nil {
		return fmt.Errorf("read %s: %w", docPath, err)
	}
	doc := strings.ReplaceAll(string(raw), "\r\n", "\n")
	before, rest, ok := strings.Cut(doc, benchmarksTLDRBegin)
	if !ok {
		return fmt.Errorf("%s: missing %s marker", docPath, benchmarksTLDRBegin)
	}
	currentInner, after, ok := strings.Cut(rest, benchmarksTLDREnd)
	if !ok {
		return fmt.Errorf("%s: missing %s marker", docPath, benchmarksTLDREnd)
	}
	wantBlock := "\n" + generated + "\n"
	if currentInner == wantBlock {
		return nil
	}
	if !write {
		return fmt.Errorf("%s: generated TL;DR table is out of date; run: go run ./cmd/repotool benchmarks-tldr -write", docPath)
	}
	updated := before + benchmarksTLDRBegin + wantBlock + benchmarksTLDREnd + after
	return os.WriteFile(docPath, []byte(updated), 0o644)
}
