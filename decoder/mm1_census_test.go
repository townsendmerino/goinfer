package decoder

import (
	"bytes"
	"cmp"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"
	"github.com/townsendmerino/goinfer/internal/runtime/memprice"
)

// The decision census: every memory decision the fit code
// makes, over every family fixture, option cell and machine, recorded so that the code that replaces it (mem.Solve and its callers)
// can be held to the same answers and the same lines, byte for byte. The golden holds one SHA-256 prefix per group (a decision on
// one family with one option set, over every machine reading); -census.dump writes the full text, to diff a red run against its base.

var (
	censusUpdate = flag.Bool("census.update", false, "rewrite this host class's sharded golden under testdata/census/<class>/")
	censusDump   = flag.String("census.dump", "", "write the full census, one group per line, to this file (gzipped when it ends .gz)")
)

// censusGoldenDir holds one subdirectory per host class (censusGoldenPath), sharded per fixture so a PR touching one family
// changes only that fixture's shard.
const censusGoldenDir = "../testdata/census"

// censusFailureDump is where TestDecisionCensus writes the full census, gzipped, when it differs from the golden: the golden holds
// only hashes, and the run that differed may not reproduce alone, so CI uploads this file as the red lane's artifact (ci.yml).
// The path is relative to the package directory, where go test runs the binary; .gitignore lists it.
const censusFailureDump = "census-failure-dump.txt.gz"

// censusMachine is one testdata/machines entry.
type censusMachine struct {
	Name           string `json:"name"`
	PhysicalBytes  int64  `json:"physical_bytes"`
	AvailableBytes int64  `json:"available_bytes"`
	CUDAFreeBytes  *int64 `json:"cuda_free_bytes"`
	MetalBudget    *int64 `json:"metal_budget_bytes"`
}

func censusMachines(t *testing.T) []censusMachine {
	t.Helper()
	paths, err := filepath.Glob("../testdata/machines/*.json")
	if err != nil || len(paths) == 0 {
		t.Fatalf("no machine zoo: %v", err)
	}
	var ms []censusMachine
	for _, p := range paths {
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		var m censusMachine
		if err := json.Unmarshal(b, &m); err != nil || m.Name == "" {
			t.Fatalf("%s: %v", p, err)
		}
		ms = append(ms, m)
	}
	slices.SortFunc(ms, func(a, b censusMachine) int { return cmp.Compare(a.Name, b.Name) })
	return ms
}

// census is the recorded decisions: group key to the group's canonical text, and the outcomes reached per decision.
type census struct {
	mu       sync.Mutex
	groups   map[string]string
	outcomes map[string]map[string]bool
}

func (c *census) add(key string, lines []string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if _, dup := c.groups[key]; dup {
		panic("census: duplicate group " + key)
	}
	c.groups[key] = strings.Join(lines, "\n")
}

func (c *census) reached(decision, outcome string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.outcomes[decision] == nil {
		c.outcomes[decision] = map[string]bool{}
	}
	c.outcomes[decision][outcome] = true
}

// hashes is the per-group SHA-256 prefix the golden stores.
func (c *census) hashes() map[string]string {
	out := make(map[string]string, len(c.groups))
	for k, v := range c.groups {
		h := sha256.Sum256([]byte(v))
		out[k] = hex.EncodeToString(h[:8])
	}
	return out
}

// total is one hash over every group, in key order.
func (c *census) total() string {
	keys := make([]string, 0, len(c.groups))
	for k := range c.groups {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	h := sha256.New()
	for _, k := range keys {
		fmt.Fprintf(h, "%s\x00%s\x00", k, c.groups[k])
	}
	return hex.EncodeToString(h.Sum(nil))
}

// censusHostClass is the architecture, the bytes per element the loader charges for each weight mode on this CPU (the int4
// repacks), and, where WebGPU is not Vulkan, that: what makes a plan differ between hosts. darwin/arm64 and linux/arm64 share
// the rest, but only Vulkan's plan prices gpu-allocator's blocks (webgpuVulkan).
func censusHostClass() string {
	var parts []string
	for _, q := range []string{"f32", "int8", "int4", "int4mix", "int8int8", "q4k", "bf16", "f16"} {
		m, _ := parseQuant(q)
		parts = append(parts, fmt.Sprintf("%s=%.6f", q, quantBytesPerElem(m)))
	}
	if !memprice.WebGPUVulkan {
		parts = append(parts, "webgpu=metal")
	}
	return runtime.GOARCH + " " + strings.Join(parts, " ")
}

// changePoints returns the readings in [lo, hi] at which outcome changes, each as the lowest reading of the new outcome, at most
// max of them, by bisection. outcome must be a function of the reading alone.
func changePoints(lo, hi int64, max int, outcome func(int64) string) []int64 {
	var out []int64
	var walk func(a, b int64, oa, ob string)
	walk = func(a, b int64, oa, ob string) {
		if oa == ob || len(out) >= max {
			return
		}
		if b-a <= 1 {
			out = append(out, b)
			return
		}
		m := a + (b-a)/2
		om := outcome(m)
		walk(a, m, oa, om)
		walk(m, b, om, ob)
	}
	walk(lo, hi, outcome(lo), outcome(hi))
	slices.Sort(out)
	return out
}

// changePointsBelow is changePoints over [lo, hi] when the outcome at hi already equals the outcome at the top of every reading
// (censusTop), so no change point lies above hi; otherwise over [lo, censusTop]. hi is a cell's own bound, a multiple of its need,
// which keeps the search short.
func changePointsBelow(lo, hi int64, max int, outcome func(int64) string) []int64 {
	if hi <= lo || hi >= censusTop || outcome(hi) != outcome(censusTop) {
		hi = censusTop
	}
	return changePoints(lo, hi, max, outcome)
}

// edgeReadings is the zoo's readings plus, for each change point, the point and one byte under it, deduplicated and sorted.
func edgeReadings(zoo []int64, edges []int64) []int64 {
	set := map[int64]bool{}
	for _, v := range zoo {
		set[v] = true
	}
	for _, e := range edges {
		set[e], set[e-1] = true, true
	}
	out := make([]int64, 0, len(set))
	for v := range set {
		if v >= 0 {
			out = append(out, v)
		}
	}
	slices.Sort(out)
	return out
}

// censusFamily is one tracked checkpoint: its path, and whether it is a directory.
type censusFamily struct {
	name, path string
	dir        bool
}

// censusFamilies is censusFixtures, each of which must be on disk: a missing one is a red run, not a smaller census.
func censusFamilies(t *testing.T) []censusFamily {
	t.Helper()
	var fams []censusFamily
	for _, p := range censusFixtures {
		files, err := censusFixtureFiles(p)
		if err != nil {
			t.Fatalf("census fixture %v", err)
		}
		for _, f := range files {
			if _, err := os.Stat(f); err != nil {
				t.Fatalf("census fixture %s: %v", p, err)
			}
		}
		fams = append(fams, censusFamily{name: censusName(p), path: p, dir: !strings.HasSuffix(p, ".gguf")})
	}
	slices.SortFunc(fams, func(a, b censusFamily) int { return cmp.Compare(a.name, b.name) })
	return fams
}

// censusName is a fixture's name in a group key: its path from the repository root, with forward slashes on every OS.
func censusName(p string) string { return strings.TrimPrefix(filepath.ToSlash(p), "../") }

// linkOrCopy hard-links src at dst (no privilege needed on Windows, unlike a symlink), and copies it where the filesystem
// refuses the link.
func linkOrCopy(src, dst string) error {
	if err := os.Link(src, dst); err == nil {
		return nil
	}
	b, err := os.ReadFile(src)
	if err != nil {
		return err
	}
	return os.WriteFile(dst, b, 0o644)
}

// longVariant copies a checkpoint directory into a temp dir with its window raised to 131,072 positions, so the auto-pin and floor
// branches are reachable on a tiny model. The weights are hard-linked where the filesystem allows it, else copied. The copy keeps the directory's own name, which the
// fit guard's lines print.
func longVariant(t *testing.T, dir string) string {
	t.Helper()
	out := filepath.Join(t.TempDir(), filepath.Base(dir))
	if err := os.Mkdir(out, 0o755); err != nil {
		t.Fatal(err)
	}
	ents, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range ents {
		if e.IsDir() {
			continue // a downloader's cache folder (.cache) holds no weights and can be neither hard-linked nor read as a file
		}
		src, _ := filepath.Abs(filepath.Join(dir, e.Name()))
		if e.Name() != "config.json" {
			if err := linkOrCopy(src, filepath.Join(out, e.Name())); err != nil {
				t.Fatal(err)
			}
			continue
		}
		b, err := os.ReadFile(src)
		if err != nil {
			t.Fatal(err)
		}
		var raw map[string]any
		if err := json.Unmarshal(b, &raw); err != nil {
			t.Fatal(err)
		}
		raw["max_position_embeddings"] = 131072
		if tc, ok := raw["text_config"].(map[string]any); ok {
			tc["max_position_embeddings"] = 131072
		}
		if b, err = json.Marshal(raw); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(out, "config.json"), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return out
}

func censusSetAvail(fake *probe.Fake, phys, avail int64) {
	fake.Set(func(f *probe.Fake) { f.PhysicalBytes, f.AvailableBytes = phys, avail })
	resetAvailProbeCache()
}

// d1Outcome names a resident-guard outcome, for coverage and for the change-point search.
func d1Outcome(f *fitCheck) string {
	pin, decline := f.decide()
	switch {
	case decline != nil && f.pinned:
		return "refuses a pin"
	case decline != nil:
		return "refuses at the floor"
	case pin > 0:
		return "auto-pins"
	case f.noGuard || !f.known():
		return "proceeds unpriced"
	case f.ratio() >= fitWarnRatio:
		return "warns"
	default:
		return "fits"
	}
}

// d1Line is everything the resident guard says of f: its decision, its numbers, and the line guardFit prints or the refusal.
func d1Line(f *fitCheck) string {
	pin, decline := f.decide()
	line := ""
	switch {
	case decline != nil:
		line = "refusal: " + decline.Error() + fmt.Sprintf(" [streamable %v]", decline.DenseStreamable)
	case pin > 0:
		line = "prints: " + f.capNote(pin)
	case f.known() && !f.noGuard && f.ratio() >= fitWarnRatio:
		line = "prints: " + f.warning()
	}
	return fmt.Sprintf("avail %d: %s pin %d known %v need %d budget %d ratio %.6f | %s | arithmetic: %s",
		f.availBytes, d1Outcome(f), pin, f.known(), f.need(), f.budget(), f.ratio(), line, f.arithmetic())
}

// TestDecisionCensus records the census and holds it to the golden for this host class (G-MM1-C1, C3). Determinism is
// TestDecisionCensus_twoRunsAgree's (C2) and TestDecisionCensus_secondProcess's, so a lane that checks each host class
// against its golden pays for one build.
func TestDecisionCensus(t *testing.T) {
	c1 := buildCensus(t)
	censusTotalHere = c1.total()
	checkCensusCoverage(t, c1)
	class := censusHostClass()
	t.Logf("host class %q; %d groups; census %s", class, len(c1.groups), c1.total())
	if *censusDump != "" {
		writeCensusDump(t, c1, *censusDump)
	}
	if *censusUpdate {
		writeCensusGoldenDir(t, censusGoldenPath(), class, c1.hashes())
		t.Logf("wrote %s for host class %q", censusGoldenPath(), class)
		return
	}
	want, recorded, found := readCensusGoldenDir(t, censusGoldenPath())
	skip, err := checkCensusGoldenClass(found, recorded, class, censusGoldenPath())
	if err != nil {
		t.Fatal(err)
	}
	if skip {
		t.Skipf("host class %q has no census golden (%s): a capture run (census %s). Record it with -census.update on this host", class, censusGoldenPath(), c1.total())
	}
	got := c1.hashes()
	var diffs []string
	for k, h := range want {
		switch g, ok := got[k]; {
		case !ok:
			diffs = append(diffs, "missing: "+k)
		case g != h:
			diffs = append(diffs, "changed: "+k)
		}
	}
	for k := range got {
		if _, ok := want[k]; !ok {
			diffs = append(diffs, "added: "+k)
		}
	}
	if len(diffs) == 0 {
		return
	}
	slices.Sort(diffs)
	t.Errorf("the census differs from the golden in %d group(s); the full text is in decoder/%s, to diff against the base's -census.dump:\n  %s",
		len(diffs), censusFailureDump, strings.Join(diffs[:min(len(diffs), 40)], "\n  "))
	writeCensusDump(t, c1, censusFailureDump)
}

// censusTotalHere is the total of the census TestDecisionCensus built in this process, once it has. A whole-package run has all three
// census tests in one process, so the others need not pay for their own first build; a census is minutes on CI's slower hosts.
var censusTotalHere string

// TestDecisionCensus_twoRunsAgree (G-MM1-C2) builds the census a second time in this process and requires the first's total. Run alone it
// builds both; after TestDecisionCensus it builds one. The OS lanes skip it: the Linux shard that runs it names it in ci.yml.
func TestDecisionCensus_twoRunsAgree(t *testing.T) {
	first, ref := censusTotalHere, (*census)(nil)
	if first == "" {
		ref = buildCensus(t)
		first = ref.total()
	}
	c2 := buildCensus(t)
	if first == c2.total() {
		return
	}
	var diff []string
	if ref != nil {
		for k, v := range ref.groups {
			if w := c2.groups[k]; w != v && len(diff) < 3 {
				diff = append(diff, fmt.Sprintf("%s\n  first:  %.600s\n  second: %.600s", k, v, w))
			}
		}
	}
	t.Fatalf("two runs in one process differ (G-MM1-C2): %s, %s\n%s", first, c2.total(), strings.Join(diff, "\n"))
}

// TestDecisionCensus_secondProcess (G-MM1-C2) runs the census in a fresh process and requires the same total as this one.
func TestDecisionCensus_secondProcess(t *testing.T) {
	if os.Getenv("GOINFER_CENSUS_CHILD") == "1" {
		fmt.Printf("census-total %s\n", buildCensus(t).total())
		return
	}
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	here := censusTotalHere
	if here == "" {
		here = buildCensus(t).total()
	}
	cmd := newCensusChild(exe)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("child: %v\n%s", err, out)
	}
	if !strings.Contains(string(out), "census-total "+here) {
		t.Errorf("a second process computed another census (want %s):\n%s", here, lastLines(string(out), 5))
	}
}

func lastLines(s string, n int) string {
	ls := strings.Split(strings.TrimSpace(s), "\n")
	return strings.Join(ls[max(0, len(ls)-n):], "\n")
}

const censusMetaFile = "_meta.txt"

// censusGoldenPath is this host's sharded golden directory: testdata/census/<GOARCH>, with "-metal" where the host plans
// WebGPU as Metal (darwin). _meta.txt names the full host class (censusHostClass), so a host whose quantization sizes differ
// from the recorded class's fails instead of silently reading a wrong golden.
func censusGoldenPath() string { return censusGoldenPathFor(runtime.GOARCH, !memprice.WebGPUVulkan) }

func censusGoldenPathFor(arch string, metal bool) string {
	if metal {
		arch += "-metal"
	}
	return filepath.Join(censusGoldenDir, arch)
}

// censusShardName maps a census group key to its per-fixture shard filename (without .txt.gz).
// Fixture keys have the form "D<n> <fixture-path>[@<ctx>] | ..."; stripping "@..." groups both
// context variants of one fixture in one shard. Non-fixture keys ("loads", "D6 ...", "D7 WebGPUCtxCeiling")
// go into "_global".
func censusShardName(key string) string {
	parts := strings.SplitN(key, " ", 3)
	if len(parts) >= 2 && strings.Contains(parts[1], "/") {
		base, _, _ := strings.Cut(parts[1], "@")
		return strings.ReplaceAll(base, "/", "__")
	}
	return "_global"
}

// readCensusGoldenDir reads a host class's sharded golden directory: _meta.txt ("# class <host class>") plus one
// <shard>.txt.gz per fixture ("<key>\t<hash>" in key order). Returns found=false only when _meta.txt does not exist.
func readCensusGoldenDir(t *testing.T, dir string) (groups map[string]string, recordedClass string, found bool) {
	t.Helper()
	metaPath := filepath.Join(dir, censusMetaFile)
	metaBytes, err := os.ReadFile(metaPath)
	if errors.Is(err, os.ErrNotExist) {
		return nil, "", false
	}
	if err != nil {
		t.Fatal(err)
	}
	metaLine := strings.TrimSuffix(string(metaBytes), "\n")
	class, ok := strings.CutPrefix(metaLine, "# class ")
	if !ok || strings.Contains(class, "\n") || class == "" {
		t.Fatalf("%s: bad header %q", metaPath, metaLine)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	groups = make(map[string]string)
	for _, e := range entries {
		name := e.Name()
		if !strings.HasSuffix(name, ".txt.gz") {
			continue
		}
		shard := strings.TrimSuffix(name, ".txt.gz")
		p := filepath.Join(dir, name)
		f, err := os.Open(p)
		if err != nil {
			t.Fatal(err)
		}
		zr, err := gzip.NewReader(f)
		if err != nil {
			f.Close()
			t.Fatalf("%s: %v", p, err)
		}
		b, err := io.ReadAll(zr)
		zr.Close()
		f.Close()
		if err != nil {
			t.Fatalf("%s: %v", p, err)
		}
		shardGroups, err := decodeCensusShard(shard, string(b))
		if err != nil {
			t.Fatalf("%s: %v", p, err)
		}
		for k, h := range shardGroups {
			if _, dup := groups[k]; dup {
				t.Fatalf("%s: duplicate group %q across shards", p, k)
			}
			groups[k] = h
		}
	}
	return groups, class, true
}

// decodeCensusShard parses one shard's lines ("<key>\t<hash>\n"), checking sort order, uniqueness, and that every key
// belongs to shard.
func decodeCensusShard(shard, text string) (map[string]string, error) {
	if text == "" {
		return nil, errors.New("empty shard")
	}
	lines := strings.Split(strings.TrimSuffix(text, "\n"), "\n")
	out := make(map[string]string, len(lines))
	prev := ""
	for _, l := range lines {
		k, h, ok := strings.Cut(l, "\t")
		if !ok {
			return nil, fmt.Errorf("a line with no tab: %q", l)
		}
		if prev != "" && k <= prev {
			return nil, fmt.Errorf("group %q is out of order or repeated after %q", k, prev)
		}
		if got := censusShardName(k); got != shard {
			return nil, fmt.Errorf("group %q belongs in shard %q, not %q", k, got, shard)
		}
		prev = k
		out[k] = h
	}
	return out, nil
}

// checkCensusGoldenClass decides what this host's golden directory means. No directory: an unrecorded host class, a capture run (skip).
// A directory recorded for another class string than this host's (a changed quantization size, say) is an error naming both, not a skip:
// a skip is not a pass, and the golden would otherwise stop guarding this host unseen.
func checkCensusGoldenClass(found bool, recorded, class, path string) (skip bool, err error) {
	if !found {
		return true, nil
	}
	if recorded != class {
		return false, fmt.Errorf("%s was recorded for host class %q, but this host is %q: re-record it with -census.update (or fix the class string if the quantization sizes changed by mistake)", path, recorded, class)
	}
	return false, nil
}

// writeCensusGoldenDir writes _meta.txt and one <shard>.txt.gz per fixture under dir, rewriting only files whose bytes changed
// and removing stale *.txt.gz files for fixtures no longer present.
func writeCensusGoldenDir(t *testing.T, dir, class string, groups map[string]string) {
	t.Helper()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	metaPath := filepath.Join(dir, censusMetaFile)
	metaWant := []byte("# class " + class + "\n")
	if cur, err := os.ReadFile(metaPath); err != nil || !bytes.Equal(cur, metaWant) {
		if err := os.WriteFile(metaPath, metaWant, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	byShard := make(map[string][]string)
	for k := range groups {
		if strings.ContainsAny(k, "\t\n") {
			t.Fatalf("a group key holds a tab or a newline: %q", k)
		}
		s := censusShardName(k)
		byShard[s] = append(byShard[s], k)
	}
	keep := make(map[string]bool, len(byShard))
	for shard, keys := range byShard {
		slices.Sort(keys)
		var sb strings.Builder
		for _, k := range keys {
			sb.WriteString(k + "\t" + groups[k] + "\n")
		}
		var gz bytes.Buffer
		zw, _ := gzip.NewWriterLevel(&gz, gzip.BestCompression)
		zw.ModTime = zeroTime // a byte-identical file for identical content
		if _, err := zw.Write([]byte(sb.String())); err != nil {
			t.Fatal(err)
		}
		if err := zw.Close(); err != nil {
			t.Fatal(err)
		}
		name := shard + ".txt.gz"
		keep[name] = true
		p := filepath.Join(dir, name)
		if cur, err := os.ReadFile(p); err != nil || !bytes.Equal(cur, gz.Bytes()) {
			if err := os.WriteFile(p, gz.Bytes(), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		name := e.Name()
		if strings.HasSuffix(name, ".txt.gz") && !keep[name] {
			if err := os.Remove(filepath.Join(dir, name)); err != nil {
				t.Fatal(err)
			}
		}
	}
}

func writeCensusDump(t *testing.T, c *census, path string) {
	t.Helper()
	keys := make([]string, 0, len(c.groups))
	for k := range c.groups {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	var sb strings.Builder
	for _, k := range keys {
		sb.WriteString("## " + k + "\n" + c.groups[k] + "\n")
	}
	out := []byte(sb.String())
	if strings.HasSuffix(path, ".gz") {
		var buf bytes.Buffer
		zw := gzip.NewWriter(&buf)
		if _, err := zw.Write(out); err != nil {
			t.Fatal(err)
		}
		if err := zw.Close(); err != nil {
			t.Fatal(err)
		}
		out = buf.Bytes()
	}
	if err := os.WriteFile(path, out, 0o644); err != nil {
		t.Fatal(err)
	}
}

// checkCensusCoverage is G-MM1-C1: every outcome of every decision reached at least once.
func checkCensusCoverage(t *testing.T, c *census) {
	t.Helper()
	want := map[string][]string{
		"D1": {"proceeds unpriced", "fits", "warns", "auto-pins", "refuses a pin", "refuses at the floor", "refuses streamable", "cuda build peak"},
		"D2": {"proceeds unpriced", "fits", "auto-pins", "refuses a pin", "refuses at the floor"},
		"D3": {"cpu resident", "cpu weight-paged", "cuda resident", "cuda decline", "metal resident", "metal decline", "webgpu resident", "webgpu decline", "shrinks the context"},
		"D4": {"off or unknown", "fits at the candidate", "shrinks", "floor"},
		"D5": {"admitted", "refused", "unknown proceeds"},
		"D6": {"explicit", "auto from available", "unknown"},
		"D7": {"cpu", "cuda", "metal", "webgpu"},
	}
	for d, outs := range want {
		for _, o := range outs {
			if !c.outcomes[d][o] {
				t.Errorf("G-MM1-C1: %s never reached %q", d, o)
			}
		}
	}
}

// TestCensusGolden_roundTripAndClassGuard holds the sharded per-class golden's encoding: a write reads back to the same groups,
// fixture keys and @ctx variants share one shard while non-fixture keys land in _global, stale shards are pruned on rewrite, and
// a golden recorded for another class string than this host's fails naming both instead of skipping.
func TestCensusGolden_roundTripAndClassGuard(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "amd64")
	in := map[string]string{
		"D2 testdata/b-tiny | cpu":        "02",
		"D1 testdata/a-tiny | cpu":        "01",
		"D1 testdata/a-tiny@131072 | cpu": "03",
		"loads":                           "04",
	}
	writeCensusGoldenDir(t, dir, "amd64 f32=4", in)
	out, recorded, ok := readCensusGoldenDir(t, dir)
	if !ok || recorded != "amd64 f32=4" || len(out) != 4 || out["D1 testdata/a-tiny@131072 | cpu"] != "03" || out["loads"] != "04" {
		t.Fatalf("round trip: %v %+v", ok, out)
	}
	// Verify shard layout: a-tiny and a-tiny@131072 share one shard; stale shard is removed on rewrite.
	if _, err := os.Stat(filepath.Join(dir, "testdata__a-tiny.txt.gz")); err != nil {
		t.Fatalf("expected testdata__a-tiny.txt.gz: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "_global.txt.gz")); err != nil {
		t.Fatalf("expected _global.txt.gz: %v", err)
	}
	delete(in, "D2 testdata/b-tiny | cpu")
	writeCensusGoldenDir(t, dir, "amd64 f32=4", in)
	if _, err := os.Stat(filepath.Join(dir, "testdata__b-tiny.txt.gz")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("stale shard testdata__b-tiny.txt.gz was not removed: %v", err)
	}
	for name, text := range map[string]string{
		"repeated":     "D1 testdata/a-tiny | cpu\t1\nD1 testdata/a-tiny | cpu\t2\n",
		"out of order": "D2 testdata/a-tiny | cpu\t1\nD1 testdata/a-tiny | cpu\t2\n",
		"no tab":       "D1 testdata/a-tiny | cpu 1\n",
		"empty":        "",
		"wrong shard":  "D1 testdata/other-tiny | cpu\t1\n",
	} {
		if _, err := decodeCensusShard("testdata__a-tiny", text); err == nil {
			t.Errorf("a %s shard decoded without an error", name)
		}
	}
	// The decision on a directory: absent is a skip; present for this class passes; present for another class string is an error that
	// names both (a skip would let the golden stop guarding this host).
	if skip, err := checkCensusGoldenClass(false, "", "amd64 f32=4", dir); !skip || err != nil {
		t.Errorf("no dir: skip %v, err %v; want a skip", skip, err)
	}
	if skip, err := checkCensusGoldenClass(true, "amd64 f32=4", "amd64 f32=4", dir); skip || err != nil {
		t.Errorf("a matching dir: skip %v, err %v; want neither", skip, err)
	}
	skip, err := checkCensusGoldenClass(true, "amd64 f32=4", "amd64 f32=4 int4=1.125", dir)
	if skip || err == nil || !strings.Contains(err.Error(), "amd64 f32=4 int4=1.125") || !strings.Contains(err.Error(), `"amd64 f32=4"`) {
		t.Errorf("a dir for another class string: skip %v, err %v; want an error naming both", skip, err)
	}
}

// TestCensusDump_gzipRoundTrip: the dump TestDecisionCensus leaves for CI (censusFailureDump) is gzip that reads back as every group's
// full text, key by key.
func TestCensusDump_gzipRoundTrip(t *testing.T) {
	c := &census{groups: map[string]string{"D1 testdata/a-tiny | cpu": "avail 1: fits\navail 2: fits", "loads": "2 loaded"}}
	path := filepath.Join(t.TempDir(), censusFailureDump)
	writeCensusDump(t, c, path)
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	zr, err := gzip.NewReader(f)
	if err != nil {
		t.Fatalf("the dump is not gzip: %v", err)
	}
	got, err := io.ReadAll(zr)
	if err != nil {
		t.Fatal(err)
	}
	if want := "## D1 testdata/a-tiny | cpu\navail 1: fits\navail 2: fits\n## loads\n2 loaded\n"; string(got) != want {
		t.Errorf("dump reads back as %q, want %q", got, want)
	}
}
