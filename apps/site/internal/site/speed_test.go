package site

import (
	"encoding/json"
	"html"
	"math/big"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

func r(s string) *big.Rat { return rat(json.Number(s)) }

// bar finds an engine's bar.
func bar(t *testing.T, c *Chart, engine string) Bar {
	t.Helper()
	for _, b := range c.Bars {
		if b.Engine == engine {
			return b
		}
	}
	t.Fatalf("%s has no %s bar", c.Key, engine)
	return Bar{}
}

func winners(c *Chart) string {
	var w []string
	for _, b := range c.Bars {
		if b.Best {
			w = append(w, b.Engine)
		}
	}
	return strings.Join(w, " ")
}

// The committed figures are what the grader output gives now.
func TestSpeedData_isWhatTheGradersGive(t *testing.T) {
	in := realInputs(t)
	if err := CheckSpeed(repoRoot, in); err != nil {
		t.Fatal(err)
	}
	if len(in.SpeedData.Cells) == 0 || len(in.SpeedData.Conversation.Requests) != 4 {
		t.Fatalf("%d cells and %d requests: the check would be vacuous", len(in.SpeedData.Cells), len(in.SpeedData.Conversation.Requests))
	}
}

// speedRoot is a repo holding one grader file, its record and the speed.json that they give.
func speedRoot(t *testing.T) (string, *Inputs) {
	t.Helper()
	root := t.TempDir()
	put := func(rel, body string) {
		p := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	put("rec/README.md", "boost was\noff")
	put("rec/grade.txt", "a heading\n"+`{"model":"a","depth":128,"config":"greedy","peer":"ollama","goinfer":[10.5,11],"peer_runs":[9,9],"outcome":"AHEAD"}`+"\n")
	put("rec/lc/lc-requests.jsonl", `{"pass":"A1","request":"r1","wall_s":1}
{"pass":"B1","request":"r1","wall_s":2}
{"pass":"A2","request":"r1","wall_s":1}
{"pass":"B2","request":"r1","wall_s":2}
`)
	for _, p := range []string{"A1", "A2", "B1", "B2"} {
		put("rec/lc/"+p+".mem.tsv", "1 2048 0 100\n2 1024 0 x\n")
	}
	src := &SpeedSources{Record: "rec", Grades: []GradeFile{{Machine: "cpu", File: "grade.txt", Decode: "median"}},
		Machines: []SpeedMachine{{Key: "cpu", Peers: []string{"ollama"}, Facts: []string{"boost was off"}}}}
	src.Conversation.Dir = "lc"
	src.Conversation.Requests = append(src.Conversation.Requests, struct {
		ID    string `json:"id"`
		Title string `json:"title"`
		Unit  string `json:"unit"`
	}{ID: "r1"})
	b, err := GenerateSpeed(root, src)
	if err != nil {
		t.Fatal(err)
	}
	put(speedDir+"/speed.json", string(b))
	return root, &Inputs{SpeedSources: src}
}

func TestCheckSpeed_refusesDrift(t *testing.T) {
	root, in := speedRoot(t)
	if err := CheckSpeed(root, in); err != nil {
		t.Fatalf("matching files must pass: %v", err)
	}
	file := filepath.Join(root, filepath.FromSlash(speedDir), "speed.json")
	b, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	edited := strings.Replace(string(b), "10.5", "12.5", 1)
	if edited == string(b) {
		t.Fatal("the figure to edit is not in speed.json")
	}
	if err := os.WriteFile(file, []byte(edited), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := CheckSpeed(root, in); err == nil || !strings.Contains(err.Error(), "go run ./cmd/speed") {
		t.Errorf("an edited figure must be refused with the command that fixes it, got %v", err)
	}
	if err := os.WriteFile(file, b, 0o644); err != nil {
		t.Fatal(err)
	}
	in.SpeedSources.Machines[0].Facts = []string{"boost was on"}
	if err := CheckSpeed(root, in); err == nil || !strings.Contains(err.Error(), "boost was on") {
		t.Errorf("a fact the record lacks must be refused, got %v", err)
	}
}

func TestChart_rules(t *testing.T) {
	for _, tc := range []struct {
		name, kind string
		goinfer    string
		peers      []entry
		o          chartOptions
		best, note string
		gaps       map[string]string
	}{
		{"goinfer best", "decode", "100", []entry{{"ollama", r("80"), "AHEAD"}, {"llamacpp", r("90"), "AHEAD"}}, chartOptions{},
			"goinfer", "", map[string]string{"goinfer": "", "ollama": "20% slower", "llamacpp": "10% slower"}},
		{"another engine best", "decode", "80", []entry{{"ollama", r("100"), "BEHIND"}, {"llamacpp", r("90"), "BEHIND"}}, chartOptions{},
			"ollama", "", map[string]string{"goinfer": "20% slower", "llamacpp": "10% slower"}},
		{"a tie with goinfer", "decode", "100", []entry{{"ollama", r("99"), "LEVEL"}, {"llamacpp", r("90"), "AHEAD"}}, chartOptions{},
			"goinfer ollama", "", map[string]string{"llamacpp": "10% slower"}},
		{"a tie between the others", "decode", "80", []entry{{"ollama", r("100"), "BEHIND"}, {"llamacpp", r("98"), "BEHIND"}}, chartOptions{},
			"ollama llamacpp", "", map[string]string{"goinfer": "20% slower"}},
		{"level with a slightly better engine", "decode", "99", []entry{{"ollama", r("100"), "LEVEL"}}, chartOptions{},
			"goinfer ollama", "", nil},
		{"the figure leads and the grade does not", "decode", "100", []entry{{"ollama", r("80"), "AMBIGUOUS-HIGH"}}, chartOptions{},
			"", "No winner: too close to call", map[string]string{"ollama": ""}},
		{"uneven runs", "ttft", "100", []entry{{"ollama", r("150"), "AMBIGUOUS-HIGH"}}, chartOptions{uneven: true},
			"", "No winner: the runs were too uneven to call", nil},
		{"a shorter time is better", "ttft", "150", []entry{{"ollama", r("100"), "BEHIND"}}, chartOptions{},
			"ollama", "", map[string]string{"goinfer": "50% longer"}},
		{"just under twice the time", "ttft", "199", []entry{{"ollama", r("100"), "BEHIND"}}, chartOptions{},
			"ollama", "", map[string]string{"goinfer": "99% longer"}},
		{"twice the time", "ttft", "200", []entry{{"ollama", r("100"), "BEHIND"}}, chartOptions{},
			"ollama", "", map[string]string{"goinfer": "2.0× as long"}},
		{"twice the memory", "mem_host", "250", []entry{{"ollama", r("100"), "HIGHER"}}, chartOptions{},
			"ollama", "", map[string]string{"goinfer": "2.5× as much"}},
		{"more memory", "mem_host", "110", []entry{{"ollama", r("100"), "HIGHER"}}, chartOptions{},
			"ollama", "", map[string]string{"goinfer": "10% more"}},
		{"memory within 5% is shared", "mem_host", "100", []entry{{"ollama", r("104"), "LOWER"}}, chartOptions{},
			"goinfer ollama", "", nil},
		{"memory whose lead changed", "mem_host", "100", []entry{{"ollama", r("120"), "UNSETTLED"}}, chartOptions{uneven: true},
			"", "No winner: the gap did not hold for the whole session", nil},
		{"figures with no grade", "mem_host", "100", []entry{{"ollama", r("200"), ""}}, chartOptions{ungraded: true},
			"", "No winner: not graded", nil},
		{"one engine not measured", "decode", "100", []entry{{"ollama", nil, ""}, {"llamacpp", r("90"), "AHEAD"}}, chartOptions{},
			"goinfer", "", map[string]string{"ollama": "", "llamacpp": "10% slower"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := newChart("k", tc.kind, []*big.Rat{r(tc.goinfer)}, tc.peers, tc.o)
			if got := winners(c); got != tc.best {
				t.Errorf("best %q, want %q", got, tc.best)
			}
			if c.Note != tc.note {
				t.Errorf("note %q, want %q", c.Note, tc.note)
			}
			for e, want := range tc.gaps {
				if got := bar(t, c, e).Gap; got != want {
					t.Errorf("%s gap %q, want %q", e, got, want)
				}
			}
		})
	}
	// An engine with no run has no figure and no bar, and a chart with no goinfer run has no winner.
	c := newChart("k", "decode", []*big.Rat{r("100")}, []entry{{"ollama", nil, ""}}, chartOptions{})
	if b := bar(t, c, "ollama"); b.Value != "" || b.Width != "" || winners(c) != "" || c.Note != "" {
		t.Errorf("an unmeasured engine: %+v, best %q, note %q", b, winners(c), c.Note)
	}
	if c := newChart("k", "ttft", nil, []entry{{"ollama", nil, ""}}, chartOptions{}); c.Measured() {
		t.Error("a chart with no run must say nothing was measured")
	}
}

func TestChart_widthsAndText(t *testing.T) {
	c := newChart("k", "decode", []*big.Rat{r("50")}, []entry{{"ollama", r("200"), "BEHIND"}, {"llamacpp", r("100"), "BEHIND"}}, chartOptions{})
	for e, want := range map[string]string{"goinfer": "25.0", "ollama": "100.0", "llamacpp": "50.0"} {
		if got := bar(t, c, e).Width; got != want {
			t.Errorf("%s width %s, want %s", e, got, want)
		}
	}
	// goinfer is timed again for each pairing: figures that round apart are a range, and the bar is their mean.
	c = newChart("k", "decode", []*big.Rat{r("28.04"), r("27.94")}, []entry{{"ollama", r("10"), "AHEAD"}}, chartOptions{})
	if got := bar(t, c, "goinfer").Value; got != "27.9–28.0" {
		t.Errorf("range %q", got)
	}
	for _, tc := range []struct{ got, want string }{
		{secondsText(r("35.45")), "0.035"}, {secondsText(r("1245")), "1.25"}, {secondsText(r("49183")), "49.2"},
		{gbText(r("1024")), "1.07"}, {gbText(r("20480")), "21.5"}, {rateText(r("2.25")), "2.3"},
	} {
		if tc.got != tc.want {
			t.Errorf("printed %s, want %s", tc.got, tc.want)
		}
	}
}

// Every bar sits in its list's own columns, so a long figure or gap cannot shorten one engine's track.
func TestChart_barsShareOneTrack(t *testing.T) {
	css, err := assetFS.ReadFile("assets/site.css")
	if err != nil {
		t.Fatal(err)
	}
	rule := func(sel string) string {
		_, rest, ok := strings.Cut(string(css), "\n"+sel+"{")
		if !ok {
			t.Fatalf("no rule %s", sel)
		}
		body, _, _ := strings.Cut(rest, "}")
		return body
	}
	if b := rule(".bc li"); !strings.Contains(b, "grid-template-columns:subgrid") || !strings.Contains(b, "grid-column:1/-1") {
		t.Errorf(".bc li does not take the list's columns: %s", b)
	}
	if b := rule(".bc ul"); !strings.Contains(b, "minmax(0,1fr)") {
		t.Errorf(".bc ul has no flexible track column: %s", b)
	}
}

func realSpeeds(t *testing.T) (*Model, map[string]*SpeedSection) {
	t.Helper()
	m, err := Derive(realInputs(t))
	if err != nil {
		t.Fatal(err)
	}
	by := map[string]*SpeedSection{}
	for _, s := range m.Speeds.Sections {
		by[s.Key] = s
	}
	return m, by
}

// The sentence over each machine's charts holds only while the charts say the same.
func TestSpeedSentences_holdAgainstTheCharts(t *testing.T) {
	m, by := realSpeeds(t)
	const writing, wait = 0, 1
	gi := func(c *SpeedCard, i int) Bar { return c.Charts[i].GoinferBar() }
	ratio := func(c *Chart) float64 { // goinfer's bar over the shortest
		least, own := 100.0, 0.0
		for _, b := range c.Bars {
			if b.Value == "" {
				continue
			}
			w, _ := r(b.Width).Float64()
			least = min(least, w)
			if b.Goinfer {
				own = w
			}
		}
		return own / least
	}
	uneven := 0
	for _, c := range by["cuda"].Cards {
		if winners(c.Charts[writing]) != "goinfer" {
			t.Errorf("cuda %s: goinfer does not write fastest", c.Model.Name)
		}
		if ratio(c.Charts[wait]) <= 1 {
			t.Errorf("cuda %s: goinfer's first token does not take longer", c.Model.Name)
		}
		if strings.Contains(c.Charts[wait].Note, "too uneven") {
			uneven++
		}
		if c.Charts[2].Title != "Graphics memory" || !strings.Contains(gi(c, 2).Gap, "m") {
			t.Errorf("cuda %s: goinfer does not use more graphics memory (%+v)", c.Model.Name, gi(c, 2))
		}
	}
	if uneven != 3 {
		t.Errorf("cuda: %d first-token charts were too uneven to call, and the sentence says three", uneven)
	}
	for _, c := range by["mac"].Cards {
		switch w := c.Charts[writing]; c.Model.Key {
		case "0.5B":
			if winners(w) != "" || !strings.Contains(w.Note, "too uneven") {
				t.Errorf("mac 0.5B: best is %q (%s), and the sentence says the runs were too uneven", winners(w), w.Note)
			}
		case "phi3-mini":
			if winners(w) != "mlx" {
				t.Errorf("mac Phi-3 mini: best is %q, and the sentence says mlx-lm writes fastest", winners(w))
			}
		case "1.5B", "7B": // held to their grades below
		default:
			t.Errorf("mac: the sentence says nothing about %s", c.Model.Name)
		}
	}
	macAhead := 0
	data := realInputs(t).SpeedData
	for _, c := range data.Cells {
		if c.Machine == "cuda" && c.Kind == "ttft" && c.N == shortWait && !slices.Contains([]string{"BEHIND", "AMBIGUOUS-LOW", "VOID"}, c.Outcome) {
			t.Errorf("cuda %s first token against %s is %s: the sentence says it takes longer", c.Model, c.Peer, c.Outcome)
		}
		if c.Machine == "mac" && c.Kind == "decode" && c.N == shortPrompt && c.Peer != "mlx" && (c.Model == "1.5B" || c.Model == "7B") {
			macAhead++
			if c.Outcome != "AHEAD" {
				t.Errorf("mac %s against %s is %s, and the sentence needs AHEAD", c.Model, c.Peer, c.Outcome)
			}
		}
	}
	if macAhead != 4 {
		t.Errorf("mac: %d cells of the 1.5B and 7B against Ollama and llama.cpp, want 4", macAhead)
	}
	if !strings.Contains(by["cpu"].Sentence, "writes 5 to 16% slower") {
		t.Errorf("cpu sentence %q", by["cpu"].Sentence)
	}
	lower, all := 0, 0
	for _, c := range by["cpu"].Cards {
		if gi(c, writing).Best {
			t.Errorf("cpu %s: goinfer is not slower", c.Model.Name)
		}
		if v := ratio(c.Charts[wait]); c.Model.Key == "G20" && (v < 1.8 || v >= 2) {
			t.Errorf("cpu gpt-oss 20B's first token is %.2f times the fastest, not nearly twice", v)
		}
	}
	for _, c := range data.Cells {
		if c.Machine == "cpu" && c.Kind == "decode" && c.N == shortPrompt {
			all++
			if c.Host.Label == "LOWER" {
				lower++
			}
		}
	}
	if 2*lower <= all {
		t.Errorf("cpu: less memory in only %d of %d comparisons", lower, all)
	}
	conv := m.Speeds.Families["qwen3_5_moe"][0].Blocks[0].Groups[0].Charts
	for _, c := range conv[:4] {
		want := "goinfer"
		if c.Key == "lc|r4" {
			want = "llamacpp"
		}
		if best := winners(c); best != want {
			t.Errorf("%s: best is %q, and the sentence needs %q", c.Key, best, want)
		}
	}
}

// A chart replaces the older claims on the same checkpoint and machine, everywhere the site shows them.
func TestDerive_chartsReplaceOlderClaims(t *testing.T) {
	m, _ := realSpeeds(t)
	covered, kept := 0, 0
	for _, c := range m.Vetted {
		for _, mc := range m.Machines {
			if m.Speeds.Writing(c.ID, mc.Key) == nil {
				if c.Speed[mc.Key] != nil {
					kept++
				}
				continue
			}
			covered++
			if c.Speed[mc.Key] != nil || len(c.TTFT[mc.Key]) > 0 {
				t.Errorf("%s on %s shows an older claim beside its charts", c.ID, mc.Key)
			}
			_, by := m.Gaps(c.Family, c)
			if len(by[mc.Key]) > 0 {
				t.Errorf("%s on %s has charts and the gap list says %q", c.ID, mc.Key, by[mc.Key])
			}
		}
	}
	if covered == 0 || kept == 0 {
		t.Fatalf("%d covered and %d kept: the check needs both", covered, kept)
	}
}

// Verify refuses a page whose chart lost a bar, a figure or a badge.
func TestVerify_refusesAWrongChart(t *testing.T) {
	c := newChart("k", "decode", []*big.Rat{r("100")}, []entry{{"ollama", r("80"), "AHEAD"}}, chartOptions{})
	page := `<div data-k="k"><ul><li data-e="goinfer"><b>100.0</b><span>▲ Best</span></li><li data-e="ollama"><b>80.0</b><span>20% slower</span></li></ul></div>`
	if bad := missingCharts(page, "p", []*Chart{c}); len(bad) > 0 {
		t.Fatalf("a right page must pass: %v", bad)
	}
	for _, edit := range [][2]string{{"80.0", "81.0"}, {"▲ Best", ""}, {"20% slower", "21% slower"}, {"</b><span>20%", "</b><span>▲ Best 20%"}, {`data-e="ollama"`, `data-e="x"`}, {`data-k="k"`, `data-k="j"`}} {
		if bad := missingCharts(strings.Replace(page, edit[0], edit[1], 1), "p", []*Chart{c}); len(bad) == 0 {
			t.Errorf("%q changed to %q must be refused", edit[0], edit[1])
		}
	}
}

// Without the script every machine's charts show and the filter, which would do nothing, does not.
func TestBuild_speedSectionNeedsNoScript(t *testing.T) {
	needRepo(t)
	out := t.TempDir()
	if _, err := Build(repoRoot, out, DefaultConfig()); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(filepath.Join(out, "models", "index.html"))
	if err != nil {
		t.Fatal(err)
	}
	page := string(b)
	ledger, speed, speech := strings.Index(page, `id="ledger"`), strings.Index(page, `id="speed"`), strings.Index(page, `id="speech"`)
	if !(0 < ledger && ledger < speed && speed < speech) {
		t.Errorf("the family list (%d) must come before the speed section (%d), and that before Speech (%d)", ledger, speed, speech)
	}
	if !strings.Contains(page, `id="showbar" role="group" aria-label="Machines shown" hidden`) {
		t.Error("the filter must start hidden")
	}
	if strings.Contains(page, "data-show=") {
		t.Error("the page must not choose a machine's charts by itself")
	}
	if n := strings.Count(page, `class="mb"`); n != 3 {
		t.Errorf("%d machines, want 3", n)
	}
	if strings.Contains(page, "tok/s") || strings.Contains(page, "tokens a second") {
		t.Error("the Models page must say tokens per second")
	}
	if !strings.Contains(page, "</i> Best</span>") {
		t.Error("the badge must carry its word, not only its arrow")
	}
}

var (
	htmlTag   = regexp.MustCompile(`<[^>]*>`)
	cpuOnlyRE = regexp.MustCompile(`(?i)cpu[- ]only|\bon the cpu\b|not eligible to live on a gpu|GPU-resident\s+no\b`)
)

// cpuOnlyClaims lists the text in a piece of a page that says the CPU is where a model runs. The processor-only machine's
// own name says "CPU only" and is not such a claim.
func cpuOnlyClaims(piece string, machines []Machine) []string {
	text := strings.Join(strings.Fields(html.UnescapeString(htmlTag.ReplaceAllString(piece, " "))), " ")
	for _, m := range machines {
		text = strings.NewReplacer(m.Name, "", m.Label, "").Replace(text)
	}
	return cpuOnlyRE.FindAllString(text, -1)
}

// A family with a goinfer figure from a GPU is not called CPU-only on its page, in the family list, on its card or on Home.
func TestBuild_measuredOnAGPUIsNotCalledCPUOnly(t *testing.T) {
	m, _ := realSpeeds(t)
	out := t.TempDir()
	if _, err := m.Render(out, DefaultConfig(), nil); err != nil {
		t.Fatal(err)
	}
	read := func(rel string) string {
		b, err := os.ReadFile(filepath.Join(out, filepath.FromSlash(rel)))
		if err != nil {
			t.Fatal(err)
		}
		return string(b)
	}
	models, home := read("models/index.html"), read("index.html")
	// cut returns the element that starts at open and ends at end, and fails when the page has none.
	cut := func(page, where, open, end string) string {
		_, rest, ok := strings.Cut(page, open)
		piece, _, closed := strings.Cut(rest, end)
		if !ok || !closed {
			t.Fatalf("%s: nothing from %q to %q", where, open, end)
		}
		return piece
	}
	checked, outranked := 0, 0
	for _, f := range m.Families {
		if len(f.MeasuredGPU) == 0 {
			continue
		}
		checked++
		if !f.GPUResident {
			outranked++
		}
		pieces := map[string]string{"its page": read("models/" + f.Name + "/index.html"), "the family list": cut(models, f.Name, `data-name="`+f.Name+`"`, "</li>")}
		if !strings.Contains(pieces["the family list"], `data-gpu="1"`) {
			t.Errorf("%s: the \"Runs on a GPU\" filter leaves it out", f.Name)
		}
		for _, c := range f.Checkpoints {
			link := `href="/models/` + f.Name + `/#` + c.ID + `"`
			pieces["the card of "+c.ID] = cut(models, c.ID, `class="vc" `+link, "</a>")
			pieces["the Home row of "+c.ID] = cut(home, c.ID, link, "</li>")
		}
		for where, piece := range pieces {
			if bad := cpuOnlyClaims(piece, m.Machines); len(bad) > 0 {
				t.Errorf("%s was measured on %s, and %s says %q", f.Name, f.MeasuredOn(), where, bad)
			}
		}
	}
	if checked == 0 || outranked == 0 {
		t.Fatalf("%d families measured on a GPU, %d of them not in the matrix: the check needs both", checked, outranked)
	}
	for _, planted := range []string{"Runs on the CPU only today.", `<span class="fit fits">fits</span> <span class="fitnote">on the CPU</span>`, "<span>CPU only</span>", "<dt>GPU-resident</dt><dd>no</dd>"} {
		if len(cpuOnlyClaims(planted, m.Machines)) == 0 {
			t.Errorf("the check misses %q", planted)
		}
	}
}

// A GPU run on one machine says nothing about another kind of GPU, and nothing at all for a family with no run.
func TestFamily_measuredGPU(t *testing.T) {
	apple, card := Machine{Key: "mac", Short: "Mac", GPU: "apple"}, Machine{Key: "cuda", Short: "card", GPU: "nv8"}
	for _, tc := range []struct {
		f     Family
		runs  bool
		kinds string
	}{
		{Family{}, false, ""},
		{Family{MeasuredGPU: []Machine{card}}, true, "nv"},
		{Family{MeasuredGPU: []Machine{card, apple}}, true, "apple nv"},
		{Family{Row: Row{GPUResident: true}}, true, "apple nv"},
	} {
		if tc.f.RunsOnGPU() != tc.runs || tc.f.GPUKinds() != tc.kinds {
			t.Errorf("%+v: runs %v, kinds %q; want %v, %q", tc.f.MeasuredGPU, tc.f.RunsOnGPU(), tc.f.GPUKinds(), tc.runs, tc.kinds)
		}
	}
	m, _ := realSpeeds(t)
	for _, f := range m.Families {
		if f.Name == "granitemoehybrid" {
			common, _ := m.Gaps(f, f.Checkpoints[0])
			if f.RunsOnGPU() || !slices.ContainsFunc(common, func(s string) bool { return strings.Contains(s, "CPU only") }) {
				t.Error("a family with no GPU run must still say it runs on the CPU only")
			}
		}
	}
}
