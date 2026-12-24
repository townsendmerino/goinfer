package site

import (
	"encoding/json"
	"fmt"
	"math/big"
	"slices"
	"strings"
)

// Bar is one engine in a chart.
type Bar struct {
	Engine  string // goinfer, ollama, llamacpp or mlx
	Name    string
	Value   string // "" when there is no valid run
	Width   string // percent of the chart's longest bar
	Best    bool
	Gap     string // how far from the best, said about this engine; "" for the best and when nobody is
	Goinfer bool
}

// Chart is one set of bars on one scale from zero.
type Chart struct {
	Key          string // machine|model|kind|prompt length|what
	Title, Unit  string
	LongerBetter bool
	Bars         []Bar  // goinfer first
	Note         string // why no engine is marked best; "" when one is
}

// GoinferBar is goinfer's own bar.
func (c *Chart) GoinferBar() Bar { return c.Bars[0] }

// Measured reports whether any engine has a figure.
func (c *Chart) Measured() bool {
	return slices.ContainsFunc(c.Bars, func(b Bar) bool { return b.Value != "" })
}

var engineNames = map[string]string{"goinfer": "goinfer", "ollama": "Ollama", "llamacpp": "llama.cpp", "mlx": "mlx-lm"}

// chartKind is what a chart measures: its words, which way is better, and how close counts as a tie.
type chartKind struct {
	title, unit  string
	higherBetter bool
	memory       bool
	format       func(*big.Rat) string
	tie          *big.Rat
}

var (
	speedTie  = big.NewRat(3, 100)
	memoryTie = big.NewRat(5, 100)
	one       = big.NewRat(1, 1)
	hundred   = big.NewRat(100, 1)
)

// places prints an exact number, halves rounded up.
func places(r *big.Rat, n int) string { return r.FloatString(n) }

func rateText(r *big.Rat) string { return places(r, 1) }

// secondsText prints milliseconds as seconds, with more places for a shorter wait.
func secondsText(ms *big.Rat) string {
	s := new(big.Rat).Quo(ms, big.NewRat(1000, 1))
	switch {
	case s.Cmp(one) < 0:
		return places(s, 3)
	case s.Cmp(big.NewRat(10, 1)) < 0:
		return places(s, 2)
	}
	return places(s, 1)
}

// gbText prints MiB as decimal GB.
func gbText(mib *big.Rat) string {
	g := new(big.Rat).Mul(mib, big.NewRat(1048576, 1_000_000_000))
	if g.Cmp(big.NewRat(10, 1)) < 0 {
		return places(g, 2)
	}
	return places(g, 1)
}

var chartKinds = map[string]chartKind{
	"decode":     {"Writing speed", "tokens per second", true, false, rateText, speedTie},
	"ttft":       {"First token", "seconds", false, false, secondsText, speedTie},
	"whole":      {"Whole request", "seconds", false, false, secondsText, speedTie},
	"mem_device": {"Graphics memory", "peak GB", false, true, gbText, memoryTie},
	"mem_host":   {"Computer memory", "peak GB", false, true, gbText, memoryTie},
	"mem":        {"Memory", "peak GB", false, true, gbText, memoryTie},
}

// entry is one other engine's figure and goinfer's grade against it; a nil value means no valid run.
type entry struct {
	engine string
	value  *big.Rat
	grade  string
}

// within reports whether v is within tie of top.
func within(v, top, tie *big.Rat) bool {
	d := new(big.Rat).Quo(v, top)
	d.Sub(d, one)
	return d.Abs(d).Cmp(tie) <= 0
}

// best names the engines a chart may mark, or none. The grade decides and the figures only rank: goinfer is best when
// every engine it is not tied with is graded behind it, and another engine is best when goinfer is graded behind it.
func best(k chartKind, values map[string]*big.Rat, peers []entry) map[string]bool {
	ahead, behind := "AHEAD", "BEHIND"
	if k.memory {
		ahead, behind = "LOWER", "HIGHER"
	}
	var measured []entry
	for _, p := range peers {
		if p.value != nil {
			measured = append(measured, p)
		}
	}
	if values["goinfer"] == nil || len(measured) == 0 {
		return nil
	}
	better := func(a, b *big.Rat) bool { return (a.Cmp(b) > 0) == k.higherBetter && a.Cmp(b) != 0 }
	top := entry{engine: "goinfer", value: values["goinfer"]}
	for _, p := range measured {
		if better(p.value, top.value) {
			top = p
		}
	}
	near := func(v *big.Rat) bool { return within(v, top.value, k.tie) }
	out := map[string]bool{top.engine: true}
	if top.engine == "goinfer" {
		for _, p := range measured {
			level := p.grade == "LEVEL"
			if p.grade != ahead && !near(p.value) {
				return nil
			}
			if !k.memory && near(p.value) && p.grade != ahead && !level {
				return nil
			}
			if level || (k.memory && near(p.value)) {
				out[p.engine] = true
			}
		}
		return out
	}
	level := top.grade == "LEVEL"
	if top.grade != behind && (!level || !near(values["goinfer"])) {
		return nil
	}
	for _, p := range measured {
		if near(p.value) {
			out[p.engine] = true
		}
	}
	if level {
		out["goinfer"] = true
	}
	return out
}

// gapText says how far a figure is from the best one.
func gapText(k chartKind, v, best *big.Rat) string {
	r := new(big.Rat).Quo(v, best)
	pct := func(x *big.Rat) string { return places(new(big.Rat).Mul(x, hundred), 0) + "%" }
	if k.higherBetter {
		return pct(new(big.Rat).Sub(one, r)) + " slower"
	}
	more, times := "longer", "as long"
	if k.memory {
		more, times = "more", "as much"
	}
	if r.Cmp(big.NewRat(2, 1)) >= 0 {
		return places(r, 1) + "× " + times
	}
	return pct(new(big.Rat).Sub(r, one)) + " " + more
}

// chartOptions is what a chart needs beyond its figures.
type chartOptions struct {
	title, unit string // replace the kind's own
	ungraded    bool   // the record gives figures and no grade
	uneven      bool   // a cell stopped at its run limit without settling
}

// newChart builds a chart. goinfer holds its figure against each other engine, since each pairing timed goinfer again.
func newChart(key, kind string, goinfer []*big.Rat, peers []entry, o chartOptions) *Chart {
	k := chartKinds[kind]
	c := &Chart{Key: key, Title: k.title, Unit: k.unit, LongerBetter: k.higherBetter}
	if o.title != "" {
		c.Title = o.title
	}
	if o.unit != "" {
		c.Unit = o.unit
	}
	values := map[string]*big.Rat{}
	if len(goinfer) > 0 {
		values["goinfer"] = ratMean(goinfer)
	}
	compared := false
	for _, p := range peers {
		if p.value != nil {
			values[p.engine], compared = p.value, true
		}
	}
	var winners map[string]bool
	switch {
	case o.ungraded:
		c.Note = "No winner: not graded"
	case compared && len(goinfer) > 0:
		winners = best(k, values, peers)
		switch {
		case winners != nil:
		case k.memory:
			c.Note = "No winner: the gap did not hold for the whole session"
		case o.uneven:
			c.Note = "No winner: the runs were too uneven to call"
		default:
			c.Note = "No winner: too close to call"
		}
	}
	longest := new(big.Rat)
	var lead *big.Rat
	for e, v := range values {
		if v.Cmp(longest) > 0 {
			longest = v
		}
		if winners[e] && (lead == nil || (v.Cmp(lead) > 0) == k.higherBetter) {
			lead = v
		}
	}
	add := func(engine string, shown []*big.Rat) {
		b := Bar{Engine: engine, Name: engineNames[engine], Goinfer: engine == "goinfer", Best: winners[engine]}
		if v := values[engine]; v != nil {
			b.Value = rangeText(shown, k.format)
			b.Width = places(new(big.Rat).Mul(new(big.Rat).Quo(v, longest), hundred), 1)
			if lead != nil && !b.Best {
				b.Gap = gapText(k, v, lead)
			}
		}
		c.Bars = append(c.Bars, b)
	}
	add("goinfer", goinfer)
	for _, p := range peers {
		add(p.engine, []*big.Rat{p.value})
	}
	return c
}

// rangeText prints one figure, or the lowest and highest when goinfer's pairings round differently.
func rangeText(v []*big.Rat, format func(*big.Rat) string) string {
	s := slices.Clone(v)
	slices.SortFunc(s, (*big.Rat).Cmp)
	lo, hi := format(s[0]), format(s[len(s)-1])
	if lo == hi {
		return lo
	}
	return lo + "–" + hi
}

// BestNames joins the engines a chart marks best.
func (c *Chart) BestNames() string {
	var n []string
	for _, b := range c.Bars {
		if b.Best {
			n = append(n, b.Name)
		}
	}
	return strings.Join(n, " and ")
}

// conversationGrade is the record's rule for a request: both pairs past 3% the same way, or both within it.
func conversationGrade(g, o []json.Number) string {
	up, down, level := true, true, true
	hi, lo := new(big.Rat).Add(one, speedTie), new(big.Rat).Sub(one, speedTie)
	for i := range g {
		r := new(big.Rat).Quo(rat(o[i]), rat(g[i]))
		up, down = up && r.Cmp(hi) > 0, down && r.Cmp(lo) < 0
		level = level && r.Cmp(hi) <= 0 && r.Cmp(lo) >= 0
	}
	switch {
	case up:
		return "AHEAD"
	case down:
		return "BEHIND"
	case level:
		return "LEVEL"
	}
	return "AMBIGUOUS"
}

// SpeedGroup is the charts of one prompt length on a family page.
type SpeedGroup struct {
	Title, Warn string
	Charts      []*Chart
}

// SpeedBlock is one machine's part of a family page's charts.
type SpeedBlock struct {
	Machine    Machine
	Cond, Note string
	Say, Foot  string
	Groups     []SpeedGroup
}

// SpeedCard is one model on one machine on the Models page: writing speed, first token, memory.
type SpeedCard struct {
	Model  SpeedModel
	Note   string
	Charts []*Chart
}

// SpeedSection is one machine's part of the Models page's speed section.
type SpeedSection struct {
	SpeedMachine
	Machine  Machine
	Sentence string
	Cards    []*SpeedCard
}

// ModelSpeed is one model's charts on its family page.
type ModelSpeed struct {
	Name, Checkpoint, Intro string
	Blocks                  []*SpeedBlock
}

// Speeds is every chart the site shows.
type Speeds struct {
	Sections []*SpeedSection
	Families map[string][]*ModelSpeed // by family name
	writing  map[[2]string]*Chart     // by checkpoint and machine: the writing-speed chart at the short prompt
}

// Writing is a checkpoint's writing-speed chart on a machine, or nil when no comparison covers the pair.
func (s *Speeds) Writing(checkpoint, machine string) *Chart {
	if s == nil || checkpoint == "" {
		return nil
	}
	return s.writing[[2]string{checkpoint, machine}]
}

// ForCheckpoint is a checkpoint's charts, or nil.
func (s *Speeds) ForCheckpoint(c *Checkpoint) *ModelSpeed {
	if s == nil {
		return nil
	}
	for _, m := range s.Families[c.Family.Name] {
		if m.Checkpoint == c.ID {
			return m
		}
	}
	return nil
}

// Unvetted is a family's charts of models that are not vetted checkpoints.
func (s *Speeds) Unvetted(family string) []*ModelSpeed {
	if s == nil {
		return nil
	}
	var out []*ModelSpeed
	for _, m := range s.Families[family] {
		if m.Checkpoint == "" {
			out = append(out, m)
		}
	}
	return out
}

const (
	shortPrompt, shortWait = 128, 512 // the short-prompt cells: writing speed, first token
	longPrompt             = 3900     // both long-prompt cells
	windowPrompt           = 1024     // both long-prompt cells of a model whose window is shorter than longPrompt
)

// speedReader looks cells up and builds their charts.
type speedReader struct {
	data *SpeedData
	mach SpeedMachine
}

func (r speedReader) cells(model, kind string, n int) []*SpeedCell {
	out := make([]*SpeedCell, len(r.mach.Peers))
	for i := range r.data.Cells {
		c := &r.data.Cells[i]
		if c.Machine == r.mach.Key && c.Model == model && c.Kind == kind && c.N == n {
			if j := slices.Index(r.mach.Peers, c.Peer); j >= 0 && c.Outcome != "VOID" {
				out[j] = c
			}
		}
	}
	return out
}

func (r speedReader) has(model, kind string, n int) bool {
	return slices.ContainsFunc(r.cells(model, kind, n), func(c *SpeedCell) bool { return c != nil })
}

// long is the prompt length of a model's long group on this machine, or 0 when neither length was measured.
func (r speedReader) long(model string) int {
	for _, n := range []int{longPrompt, windowPrompt} {
		if r.has(model, "decode", n) || r.has(model, "ttft", n) {
			return n
		}
	}
	return 0
}

// distinct keeps the first of equal figures.
func distinct(v []*big.Rat) []*big.Rat {
	var out []*big.Rat
	for _, x := range v {
		if !slices.ContainsFunc(out, func(y *big.Rat) bool { return x.Cmp(y) == 0 }) {
			out = append(out, x)
		}
	}
	return out
}

func (r speedReader) speed(model, kind string, n int) *Chart {
	var g []*big.Rat
	var peers []entry
	uneven := false
	for i, c := range r.cells(model, kind, n) {
		e := entry{engine: r.mach.Peers[i]}
		if c != nil {
			g = append(g, ratOf(c.Basis, c.Goinfer))
			e.value, e.grade = ratOf(c.Basis, c.Other), c.Outcome
			uneven = uneven || c.Capped
		}
		peers = append(peers, e)
	}
	return newChart(fmt.Sprintf("%s|%s|%s|%d|speed", r.mach.Key, model, kind, n), kind, distinct(g), peers, chartOptions{uneven: uneven})
}

// memory is the peak memory of the writing-speed cell. The grader's LEVEL is not a tie here, so it names no winner.
func (r speedReader) memory(model string, n int, what string) *Chart {
	kind := what
	if r.mach.Key != "cuda" {
		kind = "mem"
	}
	var g []*big.Rat
	var peers []entry
	for i, c := range r.cells(model, "decode", n) {
		e := entry{engine: r.mach.Peers[i]}
		if c != nil {
			if m := c.mem(what); m != nil {
				g = append(g, rat(m.Goinfer))
				e.value, e.grade = rat(m.Other), m.Label
				if e.grade == "LEVEL" {
					e.grade = "UNSETTLED"
				}
			}
		}
		peers = append(peers, e)
	}
	return newChart(fmt.Sprintf("%s|%s|decode|%d|%s", r.mach.Key, model, n, what), kind, distinct(g), peers, chartOptions{})
}

func (c *SpeedCell) mem(what string) *MemCell {
	if what == "mem_device" {
		return c.Device
	}
	return c.Host
}

// memories is both kinds of memory on the machine with a graphics card, and the one kind elsewhere.
func (r speedReader) memories(model string, n int) []*Chart {
	if r.mach.Key == "cuda" {
		return []*Chart{r.memory(model, n, "mem_device"), r.memory(model, n, "mem_host")}
	}
	return []*Chart{r.memory(model, n, "mem_host")}
}

// slowerRange is how far goinfer's writing speed is behind the best other engine, lowest to highest over the machine's
// models, for the machine's sentence.
func (r speedReader) slowerRange() string {
	var v []*big.Rat
	for _, m := range r.mach.Models {
		var g, top *big.Rat
		for _, c := range r.cells(m, "decode", shortPrompt) {
			if c == nil {
				continue
			}
			if g == nil {
				g = ratOf(c.Basis, c.Goinfer)
			}
			if o := ratOf(c.Basis, c.Other); top == nil || o.Cmp(top) > 0 {
				top = o
			}
		}
		if g != nil {
			d := new(big.Rat).Quo(g, top)
			v = append(v, d.Mul(d.Sub(one, d), hundred))
		}
	}
	if len(v) == 0 {
		return ""
	}
	slices.SortFunc(v, (*big.Rat).Cmp)
	return places(v[0], 0) + " to " + places(v[len(v)-1], 0) + "%"
}

// deriveSpeeds builds every chart.
func deriveSpeeds(src *SpeedSources, data *SpeedData, machines []Machine, families map[string]*Family) (*Speeds, error) {
	s := &Speeds{Families: map[string][]*ModelSpeed{}, writing: map[[2]string]*Chart{}}
	machine := func(key string) (Machine, error) {
		for _, m := range machines {
			if m.Key == key {
				return m, nil
			}
		}
		return Machine{}, fmt.Errorf("the speed charts name machine %q, which machines.json does not list", key)
	}
	models := map[string]SpeedModel{}
	pages := map[string]*ModelSpeed{}
	for _, m := range src.Models {
		f := families[m.Family]
		if f == nil {
			return nil, fmt.Errorf("the speed charts put %s on family %q, which has no page", m.Name, m.Family)
		}
		if m.Checkpoint != "" && !slices.ContainsFunc(f.Checkpoints, func(c *Checkpoint) bool { return c.ID == m.Checkpoint }) {
			return nil, fmt.Errorf("the speed charts are about checkpoint %q, which the %s page does not carry", m.Checkpoint, m.Family)
		}
		models[m.Key] = m
		pages[m.Key] = &ModelSpeed{Name: m.Name, Checkpoint: m.Checkpoint}
		s.Families[m.Family] = append(s.Families[m.Family], pages[m.Key])
	}
	for _, sm := range src.Machines {
		mc, err := machine(sm.Key)
		if err != nil {
			return nil, err
		}
		r := speedReader{data, sm}
		sec := &SpeedSection{SpeedMachine: sm, Machine: mc, Sentence: strings.ReplaceAll(sm.Say, "{slower}", r.slowerRange())}
		for _, key := range sm.Models {
			m, ok := models[key]
			if !ok || !r.has(key, "decode", shortPrompt) {
				return nil, fmt.Errorf("the speed charts list %q on %s, which is not a listed model with a measured writing speed", key, sm.Key)
			}
			writing, wait := r.speed(key, "decode", shortPrompt), r.speed(key, "ttft", shortWait)
			mem := r.memories(key, shortPrompt)
			sec.Cards = append(sec.Cards, &SpeedCard{Model: m, Note: sm.Notes[key], Charts: append([]*Chart{writing, wait}, mem...)})
			if m.Checkpoint != "" {
				s.writing[[2]string{m.Checkpoint, sm.Key}] = writing
			}
			b := &SpeedBlock{Machine: mc, Cond: sm.Cond, Note: sm.Notes[key]}
			if c := sm.FamilyCond[key]; c != "" {
				b.Cond, b.Note = c, ""
			}
			long := r.long(key)
			short := SpeedGroup{Title: "Short prompt · 128 tokens for writing speed, 512 for the first token", Charts: []*Chart{writing, wait}}
			far := SpeedGroup{Title: "Long prompt · 3,900 tokens for both", Warn: m.LongNote}
			if long == windowPrompt {
				far = SpeedGroup{Title: "Longer prompt · 1,024 tokens for both"}
			}
			if long > 0 {
				far.Charts = []*Chart{r.speed(key, "decode", long), r.speed(key, "ttft", long)}
			}
			// The graphics card's runs sampled memory per prompt length; elsewhere one server process served both lengths.
			if sm.Key == "cuda" {
				short.Charts = append(short.Charts, mem...)
				if long > 0 {
					far.Charts = append(far.Charts, r.memories(key, long)...)
				}
			}
			b.Groups = append(b.Groups, short)
			if long > 0 {
				b.Groups = append(b.Groups, far)
			}
			if sm.Key != "cuda" {
				b.Groups = append(b.Groups, SpeedGroup{Title: "Memory · peak of the whole session", Charts: mem})
			}
			pages[key].Blocks = append(pages[key].Blocks, b)
		}
		s.Sections = append(s.Sections, sec)
	}
	return s, s.addConversation(src.Conversation, data.Conversation, machine, families)
}

func (s *Speeds) addConversation(cv Conversation, d ConversationData, machine func(string) (Machine, error), families map[string]*Family) error {
	if cv.Family == "" {
		return nil
	}
	mc, err := machine(cv.Machine)
	if err != nil {
		return err
	}
	if families[cv.Family] == nil {
		return fmt.Errorf("the long conversation is on family %q, which has no page", cv.Family)
	}
	var charts []*Chart
	for _, q := range cv.Requests {
		i := slices.IndexFunc(d.Requests, func(r ConversationRequest) bool { return r.ID == q.ID })
		if i < 0 {
			return fmt.Errorf("the long conversation has no figures for request %q", q.ID)
		}
		ms := func(runs []json.Number) *big.Rat { r := ratOf("mean", runs); return r.Mul(r, big.NewRat(1000, 1)) }
		r := d.Requests[i]
		charts = append(charts, newChart("lc|"+q.ID, "whole", []*big.Rat{ms(r.Goinfer)},
			[]entry{{cv.Peer, ms(r.Other), conversationGrade(r.Goinfer, r.Other)}}, chartOptions{title: q.Title, unit: q.Unit}))
	}
	for _, m := range []struct {
		kind string
		cell MemCell
	}{{"mem_device", d.Device}, {"mem_host", d.Host}} {
		charts = append(charts, newChart("lc|"+m.kind, m.kind, []*big.Rat{rat(m.cell.Goinfer)},
			[]entry{{cv.Peer, rat(m.cell.Other), ""}}, chartOptions{ungraded: true}))
	}
	s.Families[cv.Family] = append(s.Families[cv.Family], &ModelSpeed{Name: cv.Name, Intro: cv.Intro,
		Blocks: []*SpeedBlock{{Machine: mc, Cond: cv.Cond, Say: cv.Say, Foot: cv.Foot, Groups: []SpeedGroup{{Charts: charts}}}}})
	return nil
}
