//go:build gpu && goinfer_testhooks

package webgpu

import (
	"bufio"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/townsendmerino/goinfer/backend/webgpu/internal/kernels"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/fidelity"
	"github.com/townsendmerino/goinfer/internal/testassets"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// G-S12.4c-6: which attention kernel leaves a wide-head model nearer
// the model itself. Gemma 3 4B decodes on the WebGPU resident at int4 twice, once built with the per-dimension kernel a
// head over 128 used to get (exact) and once with the key-split kernel it gets now (candidate), prefill and decode
// alike. Both are scored, position by position, against the float32 CPU forward of the same checkpoint on the same
// prompt. A prompt's positions are the one after it and the ones after each of the reference's own greedy tokens,
// forced on both arms.

const attnFidelityPositions = 32

var attnFidelityInstructions = []string{
	"Summarize the following text in two sentences.",
	"List three facts stated in the following text.",
	"What is the main point of the following text? Answer in one sentence.",
	"Rewrite the following text for a ten-year-old reader.",
	"Write one question a careful reader would ask about the following text.",
}

// attnFidelityTexts are the gate's passages; the pilot's are attnFidelityPilotTexts and share none of them.
var attnFidelityTexts = []string{
	"The harbor at dawn was already loud. Cranes swung containers from the decks of two freighters onto flatbed trucks, and a pilot boat cut across the channel toward a tanker waiting beyond the breakwater. The port authority had dredged the main berth the previous winter, so ships drawing fourteen meters could now tie up at any tide. Customs officers walked the quay with tablets, checking seals against manifests before the gates opened to the morning traffic.",
	"A sourdough starter is a culture of wild yeast and bacteria kept alive with regular feedings of flour and water. Bakers discard part of it each day and replace what they removed, which keeps the acidity in check. A starter fed with whole rye ferments faster than one fed with white wheat. At room temperature it peaks about six hours after a feeding; in a refrigerator the same rise can take two days, which is why many home bakers store theirs cold between loaves.",
	"The committee met on the third floor to review the transit budget. Ridership on the eastern line had fallen eleven percent in two years, while the cost of maintaining its aging signals had doubled. One member proposed replacing weekend rail service with buses. Another argued that the line's decline followed the closure of a single factory and would recover when the new hospital opened. The vote was postponed until the engineering report on the signals arrived.",
	"Granite forms when magma cools slowly deep underground, which gives its crystals time to grow large enough to see. The pink grains are usually potassium feldspar, the white ones plagioclase, the glassy gray ones quartz and the black flecks biotite or hornblende. Because it resists weathering, granite often stands above softer rock as domes and ridges. Quarry workers once split it by drilling a line of holes and driving in steel wedges, a method still used for monument stone.",
	"When the library moved its catalog online, the reference desk expected fewer questions. The opposite happened. Patrons who had never used the card catalog now searched from home and arrived with longer lists, and the desk spent its days locating volumes shelved in the wrong place decades earlier. The head librarian hired two students to walk the stacks with a scanner. In one summer they found nine hundred misplaced books and a box of unprocessed letters from the eighteen nineties.",
	"A violin's sound begins with the bow, whose rosined hair grips the string and releases it hundreds of times a second. The bridge carries that vibration to the spruce top, and a thin post inside the body passes it to the maple back. Makers tune the two plates by tapping them and shaving wood where the pitch is too high. Small changes matter: a bridge moved one millimeter toward the fingerboard makes the instrument noticeably darker in tone.",
	"The expedition reached the northern camp nine days late. Meltwater had cut the track in three places, and the sledges had to be unloaded and carried across each gap. The cook reported that the flour was sound but a third of the dried fruit had spoiled. The surveyor wanted to press on to the ridge before the weather turned; the doctor wanted two days of rest for the men with frostbitten feet. The leader chose one day, and set the two strongest to repair the runners.",
	"Compilers translate programs in stages. A lexer breaks the source text into tokens, and a parser arranges those tokens into a tree that reflects the grammar. Later passes check types, then rewrite the tree into a simpler intermediate form on which optimizations run. The last stage chooses machine instructions and assigns values to registers. Because each stage has a narrow job, a compiler for a new processor can reuse everything except that final stage.",
}

var attnFidelityPilotTexts = []string{
	"The village market opens before sunrise on Thursdays. Farmers from the upper valley bring cheese, honey and late apples, and a fishmonger drives in from the coast with ice packed around the night's catch. By nine the square is crowded, and by noon the stalls come down so the school buses can turn. The mayor has twice proposed moving the market to the car park by the river, and the stallholders have twice refused.",
	"Tide tables are computed from the positions of the moon and sun and from decades of local measurements. A harbor at the head of a long bay can see its high water an hour after a harbor at the mouth. Spring tides, the largest, come just after the new and full moon; neap tides, the smallest, a week later. Sailors add a correction for wind and air pressure, since a deep storm can raise the sea half a meter above the prediction.",
}

// attnFidelityPrompt names one prompt of a set: its cell (the length band), the passages it joins, in order, and the
// instruction's index.
type attnFidelityPrompt struct {
	cell        string
	texts       []int
	instruction int
	pilot       bool
}

func (p attnFidelityPrompt) id() string {
	kind := "gate"
	if p.pilot {
		kind = "pilot"
	}
	return fmt.Sprintf("%s|%s|t%v|i%d", kind, p.cell, p.texts, p.instruction)
}

func (p attnFidelityPrompt) text() string {
	src := attnFidelityTexts
	if p.pilot {
		src = attnFidelityPilotTexts
	}
	var parts []string
	for _, t := range p.texts {
		parts = append(parts, src[t])
	}
	return "<bos><start_of_turn>user\n" + attnFidelityInstructions[p.instruction] + "\n\n" + strings.Join(parts, "\n\n") + "<end_of_turn>\n<start_of_turn>model\n"
}

// attnFidelitySet is the fixed prompt set of a mode: "pilot" (eight prompts on the pilot's passages, used with the
// planted defect to show the verdict can go red) or "gate", the decision set: 40 short prompts (one passage), 16 medium
// (four passages) and 8 long ones (twelve passages, past the model's 1,024-position sliding window).
func attnFidelitySet(mode string) []attnFidelityPrompt {
	var ps []attnFidelityPrompt
	if mode == "pilot" {
		for t := range attnFidelityPilotTexts {
			for i := range 3 {
				ps = append(ps, attnFidelityPrompt{cell: "short", texts: []int{t}, instruction: i, pilot: true})
			}
		}
		return append(ps, attnFidelityPrompt{cell: "medium", texts: []int{0, 1, 0, 1}, instruction: 3, pilot: true},
			attnFidelityPrompt{cell: "medium", texts: []int{1, 0, 1, 0}, instruction: 4, pilot: true})
	}
	n := len(attnFidelityTexts)
	for t := range n {
		for i := range attnFidelityInstructions {
			ps = append(ps, attnFidelityPrompt{cell: "short", texts: []int{t}, instruction: i})
		}
	}
	rot := func(start, count int) []int {
		out := make([]int, count)
		for k := range out {
			out[k] = (start + k) % n
		}
		return out
	}
	for k := range 16 {
		ps = append(ps, attnFidelityPrompt{cell: "medium", texts: rot(k%n, 4), instruction: (k + k/n) % len(attnFidelityInstructions)})
	}
	for k := range 8 {
		ps = append(ps, attnFidelityPrompt{cell: "long", texts: rot(k, 12), instruction: k % len(attnFidelityInstructions)})
	}
	return ps
}

// attnFidelityLine is one finished prompt in the live log, which a restarted run reads back and skips.
type attnFidelityLine struct {
	ID        string              `json:"id"`
	Cell      string              `json:"cell"`
	Rows      int                 `json:"rows"`
	Tokens    []int               `json:"reference_tokens"`
	Differ    int                 `json:"positions_where_the_arms_differ"`
	Candidate []fidelity.Position `json:"candidate"`
	Exact     []fidelity.Position `json:"exact"`
}

// TestS12AttnKernelFidelity runs one mode of the gate (GOINFER_S12_ATTN_FIDELITY: plan, pilot or gate) and writes its
// records under GOINFER_S12_ATTN_FIDELITY_OUT. "plan" loads no model: it builds the prompts and prints their hash and
// sizes. GOINFER_S12_ATTN_FIDELITY_DEFECT=1 plants a defect in the candidate (each decode step is fed the token before
// the one it should be), to show the verdict can go red. It grades by the verdict it prints; a run that completes exits 0.
func TestS12AttnKernelFidelity(t *testing.T) {
	mode := os.Getenv("GOINFER_S12_ATTN_FIDELITY")
	if mode == "" {
		t.Skip("set GOINFER_S12_ATTN_FIDELITY to plan, pilot or gate")
	}
	home, _ := os.UserHomeDir()
	dir := os.Getenv("GOINFER_GEMMA3_DIR")
	if dir == "" {
		dir = filepath.Join(home, "models", "gemma-3-4b-it")
	}
	for _, root := range []string{"/Volumes/", "/srv/models"} {
		if strings.HasPrefix(dir, root) {
			t.Fatalf("%s is the archive, not a place to measure from", dir)
		}
	}
	tk, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	bos, okB := tk.TokenID("<bos>")
	sot, okS := tk.TokenID("<start_of_turn>")
	if !okB || !okS {
		t.Fatal("the tokenizer has no <bos> or <start_of_turn> token")
	}
	began := time.Now()
	say := func(format string, a ...any) {
		fmt.Fprintf(os.Stderr, "%s [%5.0fs] %s\n", time.Now().Format("15:04:05"), time.Since(began).Seconds(), fmt.Sprintf(format, a...))
	}
	encode := func(set []attnFidelityPrompt) ([][]int, map[string]int) {
		all := make([][]int, len(set))
		rows := map[string]int{}
		for i, p := range set {
			ids, err := tk.Encode(p.text(), false)
			if err != nil {
				t.Fatal(err)
			}
			if len(ids) < 8 || ids[0] != bos || ids[1] != sot {
				t.Fatalf("%s: the prompt does not start <bos><start_of_turn> as tokens: %v", p.id(), ids[:min(len(ids), 4)])
			}
			all[i] = ids
			rows[p.cell] += len(ids)
		}
		return all, rows
	}
	set := attnFidelitySet(mode)
	if mode == "plan" {
		set = attnFidelitySet("gate")
	}
	all, rows := encode(set)
	say("mode %s: %d prompts, prompt-set hash %s; rows by cell %v", mode, len(set), fidelity.PromptSetHash(all), rows)
	if mode == "plan" {
		pa, pr := encode(attnFidelitySet("pilot"))
		say("mode pilot: %d prompts, prompt-set hash %s; rows by cell %v", len(pa), fidelity.PromptSetHash(pa), pr)
		longest := 0
		for _, ids := range all {
			longest = max(longest, len(ids))
		}
		say("the longest prompt is %d rows", longest)
		return
	}
	if mode != "pilot" && mode != "gate" {
		t.Fatalf("GOINFER_S12_ATTN_FIDELITY=%q: want plan, pilot or gate", mode)
	}
	if _, err := New(); err != nil {
		t.Fatalf("no WebGPU adapter: %v", err)
	}
	out := os.Getenv("GOINFER_S12_ATTN_FIDELITY_OUT")
	if out == "" {
		t.Fatal("set GOINFER_S12_ATTN_FIDELITY_OUT to the directory the records go in")
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	livePath := filepath.Join(out, "positions-live.jsonl")
	done := map[string]attnFidelityLine{}
	if f, err := os.Open(livePath); err == nil {
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 1<<20), 1<<26)
		for sc.Scan() {
			var l attnFidelityLine
			if json.Unmarshal(sc.Bytes(), &l) == nil && l.ID != "" {
				done[l.ID] = l
			}
		}
		f.Close()
	}
	live, err := os.OpenFile(livePath, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	defer live.Close()

	say("loading the float32 reference (CPU) and two int4 residents (WebGPU), one a kernel")
	mR, err := decoder.Load(dir, decoder.Options{Backend: "cpu", Quant: "f32", ExactPrefill: true})
	if err != nil {
		t.Fatalf("the float32 reference: %v", err)
	}
	defer mR.Close()
	src := dir // the directory's WebGPU sidecar when it is beside it: the same int4 weights, mapped
	if sc := dir + fmt.Sprintf(".int4.e4h.webgpu.v%d.giw", decoder.GIWFormatVersion); func() bool { _, err := os.Stat(sc); return err == nil }() {
		src = sc
	}
	// A resident's decode kernels are chosen when it is built, so each arm is its own resident, built under its switch.
	build := func(disabled bool) (*decoder.Model, *residentDecoder) {
		testgate.SetForTest(t, &kernels.AttnKeysDisabled, disabled)
		m, err := decoder.Load(src, decoder.Options{Backend: "webgpu", Quant: "int4", ResidentContext: 2048})
		if err != nil {
			t.Fatalf("the int4 resident (key-split off: %v): %v", disabled, err)
		}
		rd, ok := m.ResidentForwardForTest().(*residentDecoder)
		if !ok {
			t.Fatalf("the model is not resident on WebGPU (key-split off: %v): %s", disabled, m.ResidentDecline())
		}
		return m, rd
	}
	mOld, rdOld := build(true)
	defer mOld.Close()
	mNew, rdNew := build(false)
	defer mNew.Close()
	if _, _, _, _, hd, _, _ := mNew.Dims(); hd <= kernels.AttnWG {
		t.Fatalf("this model's heads are %d wide: the two arms would run the same kernel", hd)
	}
	defect := os.Getenv("GOINFER_S12_ATTN_FIDELITY_DEFECT") == "1"
	say("backend %q, decode path %s; planted defect in the candidate: %v; %d of %d prompts already in %s",
		rdNew.c.Backend(), mNew.DecodePath(), defect, len(done), len(set), livePath)

	ctx := context.Background()
	for i, p := range set {
		if _, ok := done[p.id()]; ok {
			continue
		}
		ids := all[i]
		n := len(ids)
		// The reference, and the tokens it forces on both arms.
		cR := mR.NewCache(n + attnFidelityPositions + 1)
		l, err := mR.PrefillLogitsForTest(ctx, ids, cR)
		if err != nil {
			t.Fatalf("%s: reference prefill: %v", p.id(), err)
		}
		ref := [][]float32{slices.Clone(l)}
		toks := []int{argmax(l)}
		for k := 1; k < attnFidelityPositions; k++ {
			if l, err = mR.ForwardForTest(toks[k-1], cR); err != nil {
				t.Fatalf("%s: reference step %d: %v", p.id(), k, err)
			}
			ref = append(ref, slices.Clone(l))
			toks = append(toks, argmax(l))
		}
		arm := func(m *decoder.Model, rd *residentDecoder, disabled, stale bool) ([]fidelity.Position, [][]float32) {
			testgate.SetForTest(t, &kernels.AttnKeysDisabled, disabled) // the batched pass reads the switch when it runs
			rd.Reset()
			embs := make([][]float32, n)
			for r, id := range ids {
				embs[r] = slices.Clone(m.EmbedResidentForTest(id))
			}
			l, err := rd.PrefillLast(ctx, embs, 0)
			if err != nil {
				t.Fatalf("%s: resident prefill (key-split off: %v): %v", p.id(), disabled, err)
			}
			raw := [][]float32{slices.Clone(l)}
			pos := []fidelity.Position{mropeScore(ref[0], l)}
			for k := 1; k < attnFidelityPositions; k++ {
				tok := toks[k-1]
				if stale { // the planted defect: the token one step back
					tok = ids[n-1]
					if k > 1 {
						tok = toks[k-2]
					}
				}
				if l, err = rd.Forward(m.EmbedResidentForTest(tok), n+k-1); err != nil {
					t.Fatalf("%s: resident step %d (key-split off: %v): %v", p.id(), k, disabled, err)
				}
				raw = append(raw, slices.Clone(l))
				pos = append(pos, mropeScore(ref[k], l))
			}
			return pos, raw
		}
		line := attnFidelityLine{ID: p.id(), Cell: p.cell, Rows: n, Tokens: toks}
		var rawOld, rawNew [][]float32
		line.Exact, rawOld = arm(mOld, rdOld, true, false)
		line.Candidate, rawNew = arm(mNew, rdNew, false, defect)
		for k := range rawOld {
			for v := range rawOld[k] {
				if math.Float32bits(rawOld[k][v]) != math.Float32bits(rawNew[k][v]) {
					line.Differ++
					break
				}
			}
		}
		b, _ := json.Marshal(line)
		if _, err := live.Write(append(b, '\n')); err != nil {
			t.Fatal(err)
		}
		done[p.id()] = line
		tally := func(ps []fidelity.Position) (agree int, kl float64) {
			for _, q := range ps {
				agree += b2i(q.Agree)
				kl += q.KL
			}
			return agree, kl / float64(len(ps))
		}
		ea, ek := tally(line.Exact)
		ca, ck := tally(line.Candidate)
		say("prompt %d of %d %s: %d rows; agreement exact %d/%d candidate %d/%d; mean KL exact %.4f candidate %.4f; the arms' logits differ at %d of %d positions",
			i+1, len(set), p.id(), n, ea, attnFidelityPositions, ca, attnFidelityPositions, ek, ck, line.Differ, attnFidelityPositions)
	}

	cells := map[string]*fidelity.Cell{}
	var order []string
	differ, positions := 0, 0
	for _, p := range set {
		l := done[p.id()]
		if cells[p.cell] == nil {
			cells[p.cell] = &fidelity.Cell{Name: p.cell}
			order = append(order, p.cell)
		}
		cells[p.cell].Prompts = append(cells[p.cell].Prompts, fidelity.Prompt{ID: l.ID, Candidate: l.Candidate, Exact: l.Exact})
		differ += l.Differ
		positions += len(l.Exact)
	}
	if differ == 0 {
		t.Fatalf("the two arms wrote the same logits at all %d positions: they ran one kernel, and the gate compared nothing", positions)
	}
	var cs []fidelity.Cell
	for _, name := range order {
		cs = append(cs, *cells[name])
	}
	pf, err := os.Create(filepath.Join(out, "positions.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	if err := fidelity.WritePositions(pf, cs); err != nil {
		t.Fatal(err)
	}
	pf.Close()
	crit := fidelity.Criteria{AgreeMarginPts: 2, KLMargin: 0.10, Alpha: 0.05}
	v, err := fidelity.NonInferior(cs, crit)
	if err != nil {
		t.Fatal(err)
	}
	show := func(name string, s fidelity.Summary) string {
		return fmt.Sprintf("%s: %d prompts, %d positions; agreement candidate %.2f%% exact %.2f%% (difference %+.2f pts, lower bound %+.2f); mean KL candidate %.4f exact %.4f (ratio %.3f, upper bound %.3f); hard flips candidate %d exact %d; discordant positions %d",
			name, s.Prompts, s.Positions, s.AgreeCandPct, s.AgreeExactPct, s.AgreeDiffPts, s.AgreeDiffLCB, s.MeanKLCand, s.MeanKLExact, s.KLRatio, s.KLRatioUCB, s.FlipsCand, s.FlipsExact, s.DiscordantPositions)
	}
	var report strings.Builder
	fmt.Fprintf(&report, "G-S12.4c-6 mode %s, backend %s, planted defect %v, prompt-set hash %s\n", mode, rdNew.c.Backend(), defect, fidelity.PromptSetHash(all))
	fmt.Fprintf(&report, "exact: the per-dimension kernel; candidate: the key-split kernel; the arms' logits differ at %d of %d positions\n", differ, positions)
	fmt.Fprintf(&report, "criteria: agreement margin %.1f pts, KL margin %.2f, one-sided alpha %.2f\n", crit.AgreeMarginPts, crit.KLMargin, crit.Alpha)
	for _, name := range order {
		fmt.Fprintln(&report, show("cell "+name, v.PerCell[name]))
	}
	fmt.Fprintln(&report, show("pooled", v.Pooled))
	// The registered bands: PASS; PARKED when no point estimate breaches its margin and a bound does; OFF otherwise.
	verdict := "OFF"
	switch {
	case v.Pass:
		verdict = "PASS"
	case v.FlipsPass && v.Pooled.AgreeDiffPts >= -crit.AgreeMarginPts && v.Pooled.KLRatio <= 1+crit.KLMargin:
		verdict = "PARKED"
	}
	fmt.Fprintf(&report, "VERDICT %s (hard flips pass %v, agreement pass %v, KL pass %v) %s\n", verdict, v.FlipsPass, v.AgreePass, v.KLPass, strings.Join(v.Reasons, "; "))
	fmt.Fprint(os.Stderr, report.String())
	if err := os.WriteFile(filepath.Join(out, "verdict.txt"), []byte(report.String()), 0o644); err != nil {
		t.Fatal(err)
	}
}

// TestMinistral3ResidentParityWebGPU gates FeatAttnTemp on WebGPU: ministral3-tiny (original context 8, so positions 8..31
// carry temperatures 1.14..1.32) resident at int8int8 against the CPU int8int8, 32 positions teacher-forced. The bar is
// relative L2 <= 1e-4 at every position: on this fixture the resident is the CPU's arithmetic to f32 rounding, and a
// cosine bar cannot see the temperature (dropping it still reads cosine 0.99991). With the temperature dropped
// (kernels.AttnTempOffForTest), positions 0..7 stay bit-identical to the real run (the temperature is 1 there) and some
// position past 7 misses the bar. NaN reads as a miss. The batched prefill declines (the temperature's own decline, apart
// from this fixture's YaRN one, is kernels.TestRunModelToPrefill_declinesAttnTemp).
func TestMinistral3ResidentParityWebGPU(t *testing.T) {
	if c, err := New(); err != nil {
		t.Skipf("no webgpu: %v", err)
	} else {
		c.Close()
	}
	const ckpt, n, orig, bar = "../../testdata/ministral3-tiny", 32, 8, 1e-4
	cpu, err := decoder.Load(ckpt, decoder.Options{Backend: "cpu", Quant: "int8int8"})
	if err != nil {
		t.Fatal(err)
	}
	defer cpu.Close()
	_, _, _, _, _, _, vocab := cpu.Dims()
	toks := make([]int, n)
	for i := range toks {
		toks[i] = (i*37 + 3) % vocab
	}
	c := cpu.NewCache(n)
	want := make([][]float32, n)
	for i, tok := range toks {
		l, err := cpu.ForwardForTest(tok, c)
		if err != nil {
			t.Fatal(err)
		}
		want[i] = slices.Clone(l)
	}
	rel := func(a, b []float32) float64 { // NaN, an all-zero reference or a length mismatch reads +Inf
		if len(a) != len(b) || len(b) == 0 {
			return math.Inf(1)
		}
		var dd, bb float64
		for i := range a {
			d := float64(a[i]) - float64(b[i])
			dd, bb = dd+d*d, bb+float64(b[i])*float64(b[i])
		}
		if r := math.Sqrt(dd / bb); !math.IsNaN(r) {
			return r
		}
		return math.Inf(1)
	}
	decode := func() ([][]float32, *residentDecoder, *decoder.Model) {
		m, err := decoder.Load(ckpt, decoder.Options{Backend: "webgpu", Quant: "int8int8"})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { m.Close() })
		rd, ok := m.ResidentForwardForTest().(*residentDecoder)
		if !ok || rd.rm.AttnTemp == nil {
			t.Fatalf("not resident with the attention temperature: %s", m.ResidentDecline())
		}
		rd.Reset()
		out := make([][]float32, n)
		for i, tok := range toks {
			l, err := rd.Forward(m.EmbedResidentForTest(tok), i)
			if err != nil {
				t.Fatal(err)
			}
			out[i] = slices.Clone(l)
		}
		return out, rd, m
	}
	got, rd, m := decode()
	worst := 0.0
	for i := range got {
		worst = math.Max(worst, rel(got[i], want[i]))
	}
	t.Logf("resident vs CPU int8int8, %d positions: worst relL2 %.3g", n, worst)
	if !(worst <= bar) {
		t.Errorf("worst relL2 %.3g, want <= %g", worst, bar)
	}

	testgate.SetForTest(t, &kernels.AttnTempOffForTest, true)
	off, _, _ := decode()
	testgate.SetForTest(t, &kernels.AttnTempOffForTest, false)
	offWorst := 0.0
	for i := range off {
		if i < orig && !slices.Equal(off[i], got[i]) {
			t.Errorf("plant: position %d (temperature 1) differs from the real run", i)
		}
		if i >= orig {
			offWorst = math.Max(offWorst, rel(off[i], want[i]))
		}
	}
	t.Logf("plant (temperature dropped): worst relL2 past position %d %.3g", orig-1, offWorst)
	if !(offWorst > bar) {
		t.Errorf("plant: the temperature dropped still reads relL2 %.3g <= %g past position %d; the gate is blind", offWorst, bar, orig-1)
	}

	rd.Reset()
	if _, err := rd.PrefillLast(context.Background(), [][]float32{m.EmbedResidentForTest(toks[0]), m.EmbedResidentForTest(toks[1])}, 0); err == nil {
		t.Error("the batched prefill ran; it applies no attention temperature")
	}
	// The decline above may be the YaRN rope scale's; the attention temperature's own is kernels.TestRunModelToPrefill_declinesAttnTemp.
}

// TestAttnOutputGateResidentParityWebGPU gates FeatAttnOutputGateSigmoid on WebGPU: MiniCPM5-MoE (gated GQA, sparse MoE,
// dense prefix), Olmicro (Gated-DeltaNet, NoPE gated attention, sandwich norms) and LFM3 (gated attention beside short-conv
// layers with a post-mixer norm). Each cell loads resident with AttnGate bound, is compared against the CPU at the same
// quant over 24 positions, then replays its own logits after Reset and is refused a batched prefill.
//
// A cell's bars (worst cosine, worst relL2) sit under the lower of its readings on the WebGPU-over-Metal and the Vulkan
// adapter. minicpm5-moe-tiny at int8int8 has one router near-tie, at position tieAt, where the int8 router flips one routed
// expert; that position alone holds only tieFloor, and the bars hold every other position.
//
// Which cases gate the gate: minicpm5_moe and lfm3, whose plants (AttnGate dropped on every layer) must read plantMargin
// under the cell's cosine bar. Olmicro gates one attention layer in five and moves about 0.001 under that plant, so it holds
// its bar but is not the gate's evidence. The post-mixer norms are planted too: PostAttnNorm off lfm3's short-conv layers
// (emitShortConvMixer) and off olmicro's DeltaNet layers (emitDeltaNetMixer).
func TestAttnOutputGateResidentParityWebGPU(t *testing.T) {
	if c, err := New(); err != nil {
		t.Skipf("no webgpu: %v", err)
	} else {
		c.Close()
	}

	type plant struct {
		name string
		mod  func(*kernels.RunModel)
	}
	dropGate := plant{"AttnGate dropped", func(rm *kernels.RunModel) {
		for i := range rm.Layers {
			rm.Layers[i].AttnGate = nil
		}
	}}
	dropPostNorm := func(name string, on func(*kernels.RunLayer) bool) plant {
		return plant{"PostAttnNorm dropped on " + name, func(rm *kernels.RunModel) {
			for i := range rm.Layers {
				if on(&rm.Layers[i]) {
					rm.Layers[i].PostAttnNorm = nil
				}
			}
		}}
	}
	scPostNorm := dropPostNorm("short-conv layers", func(l *kernels.RunLayer) bool { return l.IsShortConv })
	dnPostNorm := dropPostNorm("DeltaNet layers", func(l *kernels.RunLayer) bool { return l.IsDeltaNet })

	const (
		minicpm5, olmicro, lfm3 = "../../decoder/testdata/minicpm5-moe-tiny", "../../decoder/testdata/olmicro-tiny", "../../decoder/testdata/lfm3-tiny"
		tieFloor                = 0.95
		plantMargin             = 0.002
		noTie                   = -1
	)
	cases := []struct {
		name, dir, quant string
		cosBar, relBar   float64
		tieAt            int
		plants           []plant
	}{
		{"minicpm5_moe/int8int8", minicpm5, "int8int8", 0.9999, 0.02, 9, []plant{dropGate}},
		{"minicpm5_moe/int4", minicpm5, "int4", 0.9999, 0.02, noTie, []plant{dropGate}},
		{"olmicro/int8int8", olmicro, "int8int8", 0.995, 0.10, noTie, []plant{dnPostNorm}},
		{"olmicro/int4", olmicro, "int4", 0.991, 0.135, noTie, []plant{dnPostNorm}},
		{"lfm3/int8int8", lfm3, "int8int8", 0.995, 0.10, noTie, []plant{dropGate, scPostNorm}},
		{"lfm3/int4", lfm3, "int4", 0.992, 0.125, noTie, []plant{dropGate, scPostNorm}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := attnGateParityWebGPU(t, tc.dir, tc.quant, nil)
			cosW, relW := r.worst(tc.tieAt)
			t.Logf("%s: path=%s worst cos=%.6f relL2=%.4g (bars %g, %g)", tc.name, r.path, cosW, relW, tc.cosBar, tc.relBar)
			if cosW < tc.cosBar || relW > tc.relBar {
				t.Errorf("%s is outside the bar: worst cos %.6f (want >= %g), relL2 %.4g (want <= %g)", tc.name, cosW, tc.cosBar, relW, tc.relBar)
			}
			if tc.tieAt >= 0 {
				t.Logf("%s: near-tie position %d cos=%.6f relL2=%.4g (floor %g)", tc.name, tc.tieAt, r.cos[tc.tieAt], r.rel[tc.tieAt], tieFloor)
				if r.cos[tc.tieAt] < tieFloor {
					t.Errorf("%s at the near-tie position %d reads cos %.6f, under the MoE floor %g", tc.name, tc.tieAt, r.cos[tc.tieAt], tieFloor)
				}
			}
			if r.replay < 0.9999999 {
				t.Errorf("replay after Reset drifted: worst self-cosine %.9f < 0.9999999", r.replay)
			}
			if r.prefillRan {
				t.Error("PrefillLast succeeded on a gated fixture; want decline")
			}
		})
		for _, p := range tc.plants {
			t.Run("planted: "+p.name+"/"+tc.name, func(t *testing.T) {
				r := attnGateParityWebGPU(t, tc.dir, tc.quant, p.mod)
				cosW, relW := r.worst(tc.tieAt)
				t.Logf("planted %s, %s: worst cos=%.6f relL2=%.4g against the bar %g", p.name, tc.name, cosW, relW, tc.cosBar)
				if cosW >= tc.cosBar-plantMargin {
					t.Errorf("with %s, %s reads worst cos %.6f, not below the bar %g by %g: the gate does not see it",
						p.name, tc.name, cosW, tc.cosBar, plantMargin)
				}
			})
		}
	}
}

// attnGateParity is one run of attnGateParityWebGPU: per-position cosine and relL2 against the CPU, the replay's worst
// self-cosine, and whether a batched prefill ran.
type attnGateParity struct {
	path       string
	cos, rel   []float64
	replay     float64
	prefillRan bool
}

// worst returns the least cosine and the largest relL2 over every position but skip (-1 skips none).
func (p attnGateParity) worst(skip int) (cos, rel float64) {
	cos = 1
	for i := range p.cos {
		if i != skip {
			cos, rel = math.Min(cos, p.cos[i]), math.Max(rel, p.rel[i])
		}
	}
	return cos, rel
}

// attnGateParityWebGPU decodes 24 positions of ckpt resident on WebGPU, its runner rebuilt by plantRunner(mod) when mod is
// non-nil, against the CPU at quant. It requires the build to go resident with an AttnGate bound.
func attnGateParityWebGPU(t *testing.T, ckpt, quant string, mod func(*kernels.RunModel)) attnGateParity {
	t.Helper()
	const n = 24
	ckpt = filepath.Clean(ckpt)
	if _, err := os.Stat(filepath.Join(ckpt, "model.safetensors")); err != nil {
		t.Skipf("no fixture at %s: %v", ckpt, err)
	}
	cpu, err := decoder.Load(ckpt, decoder.Options{Backend: "cpu", Quant: quant})
	if err != nil {
		t.Fatalf("load cpu: %v", err)
	}
	defer cpu.Close()
	m, err := decoder.Load(ckpt, decoder.Options{Backend: "webgpu", Quant: quant})
	if err != nil {
		t.Fatalf("load webgpu: %v", err)
	}
	defer m.Close()
	rd, ok := m.ResidentForwardForTest().(*residentDecoder)
	if !ok || rd == nil {
		t.Fatalf("did not load resident on webgpu: %s", m.ResidentDecline())
	}
	if !slices.ContainsFunc(rd.rm.Layers, func(l kernels.RunLayer) bool { return l.AttnGate != nil }) {
		t.Fatalf("resident model has no AttnGate projection bound (layers=%d)", len(rd.rm.Layers))
	}
	if mod != nil {
		plantRunner(t, rd, mod)
	}

	_, _, _, _, _, _, vocab := cpu.Dims()
	cache := cpu.NewCache(n)
	rd.Reset()
	p := attnGateParity{path: m.DecodePath(), cos: make([]float64, n), rel: make([]float64, n)}
	embs, firstRun := make([][]float32, n), make([][]float32, n)
	for i := range n {
		tok := (i*37 + 3) % vocab
		want, err := cpu.ForwardForTest(tok, cache)
		if err != nil {
			t.Fatalf("cpu forward[%d]: %v", i, err)
		}
		embs[i] = m.EmbedResidentForTest(tok)
		got, err := rd.Forward(embs[i], i)
		if err != nil {
			t.Fatalf("webgpu forward[%d]: %v", i, err)
		}
		firstRun[i] = slices.Clone(got)
		p.cos[i], p.rel[i] = logitCosRelL2(got, want)
	}

	// Replay after Reset must reproduce the first run (catches un-reset KV or DeltaNet/short-conv state).
	rd.Reset()
	p.replay = 1
	for i := range n {
		got, err := rd.Forward(embs[i], i)
		if err != nil {
			t.Fatalf("webgpu replay[%d]: %v", i, err)
		}
		c, _ := logitCosRelL2(got, firstRun[i])
		p.replay = math.Min(p.replay, c)
	}

	// Batched prefill declines on these fixtures (MoE / DeltaNet / short-conv as well as AttnGate; the AttnGate-only decline
	// is kernels.TestRunModelToPrefill_declinesAttnGate).
	rd.Reset()
	_, err = rd.PrefillLast(context.Background(), embs[:4], 0)
	p.prefillRan = err == nil
	return p
}

func logitCosRelL2(got, want []float32) (cos, relL2 float64) {
	if len(got) != len(want) || len(want) == 0 {
		return -2, math.Inf(1)
	}
	var ab, aa, bb, dd float64
	for i := range got {
		g, r := float64(got[i]), float64(want[i])
		ab += g * r
		aa += g * g
		bb += r * r
		dd += (g - r) * (g - r)
	}
	cos = ab / math.Sqrt(aa*bb)
	relL2 = math.Sqrt(dd / bb)
	if math.IsNaN(cos) || math.IsNaN(relL2) {
		return -2, math.Inf(1)
	}
	return cos, relL2
}

// TestSpark25ResidentParityWebGPU holds Spark-X2.5 resident on WebGPU (mixed local/global RoPE table lengths, the head-wise
// sigmoid attention output gate, exact-erf gated GELU, sliding window 8) to the CPU at the same options over 24 positions,
// at int8int8, int4 and int8int8/g32, then replays its own logits after Reset and is refused a batched prefill.
//
// It runs on sparkScaledFixture, not spark2-5-tiny as committed: at the tiny fixture's 0.02 weight scale the MLP gate sits in
// GELU's linear region and attention is near uniform, so erf, tanh and SiLU agree and a wrong RoPE table cannot be seen.
// Each cell's bars (worst cosine, median cosine, worst relL2) sit just under the lower of its readings on the
// WebGPU-over-Metal and the Vulkan adapter, and each plant must read plantMargin under the cell's worst-cosine bar.
// tanh-for-erf is too close to see here; kernels.TestGegluErfUp_matchesErf tells those two apart.
func TestSpark25ResidentParityWebGPU(t *testing.T) {
	if c, err := kernels.New(); err != nil {
		t.Skipf("no WebGPU adapter: %v", err)
	} else {
		c.Close()
	}
	fixture := sparkScaledFixture(t, "../../decoder/testdata/spark2-5-tiny")

	const plantMargin = 0.002
	type plant struct {
		name string
		mod  func(*kernels.RunModel)
	}
	// The fixture's last layer is its one global layer: head_dim 32 at partial_rotary_factor 0.25 (Ghalf 4, theta 5e6);
	// the three local layers rotate all 16 pairs of the theta-1e4 table.
	global := func(rm *kernels.RunModel) *kernels.RunLayer { return &rm.Layers[len(rm.Layers)-1] }
	plants := []plant{
		{"erf GELU replaced by SiLU", func(rm *kernels.RunModel) { rm.GatedGELUErf = false }},
		{"AttnGate dropped", func(rm *kernels.RunModel) {
			for i := range rm.Layers {
				rm.Layers[i].AttnGate = nil
			}
		}},
		{"global layer on the local table at the local half", func(rm *kernels.RunModel) {
			g := global(rm)
			g.InvFreq, g.Ghalf = rm.Layers[0].InvFreq, rm.RopeHalf
		}},
		{"global layer on the local table at its own half", func(rm *kernels.RunModel) { global(rm).InvFreq = rm.Layers[0].InvFreq }},
		{"local layers at the global half", func(rm *kernels.RunModel) { rm.RopeHalf = global(rm).Ghalf }},
	}

	cases := []struct {
		name                   string
		quant                  string
		actGroup               int
		cosBar, medBar, relBar float64
	}{
		{"int8int8", "int8int8", 0, 0.9985, 0.9995, 0.05},
		{"int4", "int4", 0, 0.9985, 0.9995, 0.05},
		{"int8int8_g32", "int8int8", 32, 0.9992, 0.9997, 0.035},
	}
	for _, tc := range cases {
		o := decoder.Options{Quant: tc.quant, ActQuantGroup: tc.actGroup}
		t.Run(tc.name, func(t *testing.T) {
			r := sparkParityWebGPU(t, fixture, o, nil)
			t.Logf("%s: path=%s worst cos=%.6f median cos=%.6f worst relL2=%.4g (bars %g, %g, %g)",
				tc.name, r.path, r.worstCos, r.medCos, r.worstRel, tc.cosBar, tc.medBar, tc.relBar)
			if r.worstCos < tc.cosBar || r.medCos < tc.medBar || r.worstRel > tc.relBar {
				t.Errorf("%s is outside the bars: worst cos %.6f (want >= %g), median cos %.6f (want >= %g), relL2 %.4g (want <= %g)",
					tc.name, r.worstCos, tc.cosBar, r.medCos, tc.medBar, r.worstRel, tc.relBar)
			}
			if r.replay < 0.9999999 {
				t.Errorf("replay after Reset drifted: worst self-cosine %.9f < 0.9999999", r.replay)
			}
			if r.prefillRan {
				t.Error("PrefillLast succeeded on Spark-X2.5; want decline")
			}
		})
		for _, p := range plants {
			t.Run("planted: "+p.name+"/"+tc.name, func(t *testing.T) {
				r := sparkParityWebGPU(t, fixture, o, p.mod)
				t.Logf("planted %s, %s: worst cos=%.6f median cos=%.6f relL2=%.4g against the bar %g",
					p.name, tc.name, r.worstCos, r.medCos, r.worstRel, tc.cosBar)
				if r.worstCos >= tc.cosBar-plantMargin {
					t.Errorf("with %s, %s reads worst cos %.6f, not below the bar %g by %g: the test does not see it",
						p.name, tc.name, r.worstCos, tc.cosBar, plantMargin)
				}
			})
		}
	}
}

// sparkScaledFixture writes a copy of the Spark-X2.5 checkpoint at src into a test temp dir with every gate_proj scaled by
// 12 and the q and k rows of every q_k_v_proj by 8, and returns its path. The scale moves the MLP gate's pre-activation out
// of GELU's linear region and sharpens attention, so the activation and the RoPE tables reach the logits. It skips when the
// weights are absent.
func sparkScaledFixture(t *testing.T, src string) string {
	t.Helper()
	const gateScale, qkScale = 12, 8
	raw, err := os.ReadFile(filepath.Join(src, "model.safetensors"))
	if err != nil {
		t.Skipf("no fixture at %s: %v", src, err)
	}
	var cfg struct {
		HeadDim int `json:"head_dim"`
		NHeads  int `json:"num_attention_heads"`
		NKV     int `json:"num_key_value_heads"`
	}
	cfgRaw, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatalf("read config: %v", err)
	}
	if err := json.Unmarshal(cfgRaw, &cfg); err != nil {
		t.Fatalf("parse config: %v", err)
	}
	qkRows := (cfg.NHeads + cfg.NKV) * cfg.HeadDim

	if len(raw) < 8 {
		t.Fatalf("%s: truncated safetensors", src)
	}
	hlen := binary.LittleEndian.Uint64(raw[:8])
	var hdr map[string]json.RawMessage
	if err := json.Unmarshal(raw[8:8+hlen], &hdr); err != nil {
		t.Fatalf("parse safetensors header: %v", err)
	}
	data := raw[8+hlen:]
	var nGate, nQKV int
	for name, msg := range hdr {
		var ti struct {
			Dtype   string `json:"dtype"`
			Shape   []int  `json:"shape"`
			Offsets [2]int `json:"data_offsets"`
		}
		if name == "__metadata__" || json.Unmarshal(msg, &ti) != nil {
			continue
		}
		var s float32
		end := ti.Offsets[1]
		switch {
		case strings.HasSuffix(name, ".mlp.gate_proj.weight"):
			s, nGate = gateScale, nGate+1
		case strings.HasSuffix(name, ".self_attn.q_k_v_proj.weight"):
			if len(ti.Shape) != 2 || ti.Shape[0] <= qkRows {
				t.Fatalf("%s: shape %v has no v rows after %d q and k rows", name, ti.Shape, qkRows)
			}
			s, nQKV, end = qkScale, nQKV+1, ti.Offsets[0]+qkRows*ti.Shape[1]*4
		default:
			continue
		}
		if ti.Dtype != "F32" {
			t.Fatalf("%s: dtype %s, want F32", name, ti.Dtype)
		}
		for off := ti.Offsets[0]; off < end; off += 4 {
			v := math.Float32frombits(binary.LittleEndian.Uint32(data[off:])) * s
			binary.LittleEndian.PutUint32(data[off:], math.Float32bits(v))
		}
	}
	if nGate == 0 || nGate != nQKV {
		t.Fatalf("%s: scaled %d gate_proj and %d q_k_v_proj tensors; want one of each per layer", src, nGate, nQKV)
	}

	dir := t.TempDir()
	for _, f := range []string{"config.json", "generation_config.json"} {
		b, err := os.ReadFile(filepath.Join(src, f))
		if err != nil {
			t.Fatalf("read %s: %v", f, err)
		}
		if err := os.WriteFile(filepath.Join(dir, f), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// logitParity is one run of sparkParityWebGPU or museGlimmerParityWebGPU.
type logitParity struct {
	path                       string
	worstCos, medCos, worstRel float64
	replay                     float64
	prefillRan                 bool
}

// sparkParityWebGPU decodes 24 positions of the Spark-X2.5 checkpoint at ckpt resident on WebGPU against the CPU at options
// o, its runner rebuilt by plantRunner(mod) when mod is non-nil. It fails unless the build went resident with the
// Spark-X2.5 layout: exact-erf gated GELU, an AttnGate, full-rotation local layers and a partial-rotation global layer.
func sparkParityWebGPU(t *testing.T, ckpt string, o decoder.Options, mod func(*kernels.RunModel)) logitParity {
	t.Helper()
	const n = 24 // three times the sliding window of 8
	o.Backend = "cpu"
	cpu, err := decoder.Load(ckpt, o)
	if err != nil {
		t.Fatalf("load cpu: %v", err)
	}
	defer cpu.Close()
	o.Backend = "webgpu"
	m, err := decoder.Load(ckpt, o)
	if err != nil {
		t.Fatalf("load webgpu: %v", err)
	}
	defer m.Close()
	rd, ok := m.ResidentForwardForTest().(*residentDecoder)
	if !ok || rd == nil {
		t.Fatalf("did not load resident on webgpu: %s", m.ResidentDecline())
	}
	if !rd.rm.GatedGELUErf || rd.rm.GatedGELU {
		t.Fatalf("unexpected gated GELU flags: GatedGELUErf=%v GatedGELU=%v", rd.rm.GatedGELUErf, rd.rm.GatedGELU)
	}
	var hasLocalFull, hasGlobalPartial, hasGate bool
	for _, l := range rd.rm.Layers {
		hasGate = hasGate || l.AttnGate != nil
		hasLocalFull = hasLocalFull || (l.IsLocal && l.Ghd == 0 && rd.rm.RopeHalf == 16)
		hasGlobalPartial = hasGlobalPartial || (!l.IsLocal && l.Ghd == 32 && l.Ghalf == 4)
	}
	if !hasGate || !hasLocalFull || !hasGlobalPartial || rd.rm.Layers[len(rd.rm.Layers)-1].IsLocal {
		t.Fatalf("unexpected Spark-X2.5 resident layout: hasGate=%v hasLocalFull=%v hasGlobalPartial=%v ropeHalf=%d",
			hasGate, hasLocalFull, hasGlobalPartial, rd.rm.RopeHalf)
	}
	if mod != nil {
		plantRunner(t, rd, mod)
	}

	_, _, _, _, _, _, vocab := cpu.Dims()
	cache := cpu.NewCache(n)
	rd.Reset()
	p := logitParity{path: m.DecodePath(), worstCos: 1}
	embs, firstRun, cosines := make([][]float32, n), make([][]float32, n), make([]float64, n)
	for i := range n {
		tok := (i*37 + 3) % vocab
		want, err := cpu.ForwardForTest(tok, cache)
		if err != nil {
			t.Fatalf("cpu forward[%d]: %v", i, err)
		}
		embs[i] = m.EmbedResidentForTest(tok)
		got, err := rd.Forward(embs[i], i)
		if err != nil {
			t.Fatalf("webgpu forward[%d]: %v", i, err)
		}
		firstRun[i] = slices.Clone(got)
		c, r := logitCosRelL2(got, want)
		cosines[i] = c
		p.worstCos, p.worstRel = math.Min(p.worstCos, c), math.Max(p.worstRel, r)
	}
	slices.Sort(cosines)
	p.medCos = cosines[n/2]

	rd.Reset()
	p.replay = 1
	for i := range n {
		got, err := rd.Forward(embs[i], i)
		if err != nil {
			t.Fatalf("webgpu replay[%d]: %v", i, err)
		}
		c, _ := logitCosRelL2(got, firstRun[i])
		p.replay = math.Min(p.replay, c)
	}

	rd.Reset()
	_, err = rd.PrefillLast(context.Background(), embs[:4], 0)
	p.prefillRan = err == nil
	return p
}

// TestMuseGlimmerResidentParityWebGPU holds Muse Glimmer resident on WebGPU (weightless embed and QK RMSNorm, the centered
// four-norm sandwich with PostNormEps 1e-8 against NormEps 1e-5, the 3:1 sliding/global-NoPE hybrid, the sigmoid AttnGate,
// LogitScale and the final softcap) to the CPU at the same options over 16 positions, at int8int8, int4 and int8int8/g32,
// then replays its own logits after Reset and is refused a batched prefill.
//
// It runs on museGlimmerScaledFixture, not muse-glimmer-tiny as committed: there the sublayer outputs dwarf both epsilons and
// the logits sit in the softcap's linear region, so a wrong post-norm eps or a dropped softcap cannot be seen. Each cell's
// bars (worst cosine, median cosine, worst relL2) sit just under the lower of its readings on the WebGPU-over-Metal and the
// Vulkan adapter, and each plant must read plantMargin under the cell's worst-cosine bar. LogitScale is folded into lm_head
// at load, so a wrong scale is a pure logit scale before the softcap that no cosine plant can model; the relL2 bar sees it,
// since a logit scale s off 1 reads a relL2 of order |s-1| against a bar of 1e-5.
func TestMuseGlimmerResidentParityWebGPU(t *testing.T) {
	if c, err := kernels.New(); err != nil {
		t.Skipf("no WebGPU adapter: %v", err)
	} else {
		c.Close()
	}
	fixture := museGlimmerScaledFixture(t, "../../decoder/testdata/muse-glimmer-tiny")

	const plantMargin = 0.002
	type plant struct {
		name  string
		apply func(t *testing.T, rd *residentDecoder)
	}
	// rm plants a RunModel change through plantRunner.
	rm := func(name string, mod func(*kernels.RunModel)) plant {
		return plant{name, func(t *testing.T, rd *residentDecoder) { plantRunner(t, rd, mod) }}
	}
	// The fixture's last layer is its one global (NoPE) layer; the three local layers share the theta-5e5 table.
	global := func(m *kernels.RunModel) *kernels.RunLayer { return &m.Layers[len(m.Layers)-1] }
	plants := []plant{
		rm("PostNormEps at NormEps", func(m *kernels.RunModel) { m.PostNormEps = 0 }),
		rm("AttnGate dropped", func(m *kernels.RunModel) {
			for i := range m.Layers {
				m.Layers[i].AttnGate = nil
			}
		}),
		rm("sliding window off", func(m *kernels.RunModel) { m.SlidingWindow = 0 }),
		rm("sliding window +1", func(m *kernels.RunModel) { m.SlidingWindow++ }),
		rm("sliding window -1", func(m *kernels.RunModel) { m.SlidingWindow-- }),
		rm("RoPE on the NoPE layer", func(m *kernels.RunModel) { global(m).InvFreq = m.Layers[0].InvFreq }),
		rm("NoPE on the local layers", func(m *kernels.RunModel) {
			for i := range m.Layers[:len(m.Layers)-1] {
				m.Layers[i].InvFreq = global(m).InvFreq
			}
		}),
		rm("QK norm dropped", func(m *kernels.RunModel) {
			for i := range m.Layers {
				m.Layers[i].QNorm, m.Layers[i].KNorm = nil, nil
			}
		}),
		rm("post-attn and post-MLP norms dropped", func(m *kernels.RunModel) {
			for i := range m.Layers {
				m.Layers[i].PostAttnNorm, m.Layers[i].PostMLPNorm = nil, nil
			}
		}),
		rm("SiLU replaced by GELU", func(m *kernels.RunModel) { m.GatedGELU = true }),
		// The softcap applies host-side after readback, outside RunModel.
		{"final softcap dropped", func(_ *testing.T, rd *residentDecoder) { rd.finalSoftcap = 0 }},
	}

	cases := []struct {
		name                   string
		quant                  string
		actGroup               int
		cosBar, medBar, relBar float64
	}{
		{"int8int8", "int8int8", 0, 0.99999, 0.99999, 1e-5},
		{"int4", "int4", 0, 0.99999, 0.99999, 1e-5},
		{"int8int8_g32", "int8int8", 32, 0.99999, 0.99999, 1e-5},
	}
	for _, tc := range cases {
		o := decoder.Options{Quant: tc.quant, ActQuantGroup: tc.actGroup}
		t.Run(tc.name, func(t *testing.T) {
			r := museGlimmerParityWebGPU(t, fixture, o, nil)
			t.Logf("%s: path=%s worst cos=%.9f median cos=%.9f worst relL2=%.4g (bars %g, %g, %g)",
				tc.name, r.path, r.worstCos, r.medCos, r.worstRel, tc.cosBar, tc.medBar, tc.relBar)
			if r.worstCos < tc.cosBar || r.medCos < tc.medBar || r.worstRel > tc.relBar {
				t.Errorf("%s is outside the bars: worst cos %.9f (want >= %g), median cos %.9f (want >= %g), relL2 %.4g (want <= %g)",
					tc.name, r.worstCos, tc.cosBar, r.medCos, tc.medBar, r.worstRel, tc.relBar)
			}
			if r.replay < 0.9999999 {
				t.Errorf("replay after Reset drifted: worst self-cosine %.9f < 0.9999999", r.replay)
			}
			if r.prefillRan {
				t.Error("PrefillLast succeeded on Muse Glimmer; want decline (AttnGate)")
			}
		})
		for _, p := range plants {
			t.Run("planted: "+p.name+"/"+tc.name, func(t *testing.T) {
				r := museGlimmerParityWebGPU(t, fixture, o, p.apply)
				t.Logf("planted %s, %s: worst cos=%.6f median cos=%.6f relL2=%.4g against the bar %g",
					p.name, tc.name, r.worstCos, r.medCos, r.worstRel, tc.cosBar)
				if r.worstCos >= tc.cosBar-plantMargin {
					t.Errorf("with %s, %s reads worst cos %.6f, not below the bar %g by %g: the test does not see it",
						p.name, tc.name, r.worstCos, tc.cosBar, plantMargin)
				}
			})
		}
	}
}

// museGlimmerScaledFixture is testassets.WriteMuseGlimmerScaled's copy of the checkpoint at src in a test temp dir. It skips
// when the weights are absent.
func museGlimmerScaledFixture(t *testing.T, src string) string {
	t.Helper()
	dir := t.TempDir()
	if err := testassets.WriteMuseGlimmerScaled(dir, src); errors.Is(err, os.ErrNotExist) {
		t.Skipf("no fixture at %s: %v", src, err)
	} else if err != nil {
		t.Fatal(err)
	}
	return dir
}

// museGlimmerParityWebGPU decodes 16 positions of the Muse Glimmer checkpoint at ckpt resident on WebGPU against the CPU at
// options o, after plant (when non-nil) has changed the resident decoder. It fails unless the build went resident with the
// Muse Glimmer layout: a distinct PostNormEps, sandwich norms and an AttnGate on every layer, QK norm, local layers before
// one global last layer, and a final softcap.
func museGlimmerParityWebGPU(t *testing.T, ckpt string, o decoder.Options, plant func(*testing.T, *residentDecoder)) logitParity {
	t.Helper()
	const n = 16 // four times the sliding window of 4
	o.Backend = "cpu"
	cpu, err := decoder.Load(ckpt, o)
	if err != nil {
		t.Fatalf("load cpu: %v", err)
	}
	defer cpu.Close()
	o.Backend = "webgpu"
	m, err := decoder.Load(ckpt, o)
	if err != nil {
		t.Fatalf("load webgpu: %v", err)
	}
	defer m.Close()
	rd, ok := m.ResidentForwardForTest().(*residentDecoder)
	if !ok || rd == nil {
		t.Fatalf("did not load resident on webgpu: %s", m.ResidentDecline())
	}
	if rd.rm.PostNormEps == 0 || rd.rm.PostNormEps == m.NormEps() || rd.finalSoftcap == 0 || rd.rm.SlidingWindow != 4 || rd.rm.GatedGELU {
		t.Fatalf("unexpected Muse Glimmer resident model: PostNormEps=%g NormEps=%g finalSoftcap=%g SlidingWindow=%d GatedGELU=%v",
			rd.rm.PostNormEps, m.NormEps(), rd.finalSoftcap, rd.rm.SlidingWindow, rd.rm.GatedGELU)
	}
	last := len(rd.rm.Layers) - 1
	for i, l := range rd.rm.Layers {
		if l.PostAttnNorm == nil || l.PostMLPNorm == nil || l.AttnGate == nil || l.QNorm == nil || l.KNorm == nil || l.IsLocal != (i != last) {
			t.Fatalf("unexpected Muse Glimmer layer %d: postAttn=%v postMLP=%v gate=%v qkNorm=%v isLocal=%v",
				i, l.PostAttnNorm != nil, l.PostMLPNorm != nil, l.AttnGate != nil, l.QNorm != nil && l.KNorm != nil, l.IsLocal)
		}
	}
	if plant != nil {
		plant(t, rd)
	}

	_, _, _, _, _, _, vocab := cpu.Dims()
	cache := cpu.NewCache(n)
	rd.Reset()
	p := logitParity{path: m.DecodePath(), worstCos: 1}
	embs, firstRun, cosines := make([][]float32, n), make([][]float32, n), make([]float64, n)
	for i := range n {
		tok := (i*29 + 5) % vocab
		want, err := cpu.ForwardForTest(tok, cache)
		if err != nil {
			t.Fatalf("cpu forward[%d]: %v", i, err)
		}
		embs[i] = m.EmbedResidentForTest(tok)
		got, err := rd.Forward(embs[i], i)
		if err != nil {
			t.Fatalf("webgpu forward[%d]: %v", i, err)
		}
		firstRun[i] = slices.Clone(got)
		c, r := logitCosRelL2(got, want)
		cosines[i] = c
		p.worstCos, p.worstRel = math.Min(p.worstCos, c), math.Max(p.worstRel, r)
	}
	slices.Sort(cosines)
	p.medCos = cosines[n/2]

	rd.Reset()
	p.replay = 1
	for i := range n {
		got, err := rd.Forward(embs[i], i)
		if err != nil {
			t.Fatalf("webgpu replay[%d]: %v", i, err)
		}
		c, _ := logitCosRelL2(got, firstRun[i])
		p.replay = math.Min(p.replay, c)
	}

	rd.Reset()
	_, err = rd.PrefillLast(context.Background(), embs[:4], 0)
	p.prefillRan = err == nil
	return p
}

// prefillOrderPrompt is one prompt of TestPrefillFastFidelity: passages of attnFidelityTexts taken from a start at a
// stride, then an instruction.
type prefillOrderPrompt struct {
	cell                              string
	start, stride, texts, instruction int
}

func (p prefillOrderPrompt) id() string {
	return fmt.Sprintf("%s|s%d|d%d|n%d|i%d", p.cell, p.start, p.stride, p.texts, p.instruction)
}

func (p prefillOrderPrompt) text() string {
	n := len(attnFidelityTexts)
	parts := make([]string, p.texts)
	for k := range parts {
		parts[k] = attnFidelityTexts[(p.start+k*p.stride+k/n)%n] // each pass over the set starts one further on
	}
	return "<|im_start|>user\n" + attnFidelityInstructions[p.instruction] + "\n\n" + strings.Join(parts, "\n\n") + "<|im_end|>\n<|im_start|>assistant\n"
}

// prefillOrderSet is the gate's prompts: 32 of about 380 rows and 32 of about 1,030.
func prefillOrderSet() []prefillOrderPrompt {
	var ps []prefillOrderPrompt
	for _, c := range []struct {
		cell  string
		texts int
	}{{"short", 4}, {"long", 11}} {
		for _, stride := range []int{1, 3, 5, 7} {
			for start := range len(attnFidelityTexts) {
				ps = append(ps, prefillOrderPrompt{c.cell, start, stride, c.texts, (start + stride) % len(attnFidelityInstructions)})
			}
		}
	}
	return ps
}

// prefillFastArms are the gate's candidates in the order they are graded: a later one only counts if those before it pass.
var prefillFastArms = []struct {
	name          string
	inOrder, rows bool
}{{"in-order", true, false}, {"in-order+rows", true, true}}

type prefillFastLine struct {
	ID         string                `json:"id"`
	Cell       string                `json:"cell"`
	Rows       int                   `json:"rows"`
	Tokens     []int                 `json:"reference_tokens"`
	Differ     []int                 `json:"positions_where_the_arms_differ"`
	Candidates [][]fidelity.Position `json:"candidates"`
	Exact      []fidelity.Position   `json:"exact"`
}

// TestPrefillFastFidelity grades the faster int4 prompt passes, sums in index order and that with attention several rows a
// workgroup, against the one that matches the row-by-row walk. Each arm prefills the prompt, then decodes the float32
// CPU model's own greedy tokens from the cache its prefill left, and every position from the prompt's last on is scored
// against that model's logits. It runs when GOINFER_PREFILL_FAST_FIDELITY_OUT names the directory its records go in, on
// the checkpoint GOINFER_PREFILL_FAST_FIDELITY_DIR (default ~/models/qwen2.5-0.5b-instruct), and resumes from the live
// log there. GOINFER_PREFILL_FAST_FIDELITY_MODE is gate (the default), plan (print the prompts' hash and lengths, load no
// model) or defect (eight prompts, the candidates' last rows out of order, which must turn them red).
// GOINFER_PREFILL_FAST_FIDELITY_PROMPTS names a file to read the prompts from (gatePromptsFrom) in place of the built-in set.
func TestPrefillFastFidelity(t *testing.T) {
	out := os.Getenv("GOINFER_PREFILL_FAST_FIDELITY_OUT")
	if out == "" {
		t.Skip("set GOINFER_PREFILL_FAST_FIDELITY_OUT to the directory the records go in")
	}
	home, _ := os.UserHomeDir()
	dir := os.Getenv("GOINFER_PREFILL_FAST_FIDELITY_DIR")
	if dir == "" {
		dir = filepath.Join(home, "models", "qwen2.5-0.5b-instruct")
	}
	for _, root := range []string{"/Volumes/", "/srv/models"} {
		if strings.HasPrefix(dir, root) {
			t.Fatalf("%s is the archive, not a place to measure from", dir)
		}
	}
	mode := os.Getenv("GOINFER_PREFILL_FAST_FIDELITY_MODE")
	const steps = 31 // and the prompt's last row
	began := time.Now()
	say := func(format string, a ...any) {
		fmt.Fprintf(os.Stderr, "%s [%5.0fs] %s\n", time.Now().Format("15:04:05"), time.Since(began).Seconds(), fmt.Sprintf(format, a...))
	}
	tk, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	var set []gatePrompt
	if path := os.Getenv("GOINFER_PREFILL_FAST_FIDELITY_PROMPTS"); path != "" {
		set = gatePromptsFrom(t, tk, path)
	} else {
		for _, p := range prefillOrderSet() {
			ids, err := tk.Encode(p.text(), false)
			if err != nil {
				t.Fatal(err)
			}
			set = append(set, gatePrompt{p.id(), p.cell, ids})
		}
	}
	all := make([][]int, len(set))
	rows := map[string][]int{}
	for i, p := range set {
		all[i] = p.ids
		rows[p.cell] = append(rows[p.cell], len(p.ids))
	}
	say("%d prompts, prompt-set hash %s, rows by cell %v", len(set), fidelity.PromptSetHash(all), rows)
	if mode == "plan" {
		return
	}
	defect := mode == "defect"
	if defect {
		set = set[:8]
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	done := map[string]prefillFastLine{}
	livePath := filepath.Join(out, "positions-live.jsonl")
	if b, err := os.ReadFile(livePath); err == nil {
		for line := range strings.SplitSeq(string(b), "\n") {
			var l prefillFastLine
			if json.Unmarshal([]byte(line), &l) == nil && l.ID != "" {
				done[l.ID] = l
			}
		}
	}
	live, err := os.OpenFile(livePath, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	defer live.Close()
	mR, err := decoder.Load(dir, decoder.Options{Backend: "cpu", Quant: "f32"})
	if err != nil {
		t.Fatalf("the float32 reference: %v", err)
	}
	defer mR.Close()
	m, err := decoder.Load(dir, decoder.Options{Quant: "int4", ResidentContext: 4096})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	arm := func(inOrder, rows bool) *residentDecoder {
		b, err := newWebGPUBackend("prefill-fast")
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { b.Close() })
		*kernels.ContextW4InOrder(b.ctx), *kernels.ContextPrefillRowsAttn(b.ctx) = inOrder, rows
		rf, ok, err := b.BuildResident(m)
		if err != nil || !ok {
			t.Fatalf("BuildResident: ok %v, %v", ok, err)
		}
		t.Cleanup(func() { rf.Close() })
		return rf.(*residentDecoder)
	}
	exact := arm(false, false)
	var cands []*residentDecoder
	for _, a := range prefillFastArms {
		cands = append(cands, arm(a.inOrder, a.rows))
	}
	say("backend %s, %d prompts to grade, planted defect %v, %d already in %s", exact.c.Backend(), len(set), defect, len(done), livePath)
	ctx := context.Background()
	for i, p := range set {
		if _, ok := done[p.id]; ok {
			continue
		}
		ids := all[i]
		cR := mR.NewCache(len(ids) + steps + 1)
		l, err := mR.PrefillLogitsForTest(ctx, ids, cR)
		if err != nil {
			t.Fatal(err)
		}
		ref := [][]float32{slices.Clone(l)}
		toks := []int{argmax(l)}
		for k := range steps {
			if l, err = mR.ForwardForTest(toks[k], cR); err != nil {
				t.Fatal(err)
			}
			ref = append(ref, slices.Clone(l))
			toks = append(toks, argmax(l))
		}
		embs := make([][]float32, len(ids))
		for r, id := range ids {
			embs[r] = slices.Clone(m.EmbedResidentForTest(id))
		}
		run := func(rd *residentDecoder, embs [][]float32) (pos []fidelity.Position, raw [][]float32) {
			rd.Reset()
			l, err := rd.PrefillLast(ctx, embs, 0)
			if err != nil {
				t.Fatalf("%s: prefill: %v", p.id, err)
			}
			raw = append(raw, slices.Clone(l))
			for k := range steps {
				if l, err = rd.Forward(m.EmbedResidentForTest(toks[k]), len(ids)+k); err != nil {
					t.Fatal(err)
				}
				raw = append(raw, slices.Clone(l))
			}
			for k := range raw {
				pos = append(pos, mropeScore(ref[k], raw[k]))
			}
			return pos, raw
		}
		line := prefillFastLine{ID: p.id, Cell: p.cell, Rows: len(ids), Tokens: toks}
		var a [][]float32
		line.Exact, a = run(exact, embs)
		if defect {
			embs = slices.Clone(embs)
			slices.Reverse(embs[len(embs)-8:])
		}
		for _, cand := range cands {
			pos, b := run(cand, embs)
			differ := 0
			for k := range a {
				if !slices.EqualFunc(a[k], b[k], func(x, y float32) bool { return math.Float32bits(x) == math.Float32bits(y) }) {
					differ++
				}
			}
			line.Candidates, line.Differ = append(line.Candidates, pos), append(line.Differ, differ)
		}
		j, _ := json.Marshal(line)
		if _, err := live.Write(append(j, '\n')); err != nil {
			t.Fatal(err)
		}
		done[p.id] = line
		say("prompt %d of %d %s: %d rows; the candidates' logits differ from the exact arm's at %v of %d positions", i+1, len(set), p.id, len(ids), line.Differ, len(a))
	}
	for a, arm := range prefillFastArms {
		var cells []fidelity.Cell
		differ := 0
		for _, p := range set {
			l := done[p.id]
			if len(cells) == 0 || cells[len(cells)-1].Name != p.cell {
				cells = append(cells, fidelity.Cell{Name: p.cell})
			}
			c := &cells[len(cells)-1]
			c.Prompts = append(c.Prompts, fidelity.Prompt{ID: l.ID, Candidate: l.Candidates[a], Exact: l.Exact})
			differ += l.Differ[a]
		}
		if differ == 0 {
			t.Fatalf("%s wrote the exact arm's logits everywhere: it never ran", arm.name)
		}
		pf, err := os.Create(filepath.Join(out, "positions-"+arm.name+".jsonl"))
		if err != nil {
			t.Fatal(err)
		}
		defer pf.Close()
		if err := fidelity.WritePositions(pf, cells); err != nil {
			t.Fatal(err)
		}
		v, err := fidelity.NonInferior(cells, fidelity.Criteria{AgreeMarginPts: 2, KLMargin: 0.10, Alpha: 0.05})
		if err != nil {
			t.Fatal(err)
		}
		show := func(name string, s fidelity.Summary) {
			say("%s, %s: %d prompts, %d positions; agreement %.2f%% exact %.2f%% (difference %+.2f pts, lower bound %+.2f); mean KL %.4f exact %.4f (ratio %.3f, upper bound %.3f); hard flips %d exact %d",
				arm.name, name, s.Prompts, s.Positions, s.AgreeCandPct, s.AgreeExactPct, s.AgreeDiffPts, s.AgreeDiffLCB, s.MeanKLCand, s.MeanKLExact, s.KLRatio, s.KLRatioUCB, s.FlipsCand, s.FlipsExact)
		}
		for _, c := range cells {
			show(c.Name, v.PerCell[c.Name])
		}
		show("pooled", v.Pooled)
		say("%s: hard flips pass %v, agreement pass %v, KL pass %v, cells past the margin %v %s", arm.name, v.FlipsPass, v.AgreePass, v.KLPass, pastMarginCells(v, 2), strings.Join(v.Reasons, "; "))
		if v.Pass == defect {
			t.Errorf("%s: non-inferior: %v, with the planted defect: %v", arm.name, v.Pass, defect)
		}
	}
}

// gatePrompt is one prompt of a fidelity gate, encoded.
type gatePrompt struct {
	id, cell string
	ids      []int
}

// gatePromptsFrom reads a gate's prompts from a file of one JSON object a line, as
// docs/measurements/webgpu-larger-gates-2026-12/prompts.py writes it. A prompt is the chat frame around its question and the
// first tokens of its text, cut so that the whole is exactly its row count.
func gatePromptsFrom(t *testing.T, tk *tokenizer.Tokenizer, path string) []gatePrompt {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	encode := func(s string) []int {
		ids, err := tk.Encode(s, false)
		if err != nil {
			t.Fatal(err)
		}
		return ids
	}
	tail := encode("<|im_end|>\n<|im_start|>assistant\n")
	var ps []gatePrompt
	for line := range strings.Lines(string(b)) {
		var p struct {
			ID, Cell, Ask, Text string
			Rows                int
		}
		if err := json.Unmarshal([]byte(line), &p); err != nil {
			t.Fatal(err)
		}
		ids, body := encode("<|im_start|>user\n"+p.Ask+"\n\n"), encode(p.Text)
		n := p.Rows - len(ids) - len(tail)
		if n < 1 || n > len(body) {
			t.Fatalf("%s: %d rows asked for, its text has %d tokens", p.ID, p.Rows, len(body))
		}
		ps = append(ps, gatePrompt{p.ID, p.Cell, slices.Concat(ids, body[:n], tail)})
	}
	return ps
}

// pastMarginCells names the cells whose own agreement estimate is more than margin points lower than the exact arm's.
func pastMarginCells(v fidelity.Verdict, margin float64) (names []string) {
	for name, s := range v.PerCell {
		if s.AgreeDiffPts < -margin {
			names = append(names, name)
		}
	}
	slices.Sort(names)
	return names
}

// attnSplitFidelityPositions is the decode steps scored for each prompt. The prefill's own position is left out: both arms
// share it.
const attnSplitFidelityPositions = 32

// attnSplitFidelityPrompt is one prompt, long enough that every decode step is past the lane's floor: passages of
// attnFidelityTexts taken from a start at a stride, then an instruction.
type attnSplitFidelityPrompt struct {
	Cell                              string
	Start, Stride, Texts, Instruction int
}

func (p attnSplitFidelityPrompt) id() string {
	return fmt.Sprintf("%s|s%d|d%d|n%d|i%d", p.Cell, p.Start, p.Stride, p.Texts, p.Instruction)
}

func (p attnSplitFidelityPrompt) text() string {
	n := len(attnFidelityTexts)
	parts := make([]string, p.Texts)
	for k := range parts {
		// Every pass over the set steps the start by one, so no two passes read alike.
		parts[k] = attnFidelityTexts[(p.Start+k*p.Stride+k/n)%n]
	}
	return "<|im_start|>user\n" + attnFidelityInstructions[p.Instruction] + "\n\n" + strings.Join(parts, "\n\n") + "<|im_end|>\n<|im_start|>assistant\n"
}

// attnSplitFidelitySet is the gate's prompts: 32 of about 2,300 rows, which fill 20 of the lane's 32 chunks, and 8 of
// about 5,000, which fill them all.
func attnSplitFidelitySet() []attnSplitFidelityPrompt {
	var ps []attnSplitFidelityPrompt
	for _, stride := range []int{1, 3, 5, 7} {
		for start := range len(attnFidelityTexts) {
			ps = append(ps, attnSplitFidelityPrompt{"floor", start, stride, 26, (start + stride) % len(attnFidelityInstructions)})
		}
	}
	for start := range len(attnFidelityTexts) {
		ps = append(ps, attnSplitFidelityPrompt{"full", start, 3, 56, start % len(attnFidelityInstructions)})
	}
	return ps
}

// TestAttnSplitFidelity grades split-KV decode attention against the exact kernel it replaces past the floor: both arms
// decode the float32 CPU model's own greedy tokens after one shared prefill, and each position is scored against that
// model's logits. It runs when GOINFER_ATTN_SPLIT_FIDELITY_OUT names the directory its records go in, on the checkpoint
// GOINFER_ATTN_SPLIT_FIDELITY_DIR (default ~/models/qwen2.5-0.5b-instruct), and resumes from the live log there.
// GOINFER_ATTN_SPLIT_FIDELITY_DEFECT=1 feeds the candidate the token before the right one on eight prompts, which must turn
// it red; GOINFER_ATTN_SPLIT_FIDELITY_PLAN=1 prints the prompts' hash and lengths and loads no model.
// GOINFER_ATTN_SPLIT_FIDELITY_PROMPTS names a file to read the prompts from (gatePromptsFrom) in place of the built-in set.
func TestAttnSplitFidelity(t *testing.T) {
	out := os.Getenv("GOINFER_ATTN_SPLIT_FIDELITY_OUT")
	if out == "" {
		t.Skip("set GOINFER_ATTN_SPLIT_FIDELITY_OUT to the directory the records go in")
	}
	home, _ := os.UserHomeDir()
	dir := os.Getenv("GOINFER_ATTN_SPLIT_FIDELITY_DIR")
	if dir == "" {
		dir = filepath.Join(home, "models", "qwen2.5-0.5b-instruct")
	}
	for _, root := range []string{"/Volumes/", "/srv/models"} {
		if strings.HasPrefix(dir, root) {
			t.Fatalf("%s is the archive, not a place to measure from", dir)
		}
	}
	defect := os.Getenv("GOINFER_ATTN_SPLIT_FIDELITY_DEFECT") == "1"
	began := time.Now()
	say := func(format string, a ...any) {
		fmt.Fprintf(os.Stderr, "%s [%5.0fs] %s\n", time.Now().Format("15:04:05"), time.Since(began).Seconds(), fmt.Sprintf(format, a...))
	}
	tk, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	var set []gatePrompt
	if path := os.Getenv("GOINFER_ATTN_SPLIT_FIDELITY_PROMPTS"); path != "" {
		set = gatePromptsFrom(t, tk, path)
	} else {
		for _, p := range attnSplitFidelitySet() {
			ids, err := tk.Encode(p.text(), false)
			if err != nil {
				t.Fatal(err)
			}
			set = append(set, gatePrompt{p.id(), p.Cell, ids})
		}
	}
	all := make([][]int, len(set))
	rows := map[string][]int{}
	for i, p := range set {
		all[i] = p.ids
		rows[p.cell] = append(rows[p.cell], len(p.ids))
	}
	say("%d prompts, prompt-set hash %s, rows by cell %v", len(set), fidelity.PromptSetHash(all), rows)
	if defect {
		set = set[:8]
	}
	if os.Getenv("GOINFER_ATTN_SPLIT_FIDELITY_PLAN") == "1" {
		return
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		t.Fatal(err)
	}
	livePath := filepath.Join(out, "positions-live.jsonl")
	done := map[string]attnFidelityLine{}
	if f, err := os.Open(livePath); err == nil {
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 1<<20), 1<<26)
		for sc.Scan() {
			var l attnFidelityLine
			if json.Unmarshal(sc.Bytes(), &l) == nil && l.ID != "" {
				done[l.ID] = l
			}
		}
		f.Close()
	}
	live, err := os.OpenFile(livePath, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		t.Fatal(err)
	}
	defer live.Close()

	mR, err := decoder.Load(dir, decoder.Options{Backend: "cpu", Quant: "f32"})
	if err != nil {
		t.Fatalf("the float32 reference: %v", err)
	}
	defer mR.Close()
	m, err := decoder.Load(dir, decoder.Options{Backend: "webgpu", Quant: "int4", ResidentContext: 8192})
	if err != nil {
		t.Fatalf("the int4 resident: %v", err)
	}
	defer m.Close()
	rd, ok := m.ResidentForwardForTest().(*residentDecoder)
	if !ok {
		t.Fatalf("the model is not resident on WebGPU: %s", m.ResidentDecline())
	}
	minKeys := kernels.ContextAttnSplitMinKeys(rd.c)
	floor := *minKeys
	say("backend %s, %d prompts to grade, lane floor %d keys, planted defect %v, %d prompts already in %s",
		rd.c.Backend(), len(set), floor, defect, len(done), livePath)

	ctx := context.Background()
	for i, p := range set {
		if _, ok := done[p.id]; ok {
			continue
		}
		ids := all[i]
		n := len(ids)
		if n+1 < floor {
			t.Fatalf("%s is %d rows: its first steps are below the lane's floor of %d keys", p.id, n, floor)
		}
		cR := mR.NewCache(n + attnSplitFidelityPositions + 1)
		l, err := mR.PrefillLogitsForTest(ctx, ids, cR)
		if err != nil {
			t.Fatalf("%s: reference prefill: %v", p.id, err)
		}
		toks := []int{argmax(l)}
		var ref [][]float32
		for k := range attnSplitFidelityPositions {
			if l, err = mR.ForwardForTest(toks[k], cR); err != nil {
				t.Fatalf("%s: reference step %d: %v", p.id, k, err)
			}
			ref = append(ref, slices.Clone(l))
			toks = append(toks, argmax(l))
		}
		rd.Reset()
		embs := make([][]float32, n)
		for r, id := range ids {
			embs[r] = slices.Clone(m.EmbedResidentForTest(id))
		}
		*minKeys = floor
		if _, err := rd.PrefillLast(ctx, embs, 0); err != nil {
			t.Fatalf("%s: resident prefill: %v", p.id, err)
		}
		// Each arm rewinds to the shared prefill and overwrites the other's rows.
		arm := func(minimum int, stale bool) (pos []fidelity.Position, raw [][]float32) {
			*minKeys = minimum
			for k := range attnSplitFidelityPositions {
				tok := toks[k]
				if stale {
					tok = append([]int{ids[n-1]}, toks...)[k]
				}
				l, err := rd.Forward(m.EmbedResidentForTest(tok), n+k)
				if err != nil {
					t.Fatalf("%s: resident step %d: %v", p.id, k, err)
				}
				raw = append(raw, slices.Clone(l))
				pos = append(pos, mropeScore(ref[k], l))
			}
			return pos, raw
		}
		line := attnFidelityLine{ID: p.id, Cell: p.cell, Rows: n, Tokens: toks}
		var rawExact, rawSplit [][]float32
		line.Exact, rawExact = arm(kernels.AttnSplitOff, false)
		line.Candidate, rawSplit = arm(floor, defect)
		for k := range rawExact {
			if !slices.EqualFunc(rawExact[k], rawSplit[k], func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
				line.Differ++
			}
		}
		b, _ := json.Marshal(line)
		if _, err := live.Write(append(b, '\n')); err != nil {
			t.Fatal(err)
		}
		done[p.id] = line
		say("prompt %d of %d %s: %d rows; the arms' logits differ at %d of %d positions", i+1, len(set), p.id, n, line.Differ, attnSplitFidelityPositions)
	}

	cells := []fidelity.Cell{{Name: "floor"}, {Name: "full"}}
	differ, positions := 0, 0
	for _, p := range set {
		l := done[p.id]
		c := &cells[0]
		if p.cell == "full" {
			c = &cells[1]
		}
		c.Prompts = append(c.Prompts, fidelity.Prompt{ID: l.ID, Candidate: l.Candidate, Exact: l.Exact})
		differ += l.Differ
		positions += len(l.Exact)
	}
	if defect {
		cells = cells[:1]
	}
	if differ == 0 {
		t.Fatalf("the two arms wrote the same logits at all %d positions: the lane never ran", positions)
	}
	pf, err := os.Create(filepath.Join(out, "positions.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	defer pf.Close()
	if err := fidelity.WritePositions(pf, cells); err != nil {
		t.Fatal(err)
	}
	v, err := fidelity.NonInferior(cells, fidelity.Criteria{AgreeMarginPts: 2, KLMargin: 0.10, Alpha: 0.05})
	if err != nil {
		t.Fatal(err)
	}
	show := func(name string, s fidelity.Summary) {
		say("%s: %d prompts, %d positions; agreement split %.2f%% exact %.2f%% (difference %+.2f pts, lower bound %+.2f); mean KL split %.4f exact %.4f (ratio %.3f, upper bound %.3f); hard flips split %d exact %d",
			name, s.Prompts, s.Positions, s.AgreeCandPct, s.AgreeExactPct, s.AgreeDiffPts, s.AgreeDiffLCB, s.MeanKLCand, s.MeanKLExact, s.KLRatio, s.KLRatioUCB, s.FlipsCand, s.FlipsExact)
	}
	for _, c := range cells {
		show(c.Name, v.PerCell[c.Name])
	}
	show("pooled", v.Pooled)
	say("the arms' logits differ at %d of %d positions; hard flips pass %v, agreement pass %v, KL pass %v, cells past the margin %v %s", differ, positions, v.FlipsPass, v.AgreePass, v.KLPass, pastMarginCells(v, 2), strings.Join(v.Reasons, "; "))
	if v.Pass == defect {
		t.Errorf("non-inferior: %v, with the planted defect: %v", v.Pass, defect)
	}
}
