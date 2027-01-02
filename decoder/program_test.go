package decoder

import (
	"context"
	"errors"
	"fmt"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
)

// rebuildProgramForTest rebuilds m's program from its Architecture, for a test that changes the Architecture after load to
// simulate another configuration: the program is what the forward reads.
func (m *Model) rebuildProgramForTest() { m.prog = buildProgram(m.w.Arch, m.w.HasExperts) }

// Gates P and L, on the per-token walker. Both change a model's
// built program and run the per-token forward over a fixed prompt on every tiny fixture whose family walks a program; a change
// is detected when the last position's logits differ in any bit, or the forward errors or panics.

// programFixture is one tiny checkpoint whose family walks a program, loaded at f32 on the CPU.
type programFixture struct {
	name string
	m    *Model
}

// programFixtures loads every tiny checkpoint directory under the two testdata trees whose family has a layer program. A
// directory that does not load is reported, not hidden; one whose weights are over programFixtureWeightCap is refused by
// name, as NOT RUN, before it loads.
func programFixtures(t *testing.T) []programFixture {
	t.Helper()
	dirs, refused := programFixtureDirs([]string{"../testdata", "testdata"})
	for _, r := range refused {
		t.Logf("%s NOT RUN: refused by size (a skip is not a pass)", r)
	}
	// GPT-2 (gitignored, so absent on CI) is the only fixture with learned positions and non-zero biases: the tiny fixtures'
	// biases are all zero, as HF initialises them.
	if _, err := os.Stat("../testdata/gpt2/config.json"); err == nil {
		dirs = append(dirs, "../testdata/gpt2")
	}
	var out []programFixture
	var notLoaded []string
	for _, d := range dirs {
		m, err := Load(d, Options{Backend: "cpu", Quant: "f32"})
		if err != nil {
			notLoaded = append(notLoaded, filepath.Base(d)+": "+firstLine(err.Error()))
			continue
		}
		t.Cleanup(func() { m.Close() })
		if m.prog.Layers == nil {
			continue // its own loop: no layer program yet
		}
		out = append(out, programFixture{name: filepath.Base(d), m: m})
	}
	if len(notLoaded) > 0 {
		t.Logf("%d tiny directories did not load as text models (not counted): %s", len(notLoaded), strings.Join(notLoaded, "; "))
	}
	if len(out) == 0 {
		t.Skip("no tiny fixture with a layer program is present")
	}
	return out
}

// programFixtureWeightCap is the most weight bytes a fixture the name filter admits may hold: well above every tiny fixture,
// far below a real checkpoint under a tiny name, which every sweep would otherwise load at f32.
const programFixtureWeightCap = 32 << 20

// programFixtureDirs lists the tiny fixtures under roots: a directory with a config.json, or a .gguf file, whose name is a tiny
// fixture's (isTinyFixtureName). refused names each one the filter admits whose weights (programFixtureWeightBytes) are over
// programFixtureWeightCap, with its size; it is not in dirs.
func programFixtureDirs(roots []string) (dirs, refused []string) {
	for _, root := range roots {
		ents, err := os.ReadDir(root)
		if err != nil {
			continue
		}
		for _, e := range ents {
			if !isTinyFixtureName(e.Name()) {
				continue
			}
			d := filepath.Join(root, e.Name())
			if !e.IsDir() {
				if !strings.HasSuffix(e.Name(), ".gguf") {
					continue
				}
				// a tiny GGUF fixture (gpt-oss's is one)
			} else if _, err := os.Stat(filepath.Join(d, "config.json")); err != nil {
				continue
			}
			if n := programFixtureWeightBytes(d); n > programFixtureWeightCap {
				refused = append(refused, fmt.Sprintf("%s (%d weight bytes, cap %d)", e.Name(), n, programFixtureWeightCap))
				continue
			}
			dirs = append(dirs, d)
		}
	}
	return dirs, refused
}

// programFixtureWeightBytes is the size of a .gguf file, or of the weight files (.safetensors, .bin, .gguf, .pt, .pth)
// directly in a directory, through symlinks.
func programFixtureWeightBytes(path string) int64 {
	fi, err := os.Stat(path)
	if err != nil {
		return 0
	}
	if !fi.IsDir() {
		return fi.Size()
	}
	ents, err := os.ReadDir(path)
	if err != nil {
		return 0
	}
	var n int64
	for _, e := range ents {
		switch filepath.Ext(e.Name()) {
		case ".safetensors", ".bin", ".gguf", ".pt", ".pth":
			if fi, err := os.Stat(filepath.Join(path, e.Name())); err == nil && !fi.IsDir() {
				n += fi.Size()
			}
		}
	}
	return n
}

// isTinyFixtureName reports whether a testdata entry's name marks a tiny fixture: "tiny", optionally followed by digits, as a
// whole token between '-', '_' or '.'. So llama-tiny, gemma4-moe-kv-tiny32 and gptoss_tiny.gguf match, and tinyllama-awq (a
// real 1.1B checkpoint, 4.2 GB at f32) does not.
func isTinyFixtureName(name string) bool {
	for _, tok := range strings.FieldsFunc(name, func(r rune) bool { return r == '-' || r == '_' || r == '.' }) {
		if rest, ok := strings.CutPrefix(tok, "tiny"); ok && strings.Trim(rest, "0123456789") == "" {
			return true
		}
	}
	return false
}

func firstLine(s string) string {
	if before, _, ok := strings.Cut(s, "\n"); ok {
		return before
	}
	return s
}

// programPrompt is long enough to pass every tiny fixture's sliding window, and short enough for every context.
func programPrompt(m *Model) []int {
	n := 24
	if mp := m.w.Cfg.MaxPositions; mp > 0 && mp < n+2 {
		n = mp - 2
	}
	ids := make([]int, n)
	for i := range ids {
		ids[i] = (i*7 + 3) % m.w.Arch.VocabSize
	}
	return ids
}

// walkerMode names the walker a run goes through: the per-token forward, the batched forward (forwardN, exact attention), or
// MC3c's multi-sequence step (two sequences in lockstep, the first one's logits read).
type walkerMode string

const (
	modeToken walkerMode = "token"
	modeBatch walkerMode = "batch"
	modeMulti walkerMode = "multi"
)

var walkerModes = []walkerMode{modeToken, modeBatch, modeMulti}

// eligible reports whether m's unchanged model runs mode at all, so a mode it declines is not read as a change.
func (mode walkerMode) eligible(m *Model, n int) bool {
	switch mode {
	case modeBatch:
		return m.canBatchN(n) || m.qwen35BatchNAnyPos(n, m.NewCache(n))
	case modeMulti:
		return m.cpuBatchModelEligible() == nil && cpuBatchCacheEligible(m.NewCache(n)) == nil
	}
	return true
}

// runProgram runs ids through mode with prog and returns the last logits, or the error or panic it ended on.
func runProgram(m *Model, prog *layerProgram, ids []int, mode walkerMode) (logits []float32, err error) {
	mm := *m
	mm.prog = prog
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("panic: %v", r)
		}
	}()
	newCache := func() *KVCache {
		c := mm.NewCache(len(ids))
		if len(m.w.Arch.MRopeSection) > 0 {
			// A text prompt's m-RoPE positions are (p, p, p), where the section and the interleave cannot show: give each axis its own.
			c.c.MRopePos = make([][3]int, len(ids))
			for i := range ids {
				c.c.MRopePos[i] = [3]int{i, i / 2, i % 3}
			}
		}
		return c
	}
	switch mode {
	case modeBatch:
		c := newCache()
		if !mm.canBatchN(len(ids)) && mm.qwen35BatchNAnyPos(len(ids), c) {
			all, ferr := mm.walkBatchExact(context.Background(), mm.embedN(ids), c)
			if ferr != nil {
				return nil, ferr
			}
			hidden := mm.w.Arch.HiddenDim
			return slices.Clone(mm.logitsFromNormed(all[(len(ids)-1)*hidden:], c)), nil
		}
		rows, ferr := mm.forwardN(context.Background(), ids, c)
		if ferr != nil {
			return nil, ferr
		}
		return slices.Clone(rows[len(rows)-1]), nil
	case modeMulti:
		c0, c1 := newCache(), newCache()
		for i, id := range ids {
			rows, ferr := mm.decodeMultiStep([]int{id, ids[len(ids)-1-i]}, []*KVCache{c0, c1})
			if ferr != nil {
				return nil, ferr
			}
			logits = rows[0]
		}
		return slices.Clone(logits), nil
	}
	cache := newCache()
	for _, id := range ids {
		lg, ferr := mm.forward(id, cache)
		if ferr != nil {
			return nil, ferr
		}
		logits = lg
	}
	return slices.Clone(logits), nil
}

// outcome compares a changed forward's result with the unchanged one.
func outcome(ref []float32, got []float32, err error) string {
	if err != nil {
		return "error"
	}
	for i := range ref {
		if math.Float32bits(ref[i]) != math.Float32bits(got[i]) {
			return "changed"
		}
	}
	return "same"
}

// cloneProgram copies p deeply enough that a test may change any operation's parameters.
func cloneProgram(p *layerProgram) *layerProgram {
	c := *p
	c.SenseNovaVisits = slices.Clone(p.SenseNovaVisits)
	c.Layers = make([][]op, len(p.Layers))
	for l, ops := range p.Layers {
		c.Layers[l] = slices.Clone(ops)
		for i := range c.Layers[l] {
			o := &c.Layers[l][i]
			o.Rope.InvFreq = slices.Clone(o.Rope.InvFreq)
			o.Rope.MRopeSection = slices.Clone(o.Rope.MRopeSection)
			o.MLA.InvFreq = slices.Clone(o.MLA.InvFreq)
			o.Gated.Rope.InvFreq = slices.Clone(o.Gated.Rope.InvFreq)
			o.Gated.Rope.MRopeSection = slices.Clone(o.Gated.Rope.MRopeSection)
			o.G4.InvFreq = slices.Clone(o.G4.InvFreq)
		}
	}
	return &c
}

// TestProgram_P_plants is gate P: a dropped operation, two swapped operations, and a parameter off by one each change the
// logits on at least one fixture, through each walker.
func TestProgram_P_plants(t *testing.T) {
	fx := programFixtures(t)
	plants := []struct {
		name string
		// apply changes layer 0 of a clone; false when the fixture has nothing it applies to.
		apply func(a *darch.Architecture, ops []op) ([]op, bool)
	}{
		{"drop layer 0's second residual", func(_ *darch.Architecture, ops []op) ([]op, bool) {
			idx := indexesOf(ops, opResidual)
			if len(idx) == 0 {
				return ops, false
			}
			i := idx[len(idx)-1] // the parallel block has one
			if len(idx) > 1 {
				i = idx[1]
			}
			return append(ops[:i:i], ops[i+1:]...), true
		}},
		{"swap layer 0's qk-norm and rope, or its first norm and the operation after it", func(_ *darch.Architecture, ops []op) ([]op, bool) {
			if len(ops) < 2 {
				return ops, false
			}
			qn, rp := indexesOf(ops, opQKNorm), indexesOf(ops, opRope)
			i, j := 0, 1 // the input norm and the operation after it (proj-qkv, or a whole sublayer such as MLA)
			if len(qn) > 0 && len(rp) > 0 {
				i, j = qn[0], rp[0]
			}
			ops[i], ops[j] = ops[j], ops[i]
			return ops, true
		}},
		{"rope one pair short on layer 0", func(_ *darch.Architecture, ops []op) ([]op, bool) {
			r := indexesOf(ops, opRope)
			if len(r) == 0 || len(ops[r[0]].Rope.InvFreq) < 2 {
				return ops, false
			}
			p := &ops[r[0]].Rope
			p.InvFreq = p.InvFreq[:len(p.InvFreq)-1]
			return ops, true
		}},
		{"attention window one key short on the first windowed layer", nil},
	}
	type tally struct {
		changed, ran int
		cells        []string
	}
	tallies := make([][]tally, len(walkerModes)) // [mode][plant]
	for mi := range tallies {
		tallies[mi] = make([]tally, len(plants))
	}
	type cell struct {
		mi, pi int
		res    string
	}
	allRan := eachFixture(t, fx, func(t *testing.T, f programFixture) func() {
		ids := programPrompt(f.m)
		var cells []cell
		for mi, mode := range walkerModes {
			if !mode.eligible(f.m, len(ids)) {
				continue
			}
			ref, err := runProgram(f.m, f.m.prog, ids, mode)
			if err != nil {
				t.Fatalf("%s (%s): the unchanged program fails: %v", f.name, mode, err)
			}
			for pi, pl := range plants {
				c := cloneProgram(f.m.prog)
				ok := false
				if pl.apply != nil {
					c.Layers[0], ok = pl.apply(f.m.w.Arch, c.Layers[0])
				} else {
				windowed:
					for l := range c.Layers {
						for i := range c.Layers[l] {
							if o := &c.Layers[l][i]; o.Kind == opAttention && o.Attn.Window > 1 {
								o.Attn.Window--
								ok = true
								break windowed
							}
						}
					}
				}
				if !ok {
					continue
				}
				got, err := runProgram(f.m, c, ids, mode)
				cells = append(cells, cell{mi, pi, outcome(ref, got, err)})
			}
		}
		return func() {
			for _, c := range cells {
				tl := &tallies[c.mi][c.pi]
				tl.ran++
				if c.res != "same" {
					tl.changed++
				}
				tl.cells = append(tl.cells, f.name+"="+c.res)
			}
		}
	})
	if !allRan || t.Failed() {
		return
	}
	for mi, mode := range walkerModes {
		for pi, pl := range plants {
			tl := tallies[mi][pi]
			if tl.ran == 0 {
				t.Logf("P %s %q NOT RUN: no fixture this walker runs has what it changes", mode, pl.name)
				continue
			}
			t.Logf("P %s %q: changed on %d of %d fixtures it applies to (%s)", mode, pl.name, tl.changed, tl.ran, strings.Join(tl.cells, " "))
			if tl.changed == 0 {
				t.Errorf("P %s %q changed nothing on any fixture: the walker does not read what the plant changed", mode, pl.name)
			}
		}
	}
}

// eachFixture runs body as one parallel subtest per fixture (<test>/fixtures/<name>), so each fixture's time is its own in a
// -json stream and -run can name one. A body touches only its own fixture's model, test seams included; what it adds to the
// sweep's shared tallies it returns as apply, which eachFixture runs after every subtest has finished, in fixture order, so
// the tallies read as a serial sweep's. It reports whether every fixture's subtest ran: a sweep's checks across fixtures read
// only a whole sweep, and when -run named a subset it logs that they are NOT RUN.
func eachFixture(t *testing.T, fx []programFixture, body func(t *testing.T, f programFixture) (apply func())) bool {
	t.Helper()
	ranAt := make([]bool, len(fx))
	applies := make([]func(), len(fx))
	t.Run("fixtures", func(t *testing.T) {
		for i, f := range fx {
			t.Run(f.name, func(t *testing.T) {
				t.Parallel()
				ranAt[i] = true
				applies[i] = body(t, f)
			})
		}
	})
	ran := 0
	for i := range fx {
		if ranAt[i] {
			ran++
		}
		if applies[i] != nil {
			applies[i]()
		}
	}
	if ran < len(fx) {
		t.Logf("the checks across fixtures NOT RUN: -run named %d of the %d fixtures", ran, len(fx))
		return false
	}
	return true
}

func indexesOf(ops []op, k opKind) []int {
	var idx []int
	for i := range ops {
		if ops[i].Kind == k {
			idx = append(idx, i)
		}
	}
	return idx
}

// programParamUnreached names the (kind, parameter) pairs no tiny fixture's logits can show, each with the reason. Gate L
// passes a pair only when it changes some fixture's logits, or is listed here; a listed pair that does change is stale.
var programParamUnreached = map[string]string{
	"attention.Sinks":        "the walker sets it at the call from the layer's weights (LayerWeights.AttnSinks); the builder leaves it nil, so a changed program value is overwritten",
	"embed.PLEPadID":         "RunLayersFromEmbed's multimodal PLE pad id for a pre-embedded row with no token id; text forwards pass the token's own id",
	"gated-attn.Attn.Sinks":  "gated attention runs attendQuery, which takes no sink term, and the builder leaves it nil",
	"ffn.Limit":              "gpt-oss's clamp bound: the tiny fixture's gate and up values never reach 7, so a doubled bound clamps nothing either",
	"ffn.MoE.PerExpertScale": "Gemma 4's router extra in MoEConfig: its MoE block (opGemma4MoE) reads the router from its weights, and no other MoE reads it",
	"ffn.MoE.RouterPreNorm":  "Gemma 4's router extra in MoEConfig: its MoE block (opGemma4MoE) reads the router from its weights, and no other MoE reads it",
	"head.Norm.Slot":         "the head has one norm weight; the slot names it and is not read",
	"proj-qkv.SubNormEps":    "ProjParams serves both projection operations; the norm is on the output projection's input (proj-o.SubNormEps), and the builder leaves it 0 here",
}

// programParamNeeds names the fixture that alone reaches a pair. Where that fixture is absent (it is gitignored), the pair is
// reported NOT RUN, never passed.
var programParamNeeds = map[string]string{
	"embed.LearnedPos": "gpt2",
	"embed.PLE":        "gemma4-emodel-tiny",
	"residual.Scale":   "granite-tiny",
	"norm.Bias":        "gpt2",
	"head.Norm.Bias":   "gpt2",
}

// TestProgram_L_everyParameterIsLive is gate L: every parameter the builder emits, changed alone in every operation that carries
// it, changes the logits of at least one fixture through the per-token walker. Through the batched and multi-sequence walkers it
// must change every fixture they run whose per-token logits it changes: a walker that read the parameter from elsewhere would
// keep that fixture's logits.
func TestProgram_L_everyParameterIsLive(t *testing.T) {
	t.Parallel()
	fx := programFixtures(t)
	type tally struct {
		changed, errored, same []string
	}
	// res[mode][key][fixture]: what changing key did to that fixture's logits through that walker.
	res := map[walkerMode]map[string]map[string]string{}
	pairs := map[string]*tally{}
	for _, mode := range walkerModes {
		res[mode] = map[string]map[string]string{}
	}
	type outcomeAt struct {
		mode     walkerMode
		key, r   string
		errFirst string
	}
	allRan := eachFixture(t, fx, func(t *testing.T, f programFixture) func() {
		ids := programPrompt(f.m)
		var outs []outcomeAt
		for _, mode := range walkerModes {
			if !mode.eligible(f.m, len(ids)) {
				continue
			}
			ref, err := runProgram(f.m, f.m.prog, ids, mode)
			if err != nil {
				t.Fatalf("%s (%s): the unchanged program fails: %v", f.name, mode, err)
			}
			for _, key := range programParamKeys(f.m.prog) {
				c := cloneProgram(f.m.prog)
				programPerturb(c, key)
				got, err := runProgram(f.m, c, ids, mode)
				o := outcomeAt{mode: mode, key: key, r: outcome(ref, got, err)}
				if o.r == "error" {
					o.errFirst = firstLine(err.Error())
				}
				outs = append(outs, o)
			}
		}
		return func() {
			for _, o := range outs {
				if res[o.mode][o.key] == nil {
					res[o.mode][o.key] = map[string]string{}
				}
				res[o.mode][o.key][f.name] = o.r
				if o.mode != modeToken {
					continue
				}
				tl := pairs[o.key]
				if tl == nil {
					tl = &tally{}
					pairs[o.key] = tl
				}
				switch o.r {
				case "changed":
					tl.changed = append(tl.changed, f.name)
				case "error":
					tl.errored = append(tl.errored, f.name+" ("+o.errFirst+")")
				default:
					tl.same = append(tl.same, f.name)
				}
			}
		}
	})
	if !allRan || t.Failed() {
		return
	}
	keys := make([]string, 0, len(pairs))
	for k := range pairs {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	for _, k := range keys {
		tl := pairs[k]
		isLive := len(tl.changed) > 0 || len(tl.errored) > 0
		t.Logf("L token %-28s changed %2d  error %2d  same %2d  %s", k, len(tl.changed), len(tl.errored), len(tl.same), firstOf(tl.changed, tl.errored))
		reason, listed := programParamUnreached[k]
		if need, ok := programParamNeeds[k]; ok && !isLive && !hasFixture(fx, need) {
			t.Logf("L %s NOT RUN: only %s reaches it, and it is not present (a skip is not a pass)", k, need)
			continue
		}
		switch {
		case isLive && listed:
			t.Errorf("L %s is listed as unreached (%s) but changes the logits: remove it from programParamUnreached", k, reason)
		case !isLive && !listed:
			t.Errorf("L %s changed no fixture's logits: the walker may read it from elsewhere, or no fixture reaches it (then list it, with the reason)", k)
		}
	}
	for k := range programParamUnreached {
		if pairs[k] == nil {
			t.Errorf("L %s is listed as unreached but no fixture's program carries it: remove it", k)
		}
	}
	// The other walkers, against the per-token one, fixture by fixture. Only a per-token CHANGE binds them: an error is the path's
	// own (a width one too large overruns the per-token scratch, and the batched path, allocating per call, computes an extra zero
	// column that the logits cannot show).
	for _, mode := range []walkerMode{modeBatch, modeMulti} {
		checked, notRun := 0, 0
		for _, k := range keys {
			n := 0
			for f, r := range res[mode][k] {
				if res[modeToken][k][f] != "changed" {
					continue
				}
				n++
				if r == "same" {
					t.Errorf("L %s %s: changes %s's per-token logits but not its %s logits: that walker does not read it from the program", mode, k, f, mode)
				}
			}
			if n == 0 {
				notRun++
				t.Logf("L %s %-28s NOT RUN: no fixture this walker runs shows it per token", mode, k)
				continue
			}
			checked++
		}
		t.Logf("L %s: %d parameters checked against the per-token walker, %d not run", mode, checked, notRun)
	}
}

func hasFixture(fx []programFixture, name string) bool {
	for _, f := range fx {
		if f.name == name {
			return true
		}
	}
	return false
}

func firstOf(a, b []string) string {
	if len(a) > 0 {
		return "e.g. " + a[0]
	}
	if len(b) > 0 {
		return "e.g. " + b[0]
	}
	return ""
}

// programParamKeys lists the "kind.Field" parameter paths p carries, once each. The embedding and head stages are "embed" and
// "head".
func programParamKeys(p *layerProgram) []string {
	seen := map[string]bool{}
	var keys []string
	add := func(prefix string, v reflect.Value) {
		walkParams(prefix, v, func(path string, _ reflect.Value) {
			if !seen[path] {
				seen[path] = true
				keys = append(keys, path)
			}
		})
	}
	add("embed", reflect.ValueOf(&p.Embed).Elem())
	add("head", reflect.ValueOf(&p.Head).Elem())
	for _, ops := range p.Layers {
		for i := range ops {
			if v, name, ok := opParamValue(&ops[i]); ok {
				add(name, v)
			}
		}
	}
	return keys
}

// programPerturb changes the parameter at key in every place p carries it: an integer by one, a float doubled (or set to 1
// from 0), a flag toggled, a slice one element short.
func programPerturb(p *layerProgram, key string) {
	visit := func(prefix string, v reflect.Value) {
		walkParams(prefix, v, func(path string, f reflect.Value) {
			if path == key {
				perturbValue(f)
			}
		})
	}
	visit("embed", reflect.ValueOf(&p.Embed).Elem())
	visit("head", reflect.ValueOf(&p.Head).Elem())
	for _, ops := range p.Layers {
		for i := range ops {
			if v, name, ok := opParamValue(&ops[i]); ok {
				visit(name, v)
			}
		}
	}
}

// opParamValue returns the parameter struct of o's kind, settable, and the kind's name.
func opParamValue(o *op) (reflect.Value, string, bool) {
	var p any
	switch o.Kind {
	case opNorm:
		p = &o.Norm
	case opProjQKV, opProjO:
		p = &o.Proj
	case opQKNorm:
		p = &o.QKNorm
	case opRope:
		p = &o.Rope
	case opAttnTemp:
		p = &o.Temp
	case opAttention:
		p = &o.Attn
	case opOutGate:
		p = &o.Gate
	case opFFN:
		p = &o.FFN
	case opResidual:
		p = &o.Res
	case opMLA:
		p = &o.MLA
	case opKDA:
		p = &o.KDA
	case opMamba2:
		p = &o.Mamba
	case opDeltaNet:
		p = &o.Delta
	case opGatedAttn:
		p = &o.Gated
	case opGemma4Attn:
		p = &o.G4
	case opGemma4MoE, opPLE:
		p = &o.Norms
	default:
		return reflect.Value{}, "", false
	}
	return reflect.ValueOf(p).Elem(), o.Kind.String(), true
}

// walkParams calls fn on every leaf field under v, recursing into nested structs (MoEConfig, the head's norm).
func walkParams(prefix string, v reflect.Value, fn func(path string, f reflect.Value)) {
	for i := range v.NumField() {
		sf, f := v.Type().Field(i), v.Field(i)
		if !sf.IsExported() {
			continue
		}
		path := prefix + "." + sf.Name
		if f.Kind() == reflect.Struct {
			walkParams(path, f, fn)
			continue
		}
		fn(path, f)
	}
}

func perturbValue(f reflect.Value) {
	switch f.Kind() {
	case reflect.Bool:
		f.SetBool(!f.Bool())
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		f.SetInt(f.Int() + 1)
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		f.SetUint(f.Uint() + 1)
	case reflect.Float32, reflect.Float64:
		if f.Float() == 0 {
			f.SetFloat(1)
		} else {
			f.SetFloat(f.Float() * 2)
		}
	case reflect.Slice:
		if f.Len() > 0 {
			f.Set(f.Slice(0, f.Len()-1))
		}
	default:
		panic(errors.New("perturbValue: unhandled kind " + f.Kind().String()))
	}
}

// TestProgram_gemma4DenseFormWithoutStateIsAnError holds the per-token walker to an error, not a nil dereference, when a model
// without Gemma 4's per-token state carries Gemma 4's dense FFN form (gate L's ffn.Form perturbation does this). Called
// without runProgram's recover, so a panic fails the test.
func TestProgram_gemma4DenseFormWithoutStateIsAnError(t *testing.T) {
	for _, dir := range []string{"../testdata/llama-tiny", "../testdata/nemotron3nano-tiny"} {
		m, err := Load(dir, Options{Backend: "cpu", Quant: "f32"})
		if err != nil {
			t.Fatalf("%s: %v", dir, err)
		}
		c := cloneProgram(m.prog)
		n := 0
		for _, ops := range c.Layers {
			for i := range ops {
				if ops[i].Kind == opFFN {
					ops[i].FFN.Form, n = ffnGemma4Dense, n+1
				}
			}
		}
		if n == 0 {
			t.Fatalf("%s: no FFN operation to change", dir)
		}
		mm := *m
		mm.prog = c
		_, err = mm.forward(programPrompt(m)[0], mm.NewCache(4))
		if err == nil || !strings.Contains(err.Error(), "without Gemma 4 state") {
			t.Errorf("%s: forward with Gemma 4's dense FFN form returned %v, want the without-Gemma-4-state error", dir, err)
		}
		m.Close()
	}
}

// TestProgram_gemma4OpsWithoutStateAreErrors holds both CPU walkers to an error, not a nil dereference, when a model without
// Gemma 4's state carries one of Gemma 4's own operations in place of its attention or FFN. Called without runProgram's
// recover, so a panic fails the test.
func TestProgram_gemma4OpsWithoutStateAreErrors(t *testing.T) {
	m, err := Load("../testdata/llama-tiny", Options{Backend: "cpu", Quant: "f32"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	for _, c := range []struct {
		from, to opKind
	}{{opAttention, opGemma4Attn}, {opFFN, opGemma4MoE}, {opFFN, opPLE}} {
		t.Run(c.to.String(), func(t *testing.T) {
			p := cloneProgram(m.prog)
			n := 0
			for _, ops := range p.Layers {
				for i := range ops {
					if ops[i].Kind == c.from {
						ops[i].Kind, n = c.to, n+1
					}
				}
			}
			if n == 0 {
				t.Fatalf("no %v operation to change", c.from)
			}
			mm := *m
			mm.prog = p
			if _, err := mm.forward(programPrompt(m)[0], mm.NewCache(4)); err == nil || !strings.Contains(err.Error(), "without Gemma 4 state") {
				t.Errorf("per-token walker with %v returned %v, want the without-Gemma-4-state error", c.to, err)
			}
			ids := programPrompt(m)
			if _, err := mm.walkBatch(context.Background(), p, mm.embedN(ids), mm.NewCache(len(ids)), false, len(ids), nil, nil); err == nil || !strings.Contains(err.Error(), "without Gemma 4 state") {
				t.Errorf("batched walker with %v returned %v, want the without-Gemma-4-state error", c.to, err)
			}
		})
	}
}
