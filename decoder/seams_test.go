package decoder

import (
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// Gates H, C and S, on every tiny fixture whose family
// walks a program, each with its planted defect (Seams.SeamPlant). A gate returns the fixtures it found wrong; one it cannot
// reach is reported, never passed.

func sameBits(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return false
		}
	}
	return true
}

// seamLogits runs the plain per-token forward over ids on a fresh cache and returns the last logits.
func seamLogits(t *testing.T, m *Model, ids []int) []float32 {
	t.Helper()
	cache := m.NewCache(len(ids))
	var lg []float32
	for _, id := range ids {
		out, err := m.forward(id, cache)
		if err != nil {
			t.Fatal(err)
		}
		lg = append(lg[:0], out...)
	}
	return lg
}

// gateH: HiddenLast's row is the forward's final hidden state (the residual after the last token, head-normed), and the head
// over it is the forward's last logits.
func gateH(t *testing.T, m *Model, ids []int) error {
	cache := m.NewCache(len(ids))
	var h []float32
	for _, id := range ids {
		var err error
		if h, err = m.runLayers(id, cache); err != nil {
			return err
		}
	}
	want := slices.Clone(h)
	hp := &m.program().Head
	b := m.w.FinalNormBias
	if !hp.Norm.Bias {
		b = nil
	}
	if len(m.w.FinalNorm) > 0 {
		applyNorm(hp.Norm, want, want, m.w.FinalNorm, b, m.w.Arch.HiddenDim) // the head's norm, not the seam's own path
	}
	got, err := m.HiddenLast(ids)
	if err != nil {
		return err
	}
	if !sameBits(got, want) {
		return fmt.Errorf("HiddenLast's row is not the forward's final hidden state")
	}
	if !sameBits(m.logitsFromNormed(slices.Clone(got), m.NewCache(1)), seamLogits(t, m, ids)) {
		return fmt.Errorf("the head over HiddenLast's row is not the forward's last logits")
	}
	return nil
}

// captureAll feeds ids[:n-1] to a fresh cache, then captures every layer's residual at the last token.
func captureAll(m *Model, ids []int) ([]float32, [][]float32, error) {
	n := len(ids)
	cache := m.NewCache(n)
	for _, id := range ids[:n-1] {
		if _, err := m.forward(id, cache); err != nil {
			return nil, nil, err
		}
	}
	layers := make([]int, m.w.Arch.NumLayers)
	for l := range layers {
		layers[l] = l
	}
	lg, hidden, err := m.ForwardCapture(ids[n-1], cache, layers)
	return slices.Clone(lg), hidden, err
}

// gateC: the residual captured after layer l is the forward over the same prompt with the program cut to layers 0..l; the
// capture leaves the logits as they were.
func gateC(t *testing.T, m *Model, ids []int) error {
	lg, hidden, err := captureAll(m, ids)
	if err != nil {
		return err
	}
	if !sameBits(lg, seamLogits(t, m, ids)) {
		return fmt.Errorf("ForwardCapture changed the logits")
	}
	for l := range m.w.Arch.NumLayers {
		cut := *m.program()
		cut.Layers = cut.Layers[:l+1]
		mm := *m
		mm.prog = &cut
		cache := mm.NewCache(len(ids))
		cache.c.ManualPos = true // the cut program never reaches the last layer, whose append would step the position
		var h []float32
		for _, id := range ids {
			if h, err = mm.runLayers(id, cache); err != nil {
				return err
			}
		}
		if !sameBits(hidden[l], h) {
			return fmt.Errorf("layer %d: the captured residual is not the forward cut after that layer", l)
		}
	}
	return nil
}

// gateS: every layer from 1 on is rebuilt bit for bit from the residual before it and the captured contributions, applied as
// the layer's own residual operations apply them. A layer with an in-place operation the contributions do not cover is skipped.
func gateS(t *testing.T, m *Model, ids []int) (checked, skipped int, err error) {
	_, resid, err := captureAll(m, ids)
	if err != nil {
		return 0, 0, err
	}
	n := len(ids)
	cache := m.NewCache(n + 1)
	for _, id := range ids[:n-1] {
		if _, err := m.forward(id, cache); err != nil {
			return 0, 0, err
		}
	}
	attn, mlp, _, _, err := m.ForwardSubCapture(ids[n-1], cache)
	if err != nil {
		return 0, 0, err
	}
	prog := m.program()
layers:
	for l := 1; l < len(prog.Layers); l++ {
		h := slices.Clone(resid[l-1])
		lastFFN := false
		for _, o := range prog.Layers[l] {
			switch o.Kind {
			case opFFN:
				lastFFN = true
			case opProjO, opMLA, opKDA, opShortConv, opMamba2, opDeltaNet, opGatedAttn, opGemma4Attn:
				lastFFN = false
			case opGemma4MoE, opPLE:
				skipped++
				continue layers
			case opLayerScale:
				if s := m.w.Layers[l].LayerScalar; s != 0 {
					for i := range h {
						h[i] *= s
					}
				}
			case opResidual:
				switch {
				case o.Res.Two:
					addResidual2(h, attn[l], mlp[l])
				default:
					c := attn[l]
					if lastFFN {
						c = mlp[l]
					}
					if o.Res.Scale != 0 {
						addScaled(h, c, float32(o.Res.Scale))
					} else {
						addResidual(h, c)
					}
				}
			}
		}
		if !sameBits(h, resid[l]) {
			return checked, skipped, fmt.Errorf("layer %d: the residual is not rebuilt from the one before it and the captured contributions", l)
		}
		checked++
	}
	// The capture leaves the stream as it was: the next token's logits after it equal those after a plain step.
	plain := m.NewCache(n + 1)
	for _, id := range ids {
		if _, err := m.forward(id, plain); err != nil {
			return checked, skipped, err
		}
	}
	lp, err := m.forward(ids[0], plain)
	if err != nil {
		return checked, skipped, err
	}
	lp = slices.Clone(lp)
	lc, err := m.forward(ids[0], cache)
	if err != nil {
		return checked, skipped, err
	}
	if !sameBits(lp, lc) {
		return checked, skipped, fmt.Errorf("ForwardSubCapture changed the stream: the next token's logits differ")
	}
	return checked, skipped, nil
}

func TestSeams_gates(t *testing.T) {
	fx := programFixtures(t)
	ran := 0
	eachFixture(t, fx, func(t *testing.T, f programFixture) func() {
		count := func() { ran++ }
		ids := programPrompt(f.m)
		if err := gateH(t, f.m, ids); err != nil {
			t.Errorf("H %s: %v", f.name, err)
		}
		if err := gateC(t, f.m, ids); err != nil {
			t.Errorf("C %s: %v", f.name, err)
		}
		if f.m.program().SubCaptureUncovered() {
			t.Logf("S %s NOT RUN: ForwardSubCapture refuses it (a PLE branch or MoE block; TestSeams_subCaptureRefusedWhereGateSCannotRun)", f.name)
			return count
		}
		checked, skipped, err := gateS(t, f.m, ids)
		switch {
		case err != nil:
			t.Errorf("S %s: %v", f.name, err)
		case checked == 0:
			t.Errorf("S %s: no layer rebuilt (%d skipped), but ForwardSubCapture serves it", f.name, skipped)
		default:
			t.Logf("S %s: %d layers rebuilt, %d skipped", f.name, checked, skipped)
		}
		return count
	})
	t.Logf("H, C, S over %d of %d fixtures", ran, len(fx))
}

// TestSeams_subCaptureRefusedWhereGateSCannotRun pins the owner's condition (2026-10-16): ForwardSubCapture, and its bisect hook,
// refuse exactly the fixtures where gate S cannot rebuild a layer (Gemma 4's E-models and 26B MoE: the PLE branch and the MoE
// block), and serve every other one. HiddenLast and ForwardCapture serve all of them (TestSeams_gates).
func TestSeams_subCaptureRefusedWhereGateSCannotRun(t *testing.T) {
	refused, present := map[string]bool{}, map[string]bool{}
	if !eachFixture(t, programFixtures(t), func(t *testing.T, f programFixture) func() {
		ids := programPrompt(f.m)
		cache := f.m.NewCache(len(ids))
		_, _, _, _, err := f.m.ForwardSubCapture(ids[0], cache)
		if f.m.program().SubCaptureUncovered() {
			if err == nil || !strings.Contains(err.Error(), "do not cover") {
				t.Errorf("%s: ForwardSubCapture did not refuse (%v)", f.name, err)
			}
			return func() { present[f.name], refused[f.name] = true, true }
		}
		if err != nil {
			t.Errorf("%s: ForwardSubCapture refused a fixture gate S covers: %v", f.name, err)
		}
		// Every served fixture rebuilds at least one layer: the refusal is exactly where gate S cannot run.
		if checked, _, err := gateS(t, f.m, ids); err != nil || checked == 0 {
			t.Errorf("%s: served, but gate S rebuilt %d layers (%v)", f.name, checked, err)
		}
		return func() { present[f.name] = true }
	}) {
		return
	}
	// The four the owner's condition names; three are gitignored, so a box without them (CI) reports them NOT RUN. gemma4-moe-kv-tiny32 is
	// gemma4-moe-kv-tiny at CUDA's int4 widths (the windowed-KV expert-cache test's fixture): the same shape, refused for the same reason. gemma4-moe-tiny-k3 is the same MoE at top-3 routing.
	want := []string{"gemma4-emodel-tiny", "gemma4-moe-kv-tiny", "gemma4-moe-kv-tiny32", "gemma4-moe-tiny", "gemma4-moe-tiny-k3", "gemma4-moe-unified-tiny", "nanbeige-tiny", "qwen4-moe-tiny", "sensenova-loop-tiny"}
	wantPresent := 0
	for _, w := range want {
		switch {
		case !present[w]:
			t.Logf("%s NOT RUN: the fixture is not present (a skip is not a pass)", w)
		case !refused[w]:
			t.Errorf("%s is not refused: the owner's condition names it", w)
		default:
			wantPresent++
		}
	}
	if len(refused) != wantPresent {
		t.Errorf("refused %d fixtures, want exactly the %d present ones gate S could not run on: %v", len(refused), wantPresent, refused)
	}
}

// plantedGate runs gate on f with plant set, and clears the plant however the gate returns, a FailNow included.
func plantedGate(t *testing.T, f programFixture, plant seamPlant, gate func(*testing.T, programFixture, []int) error) error {
	f.m.seams.cpu.SeamPlant = plant
	defer func() { f.m.seams.cpu.SeamPlant = plantNone }()
	return gate(t, f, programPrompt(f.m))
}

// TestSeams_plantsGoRed: each planted defect turns its gate red on at least one fixture.
func TestSeams_plantsGoRed(t *testing.T) {
	fx := programFixtures(t)
	plants := []struct {
		name  string
		plant seamPlant
		gate  func(t *testing.T, f programFixture, ids []int) error
	}{
		{"H, the final norm skipped", plantHiddenNoNorm, func(t *testing.T, f programFixture, ids []int) error { return gateH(t, f.m, ids) }},
		{"C, the capture one operation early", plantCaptureEarly, func(t *testing.T, f programFixture, ids []int) error { return gateC(t, f.m, ids) }},
		{"S, the attention contribution before its post-norm", plantSubPrePostNorm, func(t *testing.T, f programFixture, ids []int) error {
			_, _, err := gateS(t, f.m, ids)
			return err
		}},
	}
	red := make([][]string, len(plants))
	ran := make([]int, len(plants))
	if !eachFixture(t, fx, func(t *testing.T, f programFixture) func() {
		ranHere, redHere := make([]bool, len(plants)), make([]bool, len(plants))
		for i, pl := range plants {
			if pl.plant == plantSubPrePostNorm && f.m.program().SubCaptureUncovered() {
				continue // refused, not run: its error is not the plant being seen
			}
			ranHere[i] = true
			redHere[i] = plantedGate(t, f, pl.plant, pl.gate) != nil
		}
		return func() {
			for i := range plants {
				if ranHere[i] {
					ran[i]++
				}
				if redHere[i] {
					red[i] = append(red[i], f.name)
				}
			}
		}
	}) {
		return
	}
	for i, pl := range plants {
		t.Logf("plant %q: red on %d of %d fixtures it runs on (%s)", pl.name, len(red[i]), ran[i], strings.Join(red[i], " "))
		if len(red[i]) == 0 {
			t.Errorf("plant %q turned no fixture red: its gate does not see the defect", pl.name)
		}
	}
}

// TestSeams_perModel: a CPU test seam belongs to the model it is set on. Serially, a counter armed on one copy of gemma2-tiny
// counts nothing while the other copy runs, then exactly its own forward's capped scores. In parallel, two copies with the f16
// rounding reference on and off each give their own serial logits, bit for bit.
func TestSeams_perModel(t *testing.T) {
	m := f1Load(t, filepath.Join("..", "testdata", "gemma2-tiny"))
	ids := []int{1, 2, 3, 4, 5, 6}
	run := func(t *testing.T, mm *Model) [][]float32 {
		c := mm.NewCache(len(ids))
		var out [][]float32
		for _, id := range ids {
			lg, err := mm.forward(id, c)
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, slices.Clone(lg))
		}
		return out
	}

	a, b := *m, *m
	st := &attnScoreStats{}
	a.seams.cpu.AttnScoreStats = st
	run(t, &b)
	if n := st.Total.Load(); n != 0 {
		t.Errorf("a counter armed on one copy counted %d scores from the other copy's forward", n)
	}
	run(t, &a)
	if st.Total.Load() == 0 {
		t.Fatal("the armed copy counted no capped score: the fixture does not reach the softcap")
	}

	refs := map[bool][][]float32{}
	for _, on := range []bool{false, true} {
		mm := *m
		mm.seams.cpu.KVRoundF16 = on
		refs[on] = run(t, &mm)
	}
	if f1Diff(refs[false], refs[true]) == 0 {
		t.Fatal("the f16 rounding does not change gemma2-tiny's logits: the parallel pair could not tell the seams apart")
	}
	for _, on := range []bool{false, true} {
		t.Run(fmt.Sprintf("KVRoundF16=%v", on), func(t *testing.T) {
			t.Parallel()
			mm := *m
			mm.seams.cpu.KVRoundF16 = on
			for range 4 {
				if d := f1Diff(run(t, &mm), refs[on]); d != 0 {
					t.Fatalf("%d logits differ from this seam's serial run: another model's seam reached this one", d)
				}
			}
		})
	}
}
