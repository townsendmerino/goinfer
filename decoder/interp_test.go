package decoder

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/townsendmerino/goinfer/decoder/interp"
	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
)

func loadTinyDirectF32(t *testing.T, dir string) *Model {
	t.Helper()
	m, err := Load(dir, Options{DirectLoad: true, Quant: "f32"})
	if err != nil {
		t.Fatalf("Load(%s): %v", dir, err)
	}
	t.Cleanup(func() { _ = m.Close() })
	return m
}

type interpFixture struct {
	name      string
	load      func(t *testing.T) *Model
	wantMoE   bool
	wantPLE   bool
	wantScale bool
	softcap   bool
}

func interpFixtures() []interpFixture {
	return []interpFixture{
		{name: "llama", load: func(t *testing.T) *Model { return loadTinyDirectF32(t, "../testdata/llama-tiny") }},
		{name: "gemma2-sandwich", load: func(t *testing.T) *Model { return loadTinyDirectF32(t, "../testdata/gemma2-tiny") }, softcap: true},
		{name: "cohere-parallel", load: func(t *testing.T) *Model { return loadTinyDirectF32(t, "../testdata/cohere-tiny") }},
		{name: "granite-scaled", load: func(t *testing.T) *Model { return loadTinyDirectF32(t, "../testdata/granite-dense-tiny") }},
		{name: "mixtral-moe", load: func(t *testing.T) *Model { return loadTinyDirectF32(t, "../testdata/mixtral-tiny") }, wantMoE: true},
		{name: "qwen35-moe", load: func(t *testing.T) *Model { return loadTinyDirectF32(t, "testdata/qwen3_5_moe-tiny") }, wantMoE: true},
		{
			name: "gemma4-ple",
			load: func(t *testing.T) *Model {
				p := filepath.Join(t.TempDir(), "gemma4-e2b-ple.gguf")
				if err := os.WriteFile(p, tinyGemma4GGUF(g4Variant{name: "e2b-noshare", ple: true, layers: 4, ffnGlobal: 256}), 0o644); err != nil {
					t.Fatal(err)
				}
				m, err := Load(p, Options{Backend: "cpu", Quant: "f32"})
				if err != nil {
					t.Fatalf("Load gemma4-ple: %v", err)
				}
				t.Cleanup(func() { _ = m.Close() })
				return m
			},
			wantPLE:   true,
			wantScale: true,
			softcap:   true,
		},
		{name: "gemma4-moe", load: func(t *testing.T) *Model { return loadTinyDirectF32(t, "../testdata/gemma4-moe-kv-tiny") }, wantMoE: true, wantScale: true, softcap: true},
	}
}

func TestForwardTrace_bitIdenticalLogitsAndSublayerClosure(t *testing.T) {
	t.Parallel()
	spec := interp.TraceSpec{
		TopNeurons: 4,
		TopAttn:    3,
		Router:     true,
		Sublayers:  true,
	}

	for _, tc := range interpFixtures() {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			m := tc.load(t)
			ids := []int{1, 2, 3, 4}
			baseCache := m.NewCache(16)
			traceCache := m.NewCache(16)
			capCache := m.NewCache(16)

			nL := m.w.Arch.NumLayers
			allLayers := make([]int, nL)
			for l := range allLayers {
				allLayers[l] = l
			}

			var lastTrace interp.StepTrace
			for step, id := range ids {
				wantLogits, err := m.forward(id, baseCache)
				if err != nil {
					t.Fatalf("step %d forward: %v", step, err)
				}
				gotLogits, tr, err := m.ForwardTrace(id, traceCache, spec)
				if err != nil {
					t.Fatalf("step %d ForwardTrace: %v", step, err)
				}
				if tr.Pos != step || tr.TotalLayers != nL {
					t.Fatalf("step %d trace pos=%d total=%d, want %d/%d", step, tr.Pos, tr.TotalLayers, step, nL)
				}
				for i := range wantLogits {
					if math.Float32bits(gotLogits[i]) != math.Float32bits(wantLogits[i]) {
						t.Fatalf("step %d logit[%d] bits = %#x, want %#x",
							step, i, math.Float32bits(gotLogits[i]), math.Float32bits(wantLogits[i]))
					}
				}

				_, capHidden, err := m.ForwardCapture(id, capCache, allLayers)
				if err != nil {
					t.Fatalf("step %d ForwardCapture: %v", step, err)
				}
				for l := range nL {
					sub := tr.Sublayers[l]
					for i := range sub.Out {
						if math.Float32bits(sub.Out[i]) != math.Float32bits(capHidden[l][i]) {
							t.Fatalf("step %d layer %d Out[%d] does not match ForwardCapture", step, l, i)
						}
					}
					if l == 0 {
						continue
					}
					in := tr.Sublayers[l-1].Out
					for i := range sub.Out {
						sum := in[i]
						if len(sub.Attn) > i {
							sum += sub.Attn[i]
						}
						if len(sub.MLP) > i {
							sum += sub.MLP[i]
						}
						if len(sub.PLE) > i {
							sum += sub.PLE[i]
						}
						if sub.Scalar != 0 {
							sum *= sub.Scalar
						}
						if diff := math.Abs(float64(sum - sub.Out[i])); diff > 1e-4 {
							t.Fatalf("step %d layer %d dim %d sublayer closure diff = %g", step, l, i, diff)
						}
					}
				}
				lastTrace = tr
			}

			if tc.name == "qwen35-moe" {
				if lastTrace.AttnLayersCovered <= 0 || lastTrace.AttnLayersCovered >= lastTrace.TotalLayers {
					t.Errorf("hybrid qwen35-moe AttnLayersCovered = %d / %d, want partial coverage",
						lastTrace.AttnLayersCovered, lastTrace.TotalLayers)
				}
			} else if lastTrace.AttnLayersCovered != lastTrace.TotalLayers {
				t.Errorf("%s AttnLayersCovered = %d, want %d", tc.name, lastTrace.AttnLayersCovered, lastTrace.TotalLayers)
			}

			if len(lastTrace.Neurons) == 0 {
				t.Fatal("expected captured neuron spikes, got none")
			}
			if len(lastTrace.Attention) == 0 {
				t.Fatal("expected captured head attention, got none")
			}
			if tc.wantMoE && len(lastTrace.Router) == 0 {
				t.Fatal("expected MoE router decisions, got none")
			}
			if tc.wantPLE {
				anyPLE := false
				for _, sub := range lastTrace.Sublayers {
					if len(sub.PLE) > 0 {
						anyPLE = true
						break
					}
				}
				if !anyPLE {
					t.Fatal("expected PLE sublayer contributions on Gemma 4 E-model")
				}
			}
			if tc.wantScale {
				anyScalar := false
				for _, sub := range lastTrace.Sublayers {
					if sub.Scalar != 0 {
						anyScalar = true
						break
					}
				}
				if !anyScalar {
					t.Fatal("expected non-zero LayerScalar on Gemma 4 fixture")
				}
			}
		})
	}
}

func TestForwardTrace_groupedAttentionBitIdentical(t *testing.T) {
	t.Parallel()
	// Run past AttnGroupedMinKeys (128) on a GQA model so unarmed Forward takes grouped
	// attention while armed ForwardTrace takes per-head score readout, verifying bit-identity.
	m := loadTinyDirectF32(t, "../testdata/gemma2-tiny")
	n := cpuengine.AttnGroupedMinKeys + 8
	base := m.NewCache(n + 4)
	armed := m.NewCache(n + 4)
	vocab := m.Config().VocabSize
	for i := range n - 1 {
		tok := 1 + (i % (vocab - 2))
		if _, err := m.forward(tok, base); err != nil {
			t.Fatal(err)
		}
		if _, err := m.forward(tok, armed); err != nil {
			t.Fatal(err)
		}
	}
	want, err := m.forward(3, base)
	if err != nil {
		t.Fatal(err)
	}
	got, tr, err := m.ForwardTrace(3, armed, interp.TraceSpec{TopAttn: 4, TopNeurons: 2})
	if err != nil {
		t.Fatal(err)
	}
	if len(tr.Attention) == 0 {
		t.Fatal("expected attention capture above AttnGroupedMinKeys")
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("grouped-depth logit[%d] bits = %#x, want %#x", i, math.Float32bits(got[i]), math.Float32bits(want[i]))
		}
	}
}

func TestForwardTrace_zeroUnarmedRouterAllocsAndUncoveredDeclines(t *testing.T) {
	// AllocsPerRun cannot run concurrently with parallel subtests in the same Measurement window.
	m := loadTinyDirectF32(t, "../testdata/mixtral-tiny")
	c1 := m.NewCache(64)
	c2 := m.NewCache(64)
	e := m.cpuEngine()
	cc1, cc2 := m.cpuCache(c1), m.cpuCache(c2)
	// Warm scratch buffers once.
	if _, err := e.Forward(1, cc1); err != nil {
		t.Fatal(err)
	}
	if _, _, err := e.ForwardTrace(1, cc2, interp.TraceSpec{}); err != nil {
		t.Fatal(err)
	}
	aPlainEngine := testing.AllocsPerRun(10, func() {
		c1.TruncateTo(1)
		if _, err := e.Forward(2, cc1); err != nil {
			t.Fatal(err)
		}
	})
	aZeroEngine := testing.AllocsPerRun(10, func() {
		c2.TruncateTo(1)
		if _, _, err := e.ForwardTrace(2, cc2, interp.TraceSpec{}); err != nil {
			t.Fatal(err)
		}
	})
	if aZeroEngine > aPlainEngine {
		t.Errorf("unarmed Engine.ForwardTrace allocs = %g, Engine.Forward allocs = %g (want 0 extra)", aZeroEngine, aPlainEngine)
	}
	aPlainModel := testing.AllocsPerRun(10, func() {
		c1.TruncateTo(1)
		if _, _, err := m.ForwardCapture(2, c1, nil); err != nil {
			t.Fatal(err)
		}
	})
	aZeroModel := testing.AllocsPerRun(10, func() {
		c2.TruncateTo(1)
		if _, _, err := m.ForwardTrace(2, c2, interp.TraceSpec{}); err != nil {
			t.Fatal(err)
		}
	})
	if aZeroModel > aPlainModel {
		t.Errorf("unarmed Model.ForwardTrace allocs = %g, Model.ForwardCapture(nil) allocs = %g (want 0 extra)", aZeroModel, aPlainModel)
	}
	aArmedRouter := testing.AllocsPerRun(10, func() {
		c2.TruncateTo(1)
		if _, _, err := m.ForwardTrace(2, c2, interp.TraceSpec{Router: true}); err != nil {
			t.Fatal(err)
		}
	})
	if aArmedRouter <= aZeroModel {
		t.Errorf("armed Router ForwardTrace allocs = %g, unarmed = %g (expected router clones only when armed)", aArmedRouter, aZeroModel)
	}

	// Uncovered architectures must decline Sublayers cleanly with ErrSublayersUnsupported.
	for _, dir := range []string{"testdata/qwen4-moe-tiny", "testdata/sensenova-loop-tiny"} {
		um := loadTinyDirectF32(t, dir)
		uc := um.NewCache(8)
		_, _, err := um.ForwardTrace(1, uc, interp.TraceSpec{Sublayers: true})
		if !errors.Is(err, interp.ErrSublayersUnsupported) {
			t.Errorf("%s: Sublayers error = %v, want ErrSublayersUnsupported", dir, err)
		}
	}
}

func TestAttributeStep_exactLinearClosureAndHeadSum(t *testing.T) {
	t.Parallel()
	for _, tc := range interpFixtures() {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			m := tc.load(t)
			c := m.NewCache(16)
			for _, id := range []int{1, 2, 3} {
				if _, err := m.forward(id, c); err != nil {
					t.Fatal(err)
				}
			}
			logits, attr, _, err := m.AttributeStep(4, c, 5, 6, interp.AttributeOptions{
				TopAttn:        2,
				TopNeurons:     2,
				DecomposeHeads: true,
				IncludeLens:    true,
			})
			if err != nil {
				t.Fatalf("AttributeStep: %v", err)
			}
			if diff := math.Abs(float64(attr.ComponentSum - attr.PreSoftcapMargin)); diff > 1e-3 {
				t.Errorf("component sum %g != PreSoftcapMargin %g (diff %g)", attr.ComponentSum, attr.PreSoftcapMargin, diff)
			}
			if !tc.softcap {
				if diff := math.Abs(float64(attr.PreSoftcapMargin - attr.PostSoftcapMargin)); diff > 1e-3 {
					t.Errorf("unsoftcapped PreSoftcapMargin %g != PostSoftcapMargin %g", attr.PreSoftcapMargin, attr.PostSoftcapMargin)
				}
			}
			wantPost := logits[5] - logits[6]
			if math.Abs(float64(attr.PostSoftcapMargin-wantPost)) > 1e-5 {
				t.Errorf("PostSoftcapMargin = %g, want %g", attr.PostSoftcapMargin, wantPost)
			}
			if len(attr.Lens) != m.w.Arch.NumLayers {
				t.Fatalf("len(Lens) = %d, want %d", len(attr.Lens), m.w.Arch.NumLayers)
			}
			lastLens := attr.Lens[len(attr.Lens)-1]
			if diff := math.Abs(float64(lastLens.Margin - wantPost)); diff > 1e-3 {
				t.Errorf("final LogitLens margin = %g, want %g", lastLens.Margin, wantPost)
			}

			// Per-head deltas on each attention layer without OBias must sum to that layer's attn ComponentScore.
			headSumByLayer := map[int]float64{}
			headCountByLayer := map[int]int{}
			for _, hd := range attr.Heads {
				headSumByLayer[hd.Layer] += float64(hd.Delta)
				headCountByLayer[hd.Layer]++
			}
			for _, comp := range attr.Components {
				if comp.Kind != "attn" || headCountByLayer[comp.Layer] == 0 {
					continue
				}
				if len(m.w.Layers[comp.Layer].OBias) > 0 {
					continue
				}
				if diff := math.Abs(headSumByLayer[comp.Layer] - float64(comp.Delta)); diff > 1e-3 {
					t.Errorf("layer %d sum(heads)=%g != attn delta=%g (diff %g)",
						comp.Layer, headSumByLayer[comp.Layer], comp.Delta, diff)
				}
			}
		})
	}
}

func TestReplayCounterfactual_interventionsDeltaNetAndDonorImmutability(t *testing.T) {
	t.Parallel()
	for _, dir := range []string{"../testdata/mixtral-tiny", "testdata/qwen3_5_moe-tiny"} {
		m := loadTinyDirectF32(t, dir)
		donor := m.NewCache(16)
		ref := m.NewCache(16)
		for _, id := range []int{1, 2, 3} {
			if _, err := m.forward(id, donor); err != nil {
				t.Fatal(err)
			}
			if _, err := m.forward(id, ref); err != nil {
				t.Fatal(err)
			}
		}

		// 1. Empty AblationSpec must be bit-identical to advancing ref.
		cfPlain, baseTr, err := m.ReplayCounterfactual(4, donor, interp.AblationSpec{}, interp.TraceSpec{Router: true, TopAttn: 3})
		if err != nil {
			t.Fatalf("%s empty counterfactual: %v", dir, err)
		}
		// 2. Span knockout over prefix [0, 2) and total knockout [0, 99) (must produce finite non-NaN logits).
		cfSpan, _, err := m.ReplayCounterfactual(4, donor, interp.AblationSpec{MaskKeySpans: [][2]int{{0, 2}}}, interp.TraceSpec{})
		if err != nil {
			t.Fatalf("%s span-knockout counterfactual: %v", dir, err)
		}
		cfAllMasked, _, err := m.ReplayCounterfactual(4, donor, interp.AblationSpec{MaskKeySpans: [][2]int{{0, 99}}}, interp.TraceSpec{})
		if err != nil {
			t.Fatalf("%s full-mask counterfactual: %v", dir, err)
		}
		for i, v := range cfAllMasked {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("%s full-mask logit[%d] = %g (want finite)", dir, i, v)
			}
		}

		// 3. Suppress the top chosen expert on the first MoE layer and verify router picks another expert.
		if len(baseTr.Router) > 0 {
			rd0 := baseTr.Router[0]
			suppressed := rd0.Experts[0]
			_, supTr, err := m.ReplayCounterfactual(4, donor, interp.AblationSpec{
				SuppressExperts: [][2]int{{rd0.Layer, suppressed}},
			}, interp.TraceSpec{Router: true})
			if err != nil {
				t.Fatalf("%s expert-suppression counterfactual: %v", dir, err)
			}
			for _, e := range supTr.Router[0].Experts {
				if e == suppressed {
					t.Errorf("%s suppressed expert %d still selected: %v", dir, suppressed, supTr.Router[0].Experts)
				}
			}
		}

		// 4. Head zeroing & neuron clamping execute cleanly and alter output.
		cfHead, _, err := m.ReplayCounterfactual(4, donor, interp.AblationSpec{
			ZeroHeads:    [][2]int{{0, 0}, {1, 0}, {2, 0}, {3, 0}},
			ClampNeurons: []interp.NeuronClamp{{Layer: 0, Expert: interp.ExpertDense, Index: 0, Value: 0}},
		}, interp.TraceSpec{})
		if err != nil {
			t.Fatalf("%s head-zero counterfactual: %v", dir, err)
		}
		sameSpan, sameHead := true, true
		for i := range cfPlain {
			if cfSpan[i] != cfPlain[i] {
				sameSpan = false
			}
			if cfHead[i] != cfPlain[i] {
				sameHead = false
			}
		}
		if sameSpan {
			t.Errorf("%s MaskKeySpans[0,2) had zero effect on logits", dir)
		}
		if sameHead {
			t.Errorf("%s ZeroHeads had zero effect on logits", dir)
		}

		// 5. Donor cache must remain completely unmutated after all 4 counterfactual forks!
		if donor.Pos() != 3 {
			t.Fatalf("%s donor.Pos() = %d, want 3", dir, donor.Pos())
		}
		wantNext, err := m.forward(4, ref)
		if err != nil {
			t.Fatal(err)
		}
		gotDonorNext, err := m.forward(4, donor)
		if err != nil {
			t.Fatal(err)
		}
		for i := range wantNext {
			if math.Float32bits(cfPlain[i]) != math.Float32bits(wantNext[i]) {
				t.Fatalf("%s empty counterfactual logit[%d] differed from reference", dir, i)
			}
			if math.Float32bits(gotDonorNext[i]) != math.Float32bits(wantNext[i]) {
				t.Fatalf("%s donor cache was mutated at logit[%d]", dir, i)
			}
		}
	}

	// Non-clonable short-conv cache (LFM2) must decline with ErrCounterfactualUnsupported.
	lfm := loadTinyDirectF32(t, "../testdata/lfm2-tiny")
	lc := lfm.NewCache(8)
	if _, err := lfm.forward(1, lc); err != nil {
		t.Fatal(err)
	}
	if _, _, err := lfm.ReplayCounterfactual(2, lc, interp.AblationSpec{}, interp.TraceSpec{}); !errors.Is(err, interp.ErrCounterfactualUnsupported) {
		t.Errorf("lfm2 counterfactual err = %v, want ErrCounterfactualUnsupported", err)
	}
}

func TestPromptLogitLens_matchesFinalLogits(t *testing.T) {
	t.Parallel()
	for _, dir := range []string{"../testdata/gemma2-tiny", "../testdata/granite-dense-tiny"} {
		m := loadTinyDirectF32(t, dir)
		prompt := []int{1, 2, 3, 4}
		nL := m.w.Arch.NumLayers
		pts, err := m.PromptLogitLens(context.Background(), prompt, []int{0, nL - 1}, []int{2, 5, 7}, 5, 7)
		if err != nil {
			t.Fatalf("%s PromptLogitLens: %v", dir, err)
		}
		if len(pts) != 2 || pts[1].Layer != nL-1 {
			t.Fatalf("%s unexpected lens points: %+v", dir, pts)
		}
		c := m.NewCache(8)
		var lg []float32
		for _, id := range prompt {
			lg, err = m.forward(id, c)
			if err != nil {
				t.Fatal(err)
			}
		}
		for _, cand := range []int{2, 5, 7} {
			if diff := math.Abs(float64(pts[1].Logits[cand] - lg[cand])); diff > 1e-4 {
				t.Errorf("%s cand %d final lens logit = %g, want %g", dir, cand, pts[1].Logits[cand], lg[cand])
			}
		}
	}
}

func TestForwardTrace_layerFilterAndConcurrentRace(t *testing.T) {
	t.Parallel()
	m := loadTinyDirectF32(t, "../testdata/mixtral-tiny")
	c := m.NewCache(8)
	if _, _, err := m.ForwardTrace(1, c, interp.TraceSpec{TopNeurons: 2, Layers: []int{99}}); err == nil {
		t.Fatal("out-of-range layer index should return an error")
	}
	_, tr, err := m.ForwardTrace(1, c, interp.TraceSpec{
		TopNeurons: 2,
		TopAttn:    1,
		Router:     true,
		Layers:     []int{0},
	})
	if err != nil {
		t.Fatalf("ForwardTrace layer 0: %v", err)
	}
	for _, ln := range tr.Neurons {
		if ln.Layer != 0 {
			t.Errorf("neuron captured at layer %d, want only layer 0", ln.Layer)
		}
	}
	for _, rd := range tr.Router {
		if rd.Layer != 0 {
			t.Errorf("router captured at layer %d, want only layer 0", rd.Layer)
		}
	}

	refCache := m.NewCache(8)
	wantLogits, err := m.forward(2, refCache)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for worker := range 4 {
		armed := worker%2 == 0
		wg.Go(func() {
			for range 10 {
				wc := m.NewCache(8)
				var lg []float32
				var ferr error
				if armed {
					lg, _, ferr = m.ForwardTrace(2, wc, interp.TraceSpec{
						TopNeurons: 3,
						TopAttn:    2,
						Router:     true,
						Sublayers:  true,
					})
				} else {
					lg, ferr = m.forward(2, wc)
				}
				if ferr != nil {
					t.Errorf("forward error: %v", ferr)
					return
				}
				for i := range wantLogits {
					if math.Float32bits(lg[i]) != math.Float32bits(wantLogits[i]) {
						t.Errorf("concurrent logit[%d] mismatch", i)
						return
					}
				}
			}
		})
	}
	wg.Wait()
}

func TestPromptSalienceAndResiduals_denseAndHybridDeltaNet(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		dir       string
		wantSubLT bool
	}{
		{"../testdata/mixtral-tiny", false},
		{"testdata/qwen3_5_moe-tiny", true},
	} {
		m := loadTinyDirectF32(t, tc.dir)
		fullAttn, total := AttnLayerCounts(m)
		if total <= 0 || fullAttn <= 0 || fullAttn > total {
			t.Fatalf("%s AttnLayerCounts = (%d, %d)", tc.dir, fullAttn, total)
		}
		if tc.wantSubLT && fullAttn >= total {
			t.Fatalf("%s hybrid DeltaNet expected fullAttn < total, got %d/%d", tc.dir, fullAttn, total)
		}
		prompt := []int{1, 2, 3, 4, 5}
		sal, res, sampled, tot, err := PromptSalienceAndResiduals(context.Background(), m, prompt, 4, []int{0, total - 1})
		if err != nil {
			t.Fatalf("%s PromptSalienceAndResiduals: %v", tc.dir, err)
		}
		if tot != fullAttn || sampled <= 0 || sampled > fullAttn {
			t.Fatalf("%s sampled=%d tot=%d want <=%d", tc.dir, sampled, tot, fullAttn)
		}
		if len(sal) != len(prompt) || len(res) != 2 {
			t.Fatalf("%s len(sal)=%d len(res)=%d", tc.dir, len(sal), len(res))
		}
		var sum float64
		for _, v := range sal {
			if v < 0 || math.IsNaN(float64(v)) {
				t.Fatalf("%s invalid salience weight %v", tc.dir, v)
			}
			sum += float64(v)
		}
		if math.Abs(sum-1.0) > 1e-4 {
			t.Fatalf("%s salience sum = %v, want 1.0", tc.dir, sum)
		}
	}
}
