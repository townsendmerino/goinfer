//go:build darwin && goinfer_testhooks

package metal

import (
	"context"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/program"
	"github.com/townsendmerino/goinfer/internal/testassets"
)

// TestOlmo3ResidentSmokeMetal is the smoke gate for FeatPostOnlyNorm + FeatQKNormWhole: the model goes resident, no logit of a 24-token decode or of the batched prefill is NaN, and the prefill is batched.
//
// Deliberately NOT a resident-vs-CPU cosine floor: the seeded synthetic fixture (testdata/olmo3-tiny)
// cannot separate a real bug from quantization noise. The correctness gate is one level lower: TestQKNorm_wholeVector
// (qknorm_whole_test.go) compares the whole-vector qk_norm dispatch geometry against the production kernel with an exact
// per-component comparison. The post-only pre-norm skip (quant_vec instead of rmsnorm_quant) reuses a kernel ctx-before-o-proj
// already dispatches, so it rests on that coverage plus the admission and no-NaN checks here.
func TestOlmo3ResidentSmokeMetal(t *testing.T) {
	testOlmoFamilyResidentSmoke(t, "../../testdata/olmo3-tiny", "int8int8")
}

// TestOlmoHybridResidentParityMetal is OM-1: Olmo Hybrid's DeltaNet
// widens its write gate (NegEigval) and runs its output norm at an epsilon of its own (ONormEps). olmo_hybrid-tiny goes
// resident on Metal at int4, the one quant its build takes (TestOlmoHybridBuildDeclinesOtherQuants), and holds
// TestQwen35ResidentParityMetal's bar against the CPU at int4. With either setting dropped at the build, it falls outside the bar.
func TestOlmoHybridResidentParityMetal(t *testing.T) {
	const fx = "../../testdata/olmo_hybrid-tiny"
	if _, err := os.Stat(fx + "/model.safetensors"); err != nil {
		t.Skipf("no olmo_hybrid-tiny weights: %v", err)
	}
	t.Run("prompts take the sequential loop", func(t *testing.T) { // OM-2: so the as-built run covers them
		m, err := decoder.Load(fx, decoder.Options{Backend: "metal", Quant: "int4"})
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		decoder.SetKnobEnvForTest(t, m, "GOINFER_METAL_FAST_PREFILL_FLOOR", "0")
		if m.ResidentForwardForTest() == nil {
			t.Fatalf("not resident: %s", m.ResidentDecline())
		}
		if batched, why := m.PrefillPath(); batched {
			t.Errorf("olmo_hybrid-tiny's prefill is batched on Metal; OM-1 no longer covers its prompts (%s)", why)
		}
	})
	t.Run("as built", func(t *testing.T) { qwen35ResidentParityMetal(t, fx, "int4") })
	for _, plant := range []struct {
		name string
		on   *bool
	}{{"NegEigval dropped", &dnetNegEigvalOffForTest}, {"ONormEps dropped", &dnetONormEpsOffForTest}} {
		t.Run(plant.name, func(t *testing.T) {
			*plant.on = true
			defer func() { *plant.on = false }()
			p := deltaNetParityMetal(t, fx, "int4")
			t.Logf("planted (%s): worst %.6f, drift %.4f, replay %.9f", plant.name, p.worst, p.first-p.worst, p.replay)
			if !p.failsBar() {
				t.Errorf("with %s, olmo_hybrid-tiny still holds the bar: the gate does not see the setting", plant.name)
			}
		})
	}
}

// TestOlmoHybridBuildDeclinesOtherQuants: admission passes olmo_hybrid-tiny at f32 and int8int8 on Metal, as it does every Metal
// family at f32 and every Gated-DeltaNet family at int8int8 (the census's rows record admission, not the build), and the build
// refuses both, so the load runs on the CPU and no resident path exists at either quant for OM-1 to hold.
func TestOlmoHybridBuildDeclinesOtherQuants(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	for _, c := range []struct{ quant, why string }{{"f32", "weights loaded at f32"}, {"int8int8", "int4 only"}} {
		m, err := decoder.Load("../../testdata/olmo_hybrid-tiny", decoder.Options{Backend: "metal", Quant: c.quant})
		if err != nil {
			t.Fatalf("%s: %v", c.quant, err)
		}
		if m.ResidentForwardForTest() != nil {
			t.Errorf("%s: went resident on Metal (%s)", c.quant, m.DecodePath())
		}
		if !strings.Contains(m.DecodePath(), "running on cpu") || !strings.Contains(m.DecodePath(), c.why) {
			t.Errorf("%s: decode path %q does not run on the CPU naming %q", c.quant, m.DecodePath(), c.why)
		}
		t.Logf("%s: %s", c.quant, m.DecodePath())
		m.Close()
	}
}

// TestDeltaNetOpParams_layersMustAgree: the block holds one set of DeltaNet parameters, so a model whose DeltaNet layers disagree
// on one declines at the build, naming the layer. qwen35-tiny's program is rewritten on one DeltaNet layer, one parameter at a time.
func TestDeltaNetOpParams_layersMustAgree(t *testing.T) {
	m, err := decoder.Load("../../testdata/qwen35-tiny", decoder.Options{Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if _, err := deltaNetOpParams(m); err != nil {
		t.Fatalf("the unmodified model's layers disagree: %v", err)
	}
	last := func() *program.Op {
		var op *program.Op
		for _, ops := range m.Program().Layers {
			for i := range ops {
				if ops[i].Kind == program.OpDeltaNet {
					op = &ops[i]
				}
			}
		}
		return op
	}
	op := last()
	if op == nil {
		t.Fatal("no DeltaNet layer")
	}
	saved := op.Delta
	defer func() { op.Delta = saved }()
	for _, c := range []struct {
		name   string
		change func(p *program.DeltaNetOpParams)
	}{
		{"NegEigval", func(p *program.DeltaNetOpParams) { p.NegEigval = !p.NegEigval }},
		{"ONormEps", func(p *program.DeltaNetOpParams) { p.ONormEps = 1e-3 }},
	} {
		op.Delta = saved
		c.change(&op.Delta)
		if _, err := deltaNetOpParams(m); err == nil || !strings.Contains(err.Error(), "differ") {
			t.Errorf("%s disagreeing: %v, want the decline", c.name, err)
		}
		if r, err := buildResident(m, metalCtxPlan{}); err == nil {
			_ = r.Close()
			t.Errorf("%s disagreeing: the build went through", c.name)
		} else if !strings.Contains(err.Error(), "differ") {
			t.Errorf("%s disagreeing: the build declined for another reason: %v", c.name, err)
		}
	}
}

// TestDeltaNetPrefill_readsBothParameters: the batched prefill's mixer (encodePrefillDeltaMixer) binds the write gate's scale and
// the output norm's epsilon. Olmo Hybrid's prefill is not batched, so the check sets them on qwen35-tiny's resident: each changes
// the prefill's last logits from the as-built run, and from the other.
func TestDeltaNetPrefill_readsBothParameters(t *testing.T) {
	m, err := decoder.Load("../../testdata/qwen35-tiny", decoder.Options{Backend: "metal", Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	decoder.SetKnobEnvForTest(t, m, "GOINFER_METAL_FAST_PREFILL_FLOOR", "0")
	rf := m.ResidentForwardForTest()
	if rf == nil {
		t.Fatalf("not resident: %s", m.ResidentDecline())
	}
	if batched, why := m.PrefillPath(); !batched {
		t.Fatalf("qwen35-tiny's prefill is not batched: %s", why)
	}
	r := rf.(*metalResident).r
	pf := decoder.SubsystemsOf(rf).Prefill
	_, _, _, _, _, _, vocab := m.Dims()
	embs := make([][]float32, 40)
	for i := range embs {
		embs[i] = m.EmbedResidentForTest((i*37 + 11) % vocab)
	}
	run := func() []float32 {
		rf.Reset()
		lg, err := pf.PrefillLast(context.Background(), embs, 0)
		if err != nil {
			t.Fatal(err)
		}
		return slices.Clone(lg)
	}
	differ := func(a, b []float32) int {
		n := 0
		for i := range a {
			if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
				n++
			}
		}
		return n
	}
	base := run()
	if d := differ(base, run()); d != 0 {
		t.Fatalf("two as-built prefills differ in %d logits", d)
	}
	beta, eps := r.uDnBetaScale, r.uDnONormEps
	defer func() { r.uDnBetaScale, r.uDnONormEps = beta, eps }()
	r.uDnBetaScale = NewBufferFloats(r.d, []float32{2})
	betaRun := run()
	r.uDnBetaScale = beta
	r.uDnONormEps = NewBufferFloats(r.d, []float32{1})
	epsRun := run()
	t.Logf("logits differing from the as-built prefill of %d: betaScale 2 %d, a distinct epsilon %d", len(base), differ(base, betaRun), differ(base, epsRun))
	if differ(base, betaRun) == 0 {
		t.Error("with betaScale 2 the prefill's logits are unchanged: its gates do not read the scale")
	}
	if differ(base, epsRun) == 0 {
		t.Error("with a distinct epsilon the prefill's logits are unchanged: its gated norm does not read it")
	}
	if differ(betaRun, epsRun) == 0 {
		t.Error("the two settings give the same logits")
	}
}

func testOlmoFamilyResidentSmoke(t *testing.T, ckpt, quant string) {
	t.Helper()
	mRes, err := decoder.Load(ckpt, decoder.Options{Backend: "metal", Quant: quant})
	if err != nil {
		t.Fatalf("load metal: %v", err)
	}
	defer mRes.Close()

	feats := mRes.RequiredResidentFeatures()
	hasPostOnly, hasQKWhole := false, false
	for _, f := range feats {
		hasPostOnly = hasPostOnly || f == decoder.FeatPostOnlyNorm
		hasQKWhole = hasQKWhole || f == decoder.FeatQKNormWhole
	}
	if !hasPostOnly || !hasQKWhole {
		t.Fatalf("fixture requires %v — this gate is only meaningful if it exercises both "+
			"FeatPostOnlyNorm and FeatQKNormWhole; if the fixture changed, this test no longer "+
			"gates what it claims", feats)
	}
	t.Logf("required feats: %v, missing from prefill: %v", feats, mRes.MissingResidentFeatures(prefillFeatures))

	rf := mRes.ResidentForwardForTest()
	if rf == nil {
		t.Fatalf("%s did not go resident (BuildResident refused) — decode path %q; decline: %s",
			ckpt, mRes.DecodePath(), mRes.ResidentDecline())
	}
	t.Logf("resident decode path: %s", mRes.DecodePath())

	const ntok = 24
	_, _, _, _, _, _, vocab := mRes.Dims()
	rf.Reset()
	for i := range ntok {
		tok := (i*37 + 3) % vocab
		lr, err := rf.Forward(mRes.EmbedResidentForTest(tok), i)
		if err != nil {
			t.Fatalf("resident forward[%d]: %v", i, err)
		}
		for j, v := range lr {
			if v != v { // NaN check without importing math
				t.Fatalf("resident forward[%d]: logit[%d] is NaN", i, j)
			}
		}
	}

	// Prefill check: Olmo 3 admits batched prefill; Olmo Hybrid declines due to DeltaNet recurrence.
	mr, ok := rf.(*metalResident)
	if !ok {
		t.Fatalf("rf is not *metalResident")
	}
	batched, reason := mRes.PrefillPath()
	if mr.r.dnet != nil {
		if batched {
			t.Fatalf("Olmo Hybrid has recurrent DeltaNet state and must decline batched prefill, got %s", reason)
		}
		t.Logf("Olmo Hybrid properly declined batched prefill: %s", reason)
	} else {
		if !batched {
			t.Fatalf("Olmo 3 reported sequential prefill path (%q); expected batched prefill", reason)
		}
		t.Logf("Olmo 3 prefill path: %s", reason)

		decoder.SetKnobEnvForTest(t, mRes, "GOINFER_METAL_FAST_PREFILL_FLOOR", "0")
		pf := decoder.SubsystemsOf(rf).Prefill
		ok := pf.PrefillAvailable()
		if !ok {
			t.Fatalf("rf does not implement decoder.Prefiller")
		}
		rf.Reset()
		embs := make([][]float32, ntok)
		for i := range ntok {
			tok := (i*37 + 3) % vocab
			embs[i] = mRes.EmbedResidentForTest(tok)
		}
		preLogits, err := pf.PrefillLast(t.Context(), embs, 0)
		if err != nil {
			t.Fatalf("Olmo 3 PrefillLast error: %v", err)
		}
		for j, v := range preLogits {
			if v != v {
				t.Fatalf("Olmo 3 PrefillLast: logit[%d] is NaN", j)
			}
		}
		t.Logf("Olmo 3 batched prefill succeeded with %d tokens", ntok)
	}
}

// TestMuseGlimmerResidentParityMetal holds Muse Glimmer resident on Metal to the CPU at the same quant, token by token and
// through ForwardN, over four times its sliding window. It is the gate on the second epsilon (FeatPostNormEps): the
// post-attention and post-MLP norms run at post_norm_eps, and with rms_norm_eps planted there both paths must fall under the
// bar. It also holds the order of the logit scale and the softcap (transformLogits), which this family alone has both of.
// It runs on testassets.WriteMuseGlimmerScaled's copy of muse-glimmer-tiny, since on the committed fixture the sublayer
// outputs dwarf both epsilons. The CPU keeps an f32 KV cache, so the f32 cells are held tighter than the default f16 ones.
// The attention output gate keeps the family off the batched prefill, which is checked too.
func TestMuseGlimmerResidentParityMetal(t *testing.T) {
	const n, plantMargin = 16, 0.002
	fixture := t.TempDir()
	if err := testassets.WriteMuseGlimmerScaled(fixture, "../../decoder/testdata/muse-glimmer-tiny"); err != nil {
		t.Fatal(err) // the source fixture is committed
	}
	for _, tc := range []struct {
		quant, kv string
		bar       float64
	}{
		{"int4", "f32", 0.99999}, {"int8int8", "f32", 0.99999},
		{"int4", "f16", 0.997}, {"int8int8", "f16", 0.998},
	} {
		quant, bar := tc.quant, tc.bar
		t.Run(quant+"_kv"+tc.kv, func(t *testing.T) {
			cpu, err := decoder.Load(fixture, decoder.Options{Backend: "cpu", Quant: quant})
			if err != nil {
				t.Fatalf("load cpu: %v", err)
			}
			defer cpu.Close()
			m, err := decoder.Load(fixture, decoder.Options{Backend: "metal", Quant: quant, KVPrecision: tc.kv})
			if err != nil {
				t.Fatalf("load metal: %v", err)
			}
			defer m.Close()
			a, ok := m.ResidentForwardForTest().(*metalResident)
			if !ok || a == nil {
				t.Fatalf("not resident on metal: %s", m.ResidentDecline())
			}
			r := a.r
			if r.uPostEps == r.uEps || r.uPostEps.Floats()[0] != 1e-8 || m.NormEps() == 1e-8 {
				t.Fatalf("the resident holds no post-norm epsilon of its own (model norm %g, fixture post 1e-8)", m.NormEps())
			}
			if r.prefillOK {
				t.Error("prefillOK is true; the batched prefill has no attention output gate")
			}

			_, _, _, _, _, _, vocab := cpu.Dims()
			cache := cpu.NewCache(n)
			embs, want := make([][]float32, n), make([][]float32, n)
			for i := range n {
				tok := (i*29 + 5) % vocab
				lg, err := cpu.ForwardForTest(tok, cache)
				if err != nil {
					t.Fatalf("cpu forward[%d]: %v", i, err)
				}
				want[i] = slices.Clone(lg)
				embs[i] = m.EmbedResidentForTest(tok)
			}
			// worst is the worst cosine against the CPU, token by token and through ForwardN.
			worst := func() (step, batch float64) {
				step, batch = 1, 1
				a.Reset()
				for i := range n {
					got, err := a.Forward(embs[i], i)
					if err != nil {
						t.Fatalf("metal forward[%d]: %v", i, err)
					}
					step = math.Min(step, cosF(got, want[i]))
				}
				a.Reset()
				rows, err := a.ForwardN(embs, 0)
				if err != nil || len(rows) != n {
					t.Fatalf("metal ForwardN: %d rows, %v", len(rows), err)
				}
				for i := range rows {
					batch = math.Min(batch, cosF(rows[i], want[i]))
				}
				return step, batch
			}
			step, batch := worst()
			t.Logf("%s, %s KV: worst cosine against the CPU %.9f token by token, %.9f through ForwardN", quant, tc.kv, step, batch)
			if !(step >= bar && batch >= bar) {
				t.Errorf("outside the bar %g: %.9f token by token, %.9f through ForwardN", bar, step, batch)
			}

			saved := r.uPostEps
			r.uPostEps = r.uEps
			defer func() { r.uPostEps = saved }()
			step, batch = worst()
			t.Logf("planted rms_norm_eps on the post norms: %.6f token by token, %.6f through ForwardN", step, batch)
			if !(step < bar-plantMargin && batch < bar-plantMargin) {
				t.Errorf("the post norms at rms_norm_eps read %.6f and %.6f, not under the bar %g by %g: the test does not see it",
					step, batch, bar, plantMargin)
			}
		})
	}
}

// TestLagunaResident_tiny verifies Laguna's softplus attention output gate (head-wise / element-wise) and
// per-layer query-head count run resident on Metal at int4 and int8int8, matching CPU on single-token decode
// and ForwardN across both laguna-m1-tiny and laguna-xs2-tiny (varying HeadsPerLayer).
func TestLagunaResident_tiny(t *testing.T) {
	prompt := []int{1, 7, 13, 29, 41, 53, 67, 89}
	for _, fx := range []struct{ name, path string }{
		{"laguna-m1-tiny", "../../decoder/testdata/laguna-m1-tiny"},
		{"laguna-xs2-tiny", "../../decoder/testdata/laguna-xs2-tiny"},
	} {
		fixture := fx.path
		for _, quant := range []string{"int4", "int8int8"} {
			t.Run(fx.name+"/"+quant, func(t *testing.T) {
				cpu, err := decoder.Load(fixture, decoder.Options{Backend: "cpu", Quant: quant})
				if err != nil {
					t.Fatalf("load cpu: %v", err)
				}
				defer cpu.Close()
				m, err := decoder.Load(fixture, decoder.Options{Backend: "metal", Quant: quant, ResidentContext: 64})
				if err != nil {
					t.Fatalf("load metal: %v", err)
				}
				defer m.Close()
				a, ok := m.ResidentForwardForTest().(*metalResident)
				if !ok || a == nil {
					t.Fatalf("not resident on metal: %s", m.ResidentDecline())
				}
				cache := cpu.NewCache(len(prompt))
				embs, want := make([][]float32, len(prompt)), make([][]float32, len(prompt))
				for i, tok := range prompt {
					lg, err := cpu.ForwardForTest(tok, cache)
					if err != nil {
						t.Fatalf("cpu forward[%d]: %v", i, err)
					}
					want[i] = slices.Clone(lg)
					embs[i] = m.EmbedResidentForTest(tok)
				}
				a.Reset()
				worstStep := 1.0
				for i := range prompt {
					got, err := a.Forward(embs[i], i)
					if err != nil {
						t.Fatalf("metal forward[%d]: %v", i, err)
					}
					worstStep = math.Min(worstStep, cosF(got, want[i]))
					if argmaxF32(got) != argmaxF32(want[i]) {
						t.Fatalf("step %d: metal argmax=%d != cpu argmax=%d (cos=%.6f)", i, argmaxF32(got), argmaxF32(want[i]), cosF(got, want[i]))
					}
				}
				a.Reset()
				rows, err := a.ForwardN(embs, 0)
				if err != nil || len(rows) != len(prompt) {
					t.Fatalf("metal ForwardN: %d rows, %v", len(rows), err)
				}
				worstBatch := 1.0
				for i := range rows {
					worstBatch = math.Min(worstBatch, cosF(rows[i], want[i]))
				}
				if worstStep < 0.999 || worstBatch < 0.999 {
					t.Fatalf("laguna %s: worstStep=%.6f worstBatch=%.6f, want >= 0.999", quant, worstStep, worstBatch)
				}
				t.Logf("%s %s Metal resident PASS: worstStep=%.6f worstBatch=%.6f argmax=%d",
					fx.name, quant, worstStep, worstBatch, argmaxF32(rows[len(rows)-1]))
			})
		}
	}
}

// TestNanbeigeResident_tiny verifies Nanbeige's looped-layer stack + inter-loop FinalNorm (SublayerLoopNorm)
// runs resident on Metal at int4 and int8int8, matching CPU on single-token decode and batched prefill (PrefillLast).
func TestNanbeigeResident_tiny(t *testing.T) {
	const fixture = "../../decoder/testdata/nanbeige-tiny"
	prompt := []int{1, 7, 42, 100, 5, 19, 2, 13, 88, 3}
	for _, quant := range []string{"int4", "int8int8"} {
		t.Run(quant, func(t *testing.T) {
			cpu, err := decoder.Load(fixture, decoder.Options{Backend: "cpu", Quant: quant})
			if err != nil {
				t.Fatalf("load cpu: %v", err)
			}
			defer cpu.Close()
			m, err := decoder.Load(fixture, decoder.Options{Backend: "metal", Quant: quant, ResidentContext: 64})
			if err != nil {
				t.Fatalf("load metal: %v", err)
			}
			defer m.Close()
			a, ok := m.ResidentForwardForTest().(*metalResident)
			if !ok || a == nil {
				t.Fatalf("not resident on metal: %s", m.ResidentDecline())
			}
			if !a.r.layers[1].loopNorm || a.r.layers[0].loopNorm || a.r.layers[3].loopNorm {
				t.Fatalf("unexpected loopNorm flags: [%v %v %v %v]",
					a.r.layers[0].loopNorm, a.r.layers[1].loopNorm, a.r.layers[2].loopNorm, a.r.layers[3].loopNorm)
			}
			// Visits 2 and 3 run physical layers 0 and 1 again: the same weight buffers, each with a KV pool of its own.
			for v := 2; v < 4; v++ {
				first, again := &a.r.layers[v-2], &a.r.layers[v]
				if again.qkvW != first.qkvW || again.oW != first.oW || again.guW != first.guW || again.dW != first.dW ||
					again.preNorm != first.preNorm || again.qkvBias != first.qkvBias || again.invf != first.invf {
					t.Errorf("visit %d holds its own copy of layer %d's weights", v, v-2)
				}
				if a.r.kc[v] == a.r.kc[v-2] {
					t.Errorf("visits %d and %d share a KV pool", v-2, v)
				}
			}
			cache := cpu.NewCache(len(prompt))
			embs, want := make([][]float32, len(prompt)), make([][]float32, len(prompt))
			for i, tok := range prompt {
				lg, err := cpu.ForwardForTest(tok, cache)
				if err != nil {
					t.Fatalf("cpu forward[%d]: %v", i, err)
				}
				want[i] = slices.Clone(lg)
				embs[i] = m.EmbedResidentForTest(tok)
			}
			a.Reset()
			worstStep := 1.0
			for i := range prompt {
				got, err := a.Forward(embs[i], i)
				if err != nil {
					t.Fatalf("metal forward[%d]: %v", i, err)
				}
				worstStep = math.Min(worstStep, cosF(got, want[i]))
				if argmaxF32(got) != argmaxF32(want[i]) {
					t.Fatalf("step %d: metal argmax=%d != cpu argmax=%d (cos=%.6f)", i, argmaxF32(got), argmaxF32(want[i]), cosF(got, want[i]))
				}
			}
			a.Reset()
			lastN := a.r.PrefillLast(embs, 0)
			if lastN == nil {
				t.Fatalf("metal PrefillLast: %v", a.r.takeExecErr())
			}
			cosN := cosF(lastN, want[len(want)-1])
			if worstStep < 0.999 || cosN < 0.999 {
				t.Fatalf("nanbeige %s: worstStep=%.6f cosN=%.6f, want >= 0.999", quant, worstStep, cosN)
			}
			if argmaxF32(lastN) != argmaxF32(want[len(want)-1]) {
				t.Fatalf("PrefillLast argmax=%d != cpu argmax=%d (cos=%.6f)", argmaxF32(lastN), argmaxF32(want[len(want)-1]), cosN)
			}
			t.Logf("nanbeige-tiny %s Metal resident PASS: worstStep=%.6f prefillLast=%.6f argmax=%d", quant, worstStep, cosN, argmaxF32(lastN))
		})
	}
}

// TestBailingHybridResident_tiny verifies Ling 3.0 (bailing_hybrid: KDA linear layers +
// head-wise gated MLA layers + DeepSeekMoE FFN) runs resident on Metal at int4, matching
// CPU forward across a multi-token prompt with exact argmax and cosine >= 0.999.
func TestBailingHybridResident_tiny(t *testing.T) {
	const fixture = "../../testdata/bailing_hybrid-tiny"
	prompt := []int{1, 7, 13, 29, 41, 53, 67, 89, 101, 113}
	cpu, err := decoder.Load(fixture, decoder.Options{Backend: "cpu", Quant: "int4"})
	if err != nil {
		t.Fatalf("load cpu: %v", err)
	}
	defer cpu.Close()
	m, err := decoder.Load(fixture, decoder.Options{Backend: "metal", Quant: "int4", ResidentContext: 64})
	if err != nil {
		t.Fatalf("load metal: %v", err)
	}
	defer m.Close()
	a, ok := m.ResidentForwardForTest().(*metalResident)
	if !ok || a == nil {
		t.Fatalf("not resident on metal: %s", m.ResidentDecline())
	}
	cache := cpu.NewCache(len(prompt))
	embs, want := make([][]float32, len(prompt)), make([][]float32, len(prompt))
	for i, tok := range prompt {
		lg, err := cpu.ForwardForTest(tok, cache)
		if err != nil {
			t.Fatalf("cpu forward[%d]: %v", i, err)
		}
		want[i] = slices.Clone(lg)
		embs[i] = m.EmbedResidentForTest(tok)
	}
	a.Reset()
	worst := 1.0
	for i := range prompt {
		got, err := a.Forward(embs[i], i)
		if err != nil {
			t.Fatalf("metal forward[%d]: %v", i, err)
		}
		c := cosF(got, want[i])
		worst = math.Min(worst, c)
		if argmaxF32(got) != argmaxF32(want[i]) {
			t.Fatalf("step %d: metal argmax=%d != cpu argmax=%d (cos=%.6f)", i, argmaxF32(got), argmaxF32(want[i]), c)
		}
	}
	if worst < 0.999 {
		t.Fatalf("bailing_hybrid int4: worst cos=%.6f, want >= 0.999", worst)
	}
	t.Logf("bailing_hybrid-tiny int4 Metal resident PASS: worstStep=%.6f (%d/%d argmax-exact)", worst, len(prompt), len(prompt))
}
