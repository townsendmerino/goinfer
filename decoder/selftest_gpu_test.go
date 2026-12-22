package decoder

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

func TestCompareLogits_judgment(t *testing.T) {
	want := []float32{1, -2, 3, 0.5, -0.25}
	if cos, rel := compareLogits(want, want); cos < 0.9999999 || rel != 0 {
		t.Errorf("identical vectors: cosine %v, relative L2 %v", cos, rel)
	}
	// A uniform scale is invisible to the cosine; the relative L2 is the half that sees it, so a missing logit scale cannot pass on the cosine alone.
	scaled := make([]float32, len(want))
	for i, v := range want {
		scaled[i] = 2 * v
	}
	cos, rel := compareLogits(scaled, want)
	if cos < probeCosineFloor || rel <= probeRelL2Ceil {
		t.Errorf("a 2x scale: cosine %v (should pass), relative L2 %v (should exceed %v)", cos, rel, probeRelL2Ceil)
	}
	// An all-zero row has no direction; it must read as a defect, not as a match.
	if cos, rel := compareLogits(make([]float32, len(want)), want); cos >= probeCosineFloor || !math.IsInf(rel, 1) {
		t.Errorf("all-zero logits: cosine %v, relative L2 %v; want a failing pair", cos, rel)
	}
	if cos, _ := compareLogits(want[:3], want); cos >= probeCosineFloor {
		t.Errorf("length mismatch passed (cosine %v)", cos)
	}
	if !nonFinite([]float32{1, float32(math.NaN())}) || !nonFinite([]float32{float32(math.Inf(-1))}) || nonFinite(want) {
		t.Error("nonFinite misjudges NaN, Inf or a finite row")
	}
}

// The embedded fixtures are copies of testdata/ ones; the copy exists only so a released binary can carry them, and must not drift from the originals the parity gates use.
// llama-fastprefill-tiny has no testdata original: TestSelfTestFastPrefillFixture_matchesItsWriter pins it.
func TestSelfTestFixtures_matchTestdataAndFitTheirWindow(t *testing.T) {
	for _, fx := range selfTestFixtures { // the q4k fixture has no testdata original: TestSelfTestQ4KFixture_matchesItsWriter pins it
		written := fx.name == "llama-fastprefill-tiny"
		ents, err := selfTestFS.ReadDir("selftestdata/" + fx.name)
		if err != nil || len(ents) == 0 {
			t.Fatalf("%s: no embedded files (%v)", fx.name, err)
		}
		hasWeights := false
		for _, e := range ents {
			emb, err := selfTestFS.ReadFile("selftestdata/" + fx.name + "/" + e.Name())
			if err != nil {
				t.Fatal(err)
			}
			if !written {
				orig, err := os.ReadFile(filepath.Join("..", "testdata", fx.name, e.Name()))
				if err != nil {
					t.Skipf("no testdata original for %s/%s: %v", fx.name, e.Name(), err)
				}
				if !bytes.Equal(emb, orig) {
					t.Errorf("%s/%s drifted from testdata/%s/%s; re-copy it", fx.name, e.Name(), fx.name, e.Name())
				}
			}
			if e.Name() == "model.safetensors" || written && e.Name() == "model.safetensors.fixture" {
				hasWeights = true
			}
			if e.Name() == "config.json" {
				var c map[string]any
				if err := json.Unmarshal(emb, &c); err != nil {
					t.Fatal(err)
				}
				if tc, ok := c["text_config"].(map[string]any); ok {
					c = tc
				}
				win, _ := c["max_position_embeddings"].(float64)
				if win > 0 && float64(fx.positions) > win {
					t.Errorf("%s: probes %d positions past its %v-position window; the resident refuses a position beyond its cap", fx.name, fx.positions, win)
				}
			}
		}
		if !hasWeights {
			t.Errorf("%s: no model.safetensors embedded (a .gitignore rule dropped it?)", fx.name)
		}
	}
}

// The calling convention under test is withResidency's: the probe is reached from a real Load, runs once per backend and quant before the model's own build, and a decline skips that
// build. A resident that answers with a one-hot row (fakeResident) cannot agree with the CPU's logits on any
// fixture.
func TestGPUProbe_declinesAWrongResidentThroughLoad(t *testing.T) {
	t.Cleanup(resetSelfTestCaches)
	var warns []string
	var mu sync.Mutex
	prevWarn := selfTestWarn
	selfTestWarn = func(m string) { mu.Lock(); warns = append(warns, m); mu.Unlock() }
	t.Cleanup(func() { selfTestWarn = prevWarn })
	resetSelfTestCaches()

	var builds atomic.Int64
	const name = "fake-probe-gpu"
	probeMeasured[name] = true
	t.Cleanup(func() { delete(probeMeasured, name) })
	RegisterBackend(name, func() (Backend, error) {
		cpu, err := NewBackend("cpu")
		if err != nil {
			return nil, err
		}
		be := &fakeNamedResidency{name: name}
		be.Backend = cpu
		return &countingBuild{fakeNamedResidency: be, n: &builds}, nil
	})

	m, err := Load(tinyFixture(t), Options{Backend: name, Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if m.resident != nil {
		t.Fatal("a resident whose logits disagree with the CPU's everywhere stayed attached")
	}
	if d := m.ResidentDecline(); !strings.Contains(d, "startup self-test declined") {
		t.Errorf("decline reason %q does not name the self-test", d)
	}
	if got := int64(len(selfTestFixtures)); builds.Load() != got {
		t.Errorf("%d resident builds on first load; want one per fixture (%d) and none for the model the probe declined", builds.Load(), got)
	}
	var rec *SelfTestResult
	for _, r := range SelfTestResults() {
		if r.Backend == name {
			r := r
			rec = &r
		}
	}
	if rec == nil || rec.Status != SelfTestDeclined {
		t.Fatalf("recorded result %+v; want a declined one for %s", rec, name)
	}
	mu.Lock()
	nw := len(warns)
	mu.Unlock()
	if nw == 0 {
		t.Error("no WARN line for a declined backend")
	}

	// Cached: a second model on the same backend and quant is declined from the cache, building nothing.
	before := builds.Load()
	m2, err := Load(tinyFixture(t), Options{Backend: name, Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m2.Close()
	if builds.Load()-before != 0 || m2.resident != nil || !strings.Contains(m2.ResidentDecline(), "startup self-test declined") {
		t.Errorf("second load: %d builds (want 0: no re-probe, no build), resident attached = %v, decline %q", builds.Load()-before, m2.resident != nil, m2.ResidentDecline())
	}

	// -no-selftest: nothing is checked, so the (wrong) resident stays, which is exactly what the flag trades away.
	t.Cleanup(func() { selfTestSkipped.Store(false) })
	SkipSelfTests()
	m3, err := Load(tinyFixture(t), Options{Backend: name, Quant: "int8"})
	if err != nil {
		t.Fatal(err)
	}
	defer m3.Close()
	if m3.resident == nil {
		t.Error("with self-tests skipped the resident was still dropped")
	}
}

// TestGPUProbe_runsBeforeTheBuild is H6C-S1 and H6C-S3: on a first load
// the probe's fixture builds all come before the model's own, a probe that does not decline keeps the model's resident, a second load builds the
// model once and no fixture, and with self-tests skipped no fixture is built. The fixtures decline to go resident here, so the probe reads
// skipped, not declined, and the order is all that is under test.
func TestGPUProbe_runsBeforeTheBuild(t *testing.T) {
	t.Cleanup(resetSelfTestCaches)
	resetSelfTestCaches()
	const name = "fake-order-gpu"
	probeMeasured[name] = true
	t.Cleanup(func() { delete(probeMeasured, name) })
	var mu sync.Mutex
	var seq []bool // true: a fixture's build; false: a model's own
	RegisterBackend(name, func() (Backend, error) {
		cpu, err := NewBackend("cpu")
		if err != nil {
			return nil, err
		}
		be := &fakeNamedResidency{name: name}
		be.Backend = cpu
		return &orderedBuild{fakeNamedResidency: be, seq: &seq, mu: &mu}, nil
	})
	load := func(q string) *Model {
		t.Helper()
		m, err := Load(tinyFixture(t), Options{Backend: name, Quant: q})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = m.Close() })
		return m
	}
	m := load("int4")
	mu.Lock()
	first := slices.Clone(seq)
	mu.Unlock()
	if len(first) != len(selfTestFixtures)+1 || first[len(first)-1] {
		t.Fatalf("first load built %v (true: a fixture); want %d fixtures, then the model", first, len(selfTestFixtures))
	}
	for i, fx := range first[:len(first)-1] {
		if !fx {
			t.Errorf("build %d of the first load was a model's, before the probe finished: %v", i, first)
		}
	}
	if m.resident == nil {
		t.Errorf("a probe that did not decline dropped the resident: %s", m.ResidentDecline())
	}
	m2 := load("int4")
	mu.Lock()
	second := slices.Clone(seq[len(first):])
	mu.Unlock()
	if len(second) != 1 || second[0] || m2.resident == nil {
		t.Errorf("second load built %v (want one model build, no fixture), resident attached %v", second, m2.resident != nil)
	}
	t.Cleanup(func() { selfTestSkipped.Store(false) })
	SkipSelfTests()
	m3 := load("int8")
	mu.Lock()
	third := slices.Clone(seq[len(first)+len(second):])
	mu.Unlock()
	if len(third) != 1 || third[0] || m3.resident == nil {
		t.Errorf("with self-tests skipped the load built %v (want one model build, no fixture), resident attached %v", third, m3.resident != nil)
	}
}

// A fixture declining during the startup self-test is ordinary (for example a Gated-DeltaNet fixture during an int8int8 Metal
// probe) and is recorded in SelfTestResult.Note; it must not warn on stderr as if the caller's own model had declined. When
// the caller's own model declines BuildResident, that warning must still fire.
func TestGPUProbe_fixtureDeclinesAreSilentWhileModelDeclineWarns(t *testing.T) {
	t.Cleanup(resetSelfTestCaches)
	resetSelfTestCaches()

	var mu sync.Mutex
	var warns []string
	SetLogger(slog.New(&warnCaptureHandler{mu: &mu, msgs: &warns}))
	t.Cleanup(func() { SetLogger(nil) })

	const name = "fake-quiet-probe-gpu"
	probeMeasured[name] = true
	t.Cleanup(func() { delete(probeMeasured, name) })

	var declineCaller atomic.Bool
	var seq []bool
	RegisterBackend(name, func() (Backend, error) {
		cpu, err := NewBackend("cpu")
		if err != nil {
			return nil, err
		}
		be := &fakeNamedResidency{name: name}
		be.Backend = cpu
		return &selectiveDeclineBuild{
			orderedBuild:  &orderedBuild{fakeNamedResidency: be, seq: &seq, mu: &mu},
			declineCaller: &declineCaller,
		}, nil
	})

	m1, err := Load(tinyFixture(t), Options{Backend: name, Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m1.Close()
	if m1.resident == nil {
		t.Fatalf("caller model did not go resident: %s", m1.ResidentDecline())
	}
	mu.Lock()
	probeWarns := slices.Clone(warns)
	mu.Unlock()
	for _, w := range probeWarns {
		if strings.Contains(w, "BuildResident declined") {
			t.Errorf("self-test fixture decline leaked a BuildResident warning: %q", w)
		}
	}
	selfTestMu.Lock()
	rec := selfTestResults[name+"/int4"]
	selfTestMu.Unlock()
	if !strings.Contains(rec.Note, "did not go resident on "+name) {
		t.Errorf("self-test record lost the fixture decline note: %+v", rec)
	}

	// Now decline the caller's own model (probe is cached; even uncached, noSelfTest is false on the caller's Load).
	declineCaller.Store(true)
	m2, err := Load(tinyFixture(t), Options{Backend: name, Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m2.Close()
	if m2.resident != nil {
		t.Fatal("caller model stayed resident when BuildResident declined")
	}
	mu.Lock()
	afterWarns := slices.Clone(warns[len(probeWarns):])
	mu.Unlock()
	hasDeclineWarn := false
	for _, w := range afterWarns {
		if strings.Contains(w, "BuildResident declined") && strings.Contains(w, "caller decline") {
			hasDeclineWarn = true
		}
	}
	if !hasDeclineWarn {
		t.Errorf("caller model decline did not emit BuildResident warning; got %v", afterWarns)
	}
}

type warnCaptureHandler struct {
	mu   *sync.Mutex
	msgs *[]string
}

func (h *warnCaptureHandler) Enabled(_ context.Context, l slog.Level) bool {
	return l >= slog.LevelWarn
}
func (h *warnCaptureHandler) Handle(_ context.Context, r slog.Record) error {
	h.mu.Lock()
	*h.msgs = append(*h.msgs, r.Message)
	h.mu.Unlock()
	return nil
}
func (h *warnCaptureHandler) WithAttrs([]slog.Attr) slog.Handler { return h }
func (h *warnCaptureHandler) WithGroup(string) slog.Handler      { return h }

type selectiveDeclineBuild struct {
	*orderedBuild
	declineCaller *atomic.Bool
}

func (s *selectiveDeclineBuild) BuildResident(m *Model) (ResidentForward, bool, error) {
	if m.opts.noSelfTest {
		return nil, false, errors.New("fixture precision unsupported")
	}
	if s.declineCaller.Load() {
		return nil, false, errors.New("caller decline")
	}
	return s.orderedBuild.BuildResident(m)
}

// orderedBuild records each build in order (true for a self-test fixture's) and declines the fixtures, so the probe reads skipped.
type orderedBuild struct {
	*fakeNamedResidency
	seq *[]bool
	mu  *sync.Mutex
}

func (o *orderedBuild) BuildResident(m *Model) (ResidentForward, bool, error) {
	o.mu.Lock()
	*o.seq = append(*o.seq, m.opts.noSelfTest)
	o.mu.Unlock()
	if m.opts.noSelfTest {
		return nil, false, nil
	}
	return o.fakeNamedResidency.BuildResident(m)
}

type countingBuild struct {
	*fakeNamedResidency
	n *atomic.Int64
}

func (c *countingBuild) BuildResident(m *Model) (ResidentForward, bool, error) {
	c.n.Add(1)
	return c.fakeNamedResidency.BuildResident(m)
}

// With no resident on the backend (a CPU-only binary, or a name that is not compiled in) nothing was checked, and the result must SAY so rather than read as a pass.
func TestGPUProbe_aBackendWithNoResidentIsSkippedNotPassed(t *testing.T) {
	r := probeBackend("not-compiled-in", "int4")
	if r.Status != SelfTestSkipped || r.Note == "" {
		t.Errorf("status %s, note %q; want skipped with the reasons", r.Status, r.Note)
	}
	for _, fx := range selfTestFixtures {
		if !strings.Contains(r.Note, fx.name) {
			t.Errorf("note does not name fixture %s: %q", fx.name, r.Note)
		}
	}
}

// A backend whose margins nobody measured is not probed at all: a wrong resident stays attached and nothing is recorded, rather than the probe judging it against bars it was never seen to clear.
func TestGPUProbe_anUnmeasuredBackendIsNotProbed(t *testing.T) {
	t.Cleanup(resetSelfTestCaches)
	resetSelfTestCaches()
	var builds atomic.Int64
	const name = "fake-unmeasured-gpu"
	RegisterBackend(name, func() (Backend, error) {
		cpu, err := NewBackend("cpu")
		if err != nil {
			return nil, err
		}
		be := &fakeNamedResidency{name: name}
		be.Backend = cpu
		return &countingBuild{fakeNamedResidency: be, n: &builds}, nil
	})
	m, err := Load(tinyFixture(t), Options{Backend: name, Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if m.resident == nil || builds.Load() != 1 {
		t.Errorf("resident attached = %v, %d builds; want the one resident kept and no probe builds", m.resident != nil, builds.Load())
	}
	for _, r := range SelfTestResults() {
		if r.Backend == name {
			t.Errorf("a result was recorded for an unmeasured backend: %s", r.Summary())
		}
	}
	// The report path says so instead of staying silent.
	if r := probeStandalone(name); r.Status != SelfTestSkipped || !strings.Contains(r.Note, "no self-test for this backend yet") {
		t.Errorf("standalone probe of an unmeasured backend: %s", r.Summary())
	}
}

// A backend that names itself "webgpu:vulkan" is probed under its registry name, and one that declares itself ineligible (a software adapter) is skipped with its reason, keeps its resident, and is never recorded as a pass.
type ineligibleBackend struct {
	*fakeNamedResidency
	why string
}

func (b *ineligibleBackend) SelfTestEligible() (bool, string) { return false, b.why }

func TestGPUProbe_normalizesTheBackendNameAndHonoursIneligibility(t *testing.T) {
	t.Cleanup(resetSelfTestCaches)
	resetSelfTestCaches()
	if got := probeBackendName(&fakeNamedResidency{name: "webgpu:vulkan"}); got != "webgpu" {
		t.Errorf("probeBackendName(webgpu:vulkan) = %q, want webgpu", got)
	}
	const reg = "fake-soft-gpu"
	probeMeasured[reg] = true
	t.Cleanup(func() { delete(probeMeasured, reg) })
	RegisterBackend(reg, func() (Backend, error) {
		cpu, err := NewBackend("cpu")
		if err != nil {
			return nil, err
		}
		be := &fakeNamedResidency{name: reg + ":software"}
		be.Backend = cpu
		return &ineligibleBackend{fakeNamedResidency: be, why: "software adapter: test"}, nil
	})
	m, err := Load(tinyFixture(t), Options{Backend: reg, Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if m.resident == nil {
		t.Error("an ineligible backend's resident was dropped; it should be left alone, unprobed")
	}
	var rec *SelfTestResult
	for _, r := range SelfTestResults() {
		if r.Backend == reg {
			r := r
			rec = &r
		}
	}
	if rec == nil || rec.Status != SelfTestSkipped || !strings.Contains(rec.Note, "software adapter") {
		t.Errorf("recorded %+v; want skipped with the adapter reason", rec)
	}
	if r := probeStandalone(reg); r.Status != SelfTestSkipped || !strings.Contains(r.Note, "software adapter") {
		t.Errorf("standalone probe of an ineligible backend: %s", r.Summary())
	}
}

// A resident that computes another precision than the load quant is not judged at the load quant (H2 on Metal: Metal
// re-quantizes int8int8 DeltaNet and MoE models to int4). Through Load, a fake GPU whose resident reports int4 for an
// int8int8 load is skipped fixture by fixture, recorded as skipped, not passed, and keeps its resident; the control, the
// same wrong resident reporting the load quant, is declined. residentPrecision also reads Metal's re-quantizing labels.
func TestGPUProbe_aReQuantizingResidentIsNotJudgedAtTheLoadQuant(t *testing.T) {
	for _, c := range []struct {
		backend, quant, report, want string
	}{
		{"metal", "int8int8", "", "int4"}, {"metal", "int8", "", "int4"}, {"metal", "int4mix", "", "int4"},
		{"metal", "int8int8", "int8int8", "int8int8"}, {"metal", "int4", "", "int4"}, {"cuda", "int8int8", "", "int8int8"},
	} {
		var rf ResidentForward = &fakeResident{}
		if c.report != "" {
			rf = quantReporting{ResidentForward: rf, q: c.report}
		}
		if got := residentPrecision(c.backend, c.quant, rf); got != c.want {
			t.Errorf("residentPrecision(%s, %s, reports %q) = %q, want %q", c.backend, c.quant, c.report, got, c.want)
		}
	}
	for _, c := range []struct {
		report string
		want   string
		kept   bool
	}{{"int4", SelfTestSkipped, true}, {"int8int8", SelfTestDeclined, false}} {
		t.Run("reports "+c.report, func(t *testing.T) {
			t.Cleanup(resetSelfTestCaches)
			resetSelfTestCaches()
			prevWarn := selfTestWarn
			selfTestWarn = func(string) {}
			t.Cleanup(func() { selfTestWarn = prevWarn })
			name := "fake-requant-gpu-" + c.report
			probeMeasured[name] = true
			t.Cleanup(func() { delete(probeMeasured, name) })
			RegisterBackend(name, func() (Backend, error) {
				cpu, err := NewBackend("cpu")
				if err != nil {
					return nil, err
				}
				be := &fakeNamedResidency{name: name, report: c.report}
				be.Backend = cpu
				return be, nil
			})
			m, err := Load(tinyFixture(t), Options{Backend: name, Quant: "int8int8"})
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			if (m.resident != nil) != c.kept {
				t.Errorf("resident attached = %v, want %v (%s)", m.resident != nil, c.kept, m.ResidentDecline())
			}
			var rec *SelfTestResult
			for _, r := range SelfTestResults() {
				if r.Backend == name {
					r := r
					rec = &r
				}
			}
			if rec == nil || rec.Status != c.want {
				t.Fatalf("recorded %+v; want status %s", rec, c.want)
			}
			if c.want == SelfTestSkipped {
				for _, fx := range selfTestFixtures {
					if !strings.Contains(rec.Note, fx.name+": re-quantized to int4") {
						t.Errorf("note does not say %s was re-quantized and not probed: %q", fx.name, rec.Note)
					}
				}
			}
		})
	}
}

// registerProbeFake registers a measured fake backend whose resident disagrees with the CPU on every fixture.
func registerProbeFake(t *testing.T, name string) {
	t.Helper()
	t.Cleanup(resetSelfTestCaches)
	testgate.SetForTest(t, &selfTestWarn, func(string) {})
	resetSelfTestCaches()
	probeMeasured[name] = true
	t.Cleanup(func() { delete(probeMeasured, name) })
	RegisterBackend(name, func() (Backend, error) {
		cpu, err := NewBackend("cpu")
		if err != nil {
			return nil, err
		}
		be := &fakeNamedResidency{name: name}
		be.Backend = cpu
		return be, nil
	})
}

// TestGPUProbe_keepsEveryQuantsResult: the probe runs once per backend and quant; a decline at one quant must stay
// visible in SelfTestResults after another quant's probe on the same backend.
func TestGPUProbe_keepsEveryQuantsResult(t *testing.T) {
	const name = "fake-probe-quants"
	registerProbeFake(t, name)
	if r := probeBackendCached(name, "int4"); r.Status != SelfTestDeclined {
		t.Fatalf("int4 probe: %+v, want declined", r)
	}
	probeBackendCached(name, "q4k") // a second quant on the same backend
	declined := false
	for _, r := range SelfTestResults() {
		if r.Backend == name && r.Status == SelfTestDeclined {
			declined = true
		}
	}
	if !declined {
		t.Errorf("the int4 decline is gone from SelfTestResults after a q4k probe: %+v", SelfTestResults())
	}
}

// TestGPUProbe_probesAnUnquantizedLoad: a load without a weight quant (Quant() "native") is probed at the fixtures'
// own precision, so a device that disagrees with the CPU is declined instead of every fixture skipping on the quant.
func TestGPUProbe_probesAnUnquantizedLoad(t *testing.T) {
	const name = "fake-probe-native"
	registerProbeFake(t, name)
	m, err := Load(tinyFixture(t), Options{Backend: name})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if q := m.Quant(); q != "native" {
		t.Fatalf("Quant() = %q; the test needs an unquantized load", q)
	}
	if m.resident != nil || !strings.Contains(m.ResidentDecline(), "startup self-test declined") {
		t.Errorf("resident attached = %v, decline %q; want the probe to decline the disagreeing device", m.resident != nil, m.ResidentDecline())
	}
	for _, r := range SelfTestResults() {
		if r.Backend == name {
			if r.Status != SelfTestDeclined || r.Quant != "native" {
				t.Errorf("recorded %+v; want declined at native", r)
			}
			t.Logf("probe at native: %s", r.Summary())
		}
	}
}

// A probe that compares nothing says so at load, once per backend and quant.
func TestGPUProbe_warnsWhenNothingWasChecked(t *testing.T) {
	const name = "fake-probe-unchecked"
	var warns []string
	testgate.SetForTest(t, &selfTestWarn, func(m string) { warns = append(warns, m) })
	t.Cleanup(resetSelfTestCaches)
	resetSelfTestCaches()
	probeMeasured[name] = true
	t.Cleanup(func() { delete(probeMeasured, name) })
	for range 2 { // the second call is the cached result
		if r := probeBackendCached(name, "int4"); r.Status != SelfTestSkipped {
			t.Fatalf("probe of a backend that is not compiled in: %s", r.Summary())
		}
	}
	if len(warns) != 1 || !strings.Contains(warns[0], "nothing was checked") {
		t.Errorf("warnings %q; want exactly one saying nothing was checked", warns)
	}
}

// The q4k fixture loads on the CPU at q4k from what the probe writes, and its window covers the probed positions.
func TestSelfTestQ4KFixtures_loadAndFitTheirWindow(t *testing.T) {
	for _, fx := range probeFixtures("q4k") {
		dir := t.TempDir()
		if err := writeSelfTestFixture(dir, fx.name, nil); err != nil {
			t.Fatal(err)
		}
		m, err := Load(filepath.Join(dir, "model.gguf"), Options{Backend: "cpu", Quant: "q4k", noSelfTest: true, DirectLoad: true})
		if err != nil {
			t.Fatalf("%s: %v", fx.name, err)
		}
		defer m.Close()
		if m.Quant() != "q4k" {
			t.Errorf("%s: loaded at %s", fx.name, m.Quant())
		}
		c := m.NewCache(fx.positions)
		for i := range fx.positions {
			l, err := m.forward((i*37+3)%m.Shape().Vocab, c)
			if err != nil || nonFinite(l) {
				t.Fatalf("%s: position %d: %v, non-finite %v", fx.name, i, err, nonFinite(l))
			}
		}
	}
}

// The longest probe of an ordinary load reaches CUDA's fast prefill floor, on a fixture shaped for both levers, so the
// self-test runs the kernels a real prompt above the floor runs: a dense model (a recurrent one keeps its GEMMs on the
// exact kernels), a head dim attn_fused serves (64, 96, 128), and every projection's K a multiple of 32 (the tensor-core
// GEMM's group). The q4k list is not held to it: its probe is report-only.
func TestSelfTestFixtures_longestProbeReachesCUDAFastPrefill(t *testing.T) {
	longest := slices.MaxFunc(selfTestFixtures, func(a, b selfTestFixture) int { return a.positions - b.positions })
	if longest.positions < resident.CUDAFastPrefillFloor {
		t.Fatalf("the longest self-test probe is %s at %d positions, below CUDA's fast prefill floor (%d): the self-test never runs the fast kernels",
			longest.name, longest.positions, resident.CUDAFastPrefillFloor)
	}
	b, err := selfTestFS.ReadFile("selftestdata/" + longest.name + "/config.json")
	if err != nil {
		t.Fatal(err)
	}
	var c struct {
		HeadDim    int      `json:"head_dim"`
		Hidden     int      `json:"hidden_size"`
		Heads      int      `json:"num_attention_heads"`
		Inter      int      `json:"intermediate_size"`
		LayerTypes []string `json:"layer_types"`
	}
	if err := json.Unmarshal(b, &c); err != nil {
		t.Fatal(err)
	}
	if !slices.Contains([]int{64, 96, 128}, c.HeadDim) {
		t.Errorf("%s: head_dim %d; CUDA's fused attention serves 64, 96 and 128", longest.name, c.HeadDim)
	}
	for _, k := range []int{c.Hidden, c.Heads * c.HeadDim, c.Inter} {
		if k == 0 || k%32 != 0 {
			t.Errorf("%s: a projection's K is %d; the tensor-core GEMM takes multiples of 32", longest.name, k)
		}
	}
	for _, lt := range c.LayerTypes {
		if lt != "full_attention" {
			t.Errorf("%s: a %q layer; the fast GEMMs stay off for a recurrent or windowed model", longest.name, lt)
			break
		}
	}
}
