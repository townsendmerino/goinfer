//go:build darwin && goinfer_testhooks

package metal

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/app/loadflags"
	"github.com/townsendmerino/goinfer/internal/runtime/modelload"

	"github.com/townsendmerino/goinfer/internal/testgate"
)

// TestQ4KLaneResidentQwen is the q4k lane's by-day wiring smoke, not G-Q2: a
// Qwen2.5-Coder q4_k_m at --quant q4k, resident on Metal, against the CPU at q4k on the same file, teacher-forced over
// 32 positions. The two files cover the lane's shapes between them:
//   - 0.5B: ffn_down Q4_K in half the layers and Q6_K (int8) in the rest, as Phi-3's; everything else int8 (Q5_0/Q8_0);
//     q/k/v biases; an int8 LM head. It fits by day.
//   - 1.5B: also Q4_K QKV, gate|up and o-proj, with Q4_K and int8 mixed inside the fused QKV (attn_v is Q6_K in half the
//     layers), so a projection runs as two segments. It loads about 3 GB, so it runs under GOINFER_HEAVY_TESTS=1.
//
// The engines load one at a time. A fit-guard refusal on this machine's free memory is a SKIP naming it, never a pass.
//
// The two paths differ by arithmetic only (f32 activations here against the CPU's per-32 int8 ones), so the bar, set
// before the first run, is a per-position last-row logits cosine of at least 0.99 and no NaN, on a decode path that
// reads metal-resident (q4k). A wiring defect (a wrong segment offset, a missing bias, the wrong kind's kernel) puts a
// position far below it. GOINFER_QWEN05_GGUF / GOINFER_QWEN15_GGUF override the default ~/models paths.
func TestQ4KLaneResidentQwen(t *testing.T) {
	for _, c := range []struct {
		name, env, file string
		heavy           bool
	}{
		{"0.5B", "GOINFER_QWEN05_GGUF", "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf", false},
		{"1.5B", "GOINFER_QWEN15_GGUF", "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf", true},
	} {
		t.Run(c.name, func(t *testing.T) {
			if c.heavy {
				testgate.RequireHeavy(t)
			}
			path := os.Getenv(c.env)
			if path == "" {
				home, err := os.UserHomeDir()
				if err != nil {
					t.Skipf("no home directory: %v", err)
				}
				path = filepath.Join(home, "models", c.file)
			}
			if _, err := os.Stat(path); err != nil {
				t.Skipf("no model at %s", path)
			}
			testQ4KLaneResident(t, path)
		})
	}
}

func testQ4KLaneResident(t *testing.T, path string) {
	const positions = 32
	tok := func(p int) int { return 100 + 37*p%5000 }

	load := func(backend string) *decoder.Model {
		m, err := decoder.Load(path, decoder.Options{Backend: backend, Quant: "q4k", ResidentContext: 256})
		if err != nil && strings.Contains(err.Error(), "was NOT loaded") {
			t.Skipf("SKIP, not a pass: the fit guard refused the %s load on this machine's free memory: %v", backend, err)
		}
		if err != nil {
			t.Fatalf("load %s: %v", backend, err)
		}
		return m
	}
	mm := load("metal")
	dp := mm.DecodePath()
	if !strings.HasPrefix(dp, "metal-resident (q4k") {
		decline := mm.ResidentDecline()
		mm.Close()
		t.Fatalf("decode path %q, want metal-resident (q4k); decline: %s", dp, decline)
	}
	// The decoder's price for the lane's decode scratch is the build's own list, with the chain's buffers, which the build holds once
	// a chain opens (none has yet).
	if a, ok := mm.ResidentForwardForTest().(*metalResident); !ok {
		t.Errorf("the resident is %T, not Metal's: its decode list is not read", mm.ResidentForwardForTest())
	} else {
		chain := int64(0)
		for _, sb := range a.r.chainBuffers(true, true) {
			chain += int64(sb.bytes())
		}
		if got, want := mm.MetalDecodeScratchBytes(metalMoESlotsFromEnv(mm, metalCtxPlan{})), a.r.decode.listBytes(a.r)+chain; got != want {
			t.Errorf("q4k lane: the decoder prices decode's scratch at %d bytes, the build's list with the chain's at %d (%+d)", got, want, got-want)
		}
	}
	rf := mm.ResidentForwardForTest()
	rf.Reset()
	var got [][]float32
	for p := range positions {
		lg, err := rf.Forward(mm.EmbedResidentForTest(tok(p)), p)
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, slices.Clone(lg))
	}
	mm.Close()

	mc := load("cpu")
	defer mc.Close()
	cache := mc.NewCache(positions)
	worst, agree := 1.0, 0
	for p := range positions {
		want, err := mc.ForwardForTest(tok(p), cache)
		if err != nil {
			t.Fatal(err)
		}
		var dot, na, nb float64
		ga, wa := 0, 0
		for i := range want {
			g, w := float64(got[p][i]), float64(want[i])
			if math.IsNaN(g) || math.IsInf(g, 0) {
				t.Fatalf("position %d logit %d is %v", p, i, g)
			}
			dot, na, nb = dot+g*w, na+g*g, nb+w*w
			if got[p][i] > got[p][ga] {
				ga = i
			}
			if want[i] > want[wa] {
				wa = i
			}
		}
		c := dot / math.Sqrt(na*nb)
		worst = math.Min(worst, c)
		if ga == wa {
			agree++
		}
	}
	fmt.Printf("[q4k lane] %s, Metal vs CPU over %d positions: worst cosine %.6f, argmax agree %d/%d (%s)\n",
		filepath.Base(path), positions, worst, agree, positions, dp)
	if worst < 0.99 {
		t.Errorf("worst per-position cosine %.6f, bar 0.99", worst)
	}
}

// phi3DefaultLoad loads decoder.WritePhi3Q4KTinyGGUFForTest's Phi-3 as a serve with its defaults does on this Mac: -backend auto and no --quant,
// through loadflags.Resolve and modelload.Plan (the per-family default), opening the sidecar Plan names, built here first as the
// load builds it. It returns the model and the copied source.
func phi3DefaultLoad(t *testing.T) (*decoder.Model, string) {
	t.Helper()
	src := filepath.Join(t.TempDir(), "phi3.gguf")
	if err := decoder.WritePhi3Q4KTinyGGUFForTest(src); err != nil {
		t.Fatal(err)
	}
	old := time.Now().Add(-time.Hour)
	if err := os.Chtimes(src, old, old); err != nil {
		t.Fatal(err)
	}
	auto := decoder.AutoBackend()
	if auto.Backend != "metal" {
		t.Fatalf("-backend auto picks %q on this machine (%s), not metal", auto.Backend, auto.Reason)
	}
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	f := loadflags.Register(fs, loadflags.Serve)
	if err := fs.Parse(nil); err != nil {
		t.Fatal(err)
	}
	opts := loadflags.Resolve(*f, loadflags.Machine{Auto: auto}, loadflags.Overrides{Serve: &loadflags.ServeLoad{KVSessions: 4}})
	pl, err := modelload.Plan(modelload.Request{Spec: src, Opts: opts})
	if err != nil {
		t.Fatal(err)
	}
	if pl.Build != "" {
		if err := decoder.TranscodeGIW(context.Background(), src, pl.Build, pl.Opts.Quant, pl.Opts.EmbedInt4, decoder.GIWTargetForBackend(pl.Opts.Backend)); err != nil {
			t.Fatal(err)
		}
		pl.LoadPath = pl.Build
	}
	m, err := decoder.Load(pl.LoadPath, pl.Opts)
	if err != nil {
		t.Fatal(err)
	}
	return m, src
}

// TestPhi3Default_autoRunsResidentOnTheQ4KLane: a Phi-3 .gguf served with the defaults (-backend auto, no --quant) on Apple
// silicon loads at q4k and runs resident on Metal's q4k lane, which keeps the file's Q4_K blocks and quantizes no activation.
func TestPhi3Default_autoRunsResidentOnTheQ4KLane(t *testing.T) {
	m, _ := phi3DefaultLoad(t)
	defer m.Close()
	if q, dp := m.Quant(), m.DecodePath(); q != "q4k" || !strings.HasPrefix(dp, "metal-resident (q4k") {
		t.Errorf("the default load is %s, decode path %q; want q4k, metal-resident (q4k)", q, dp)
	}
}

// TestPhi3Default_tracksTheCPUReferenceAtLeastAsCloselyAsTheOldDefault is the default's fidelity gate, tier 0, on
// decoder.WritePhi3Q4KTinyGGUFForTest's Phi-3, teacher-forced over 32 positions. The reference is the CPU at f32 on the same file (every Q4_K
// block dequantized exactly). The default (phi3DefaultLoad: q4k, resident on Metal) is held to three bars:
//   - against the CPU at q4k on the same file, worst per-position logits cosine at least 0.99: the q4k lane's bar
//     (testQ4KLaneResident), which compares the same quant on both sides;
//   - against the f32 reference, worst cosine at least that of the old default (int8int8 with per-32 activation scales, which
//     Metal declines to the CPU) and of the CPU's own q4k;
//   - against the f32 reference, argmax agreement at least the old default's.
//
// No absolute bar is set against f32: the q4k quant's int8 parts move every path that takes it away from the reference, the CPU's
// own q4k included, by an amount the fixture's random weights set, so the bars compare paths. Random blocks carry none of Phi-3's
// activation outliers, so this gates the default's arithmetic, not the outlier hazard; that is G-Q2's, on the real file
// (TestQ4KLane_realPhi3NonInferiority).
func TestPhi3Default_tracksTheCPUReferenceAtLeastAsCloselyAsTheOldDefault(t *testing.T) {
	const positions = 32
	tok := func(p int) int { return (7 + 11*p) % 64 }
	def, src := phi3DefaultLoad(t)
	if dp := def.DecodePath(); !strings.HasPrefix(dp, "metal-resident (q4k") {
		def.Close()
		t.Fatalf("the default load's decode path is %q, want metal-resident (q4k)", dp)
	}
	rf := def.ResidentForwardForTest()
	rf.Reset()
	var got [][]float32
	for p := range positions {
		lg, err := rf.Forward(def.EmbedResidentForTest(tok(p)), p)
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, slices.Clone(lg))
	}
	def.Close()

	cpuLogits := func(name string, o decoder.Options, wantPath string) [][]float32 {
		m, err := decoder.Load(src, o)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		defer m.Close()
		if dp := m.DecodePath(); !strings.HasPrefix(dp, wantPath) {
			t.Fatalf("%s: decode path %q, want %s", name, dp, wantPath)
		}
		cache := m.NewCache(positions)
		var out [][]float32
		for p := range positions {
			lg, err := m.ForwardForTest(tok(p), cache)
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, slices.Clone(lg))
		}
		return out
	}
	ref := cpuLogits("the f32 reference", decoder.Options{Backend: "cpu", Quant: "", DirectLoad: true}, "cpu")
	cpuQ4K := cpuLogits("the CPU at q4k", decoder.Options{Backend: "cpu", Quant: "q4k", DirectLoad: true}, "cpu")
	oldDef := cpuLogits("the old default", decoder.Options{Backend: "metal", BackendAuto: true, Quant: "int8int8", ActQuantGroup: 32, DirectLoad: true}, "cpu")

	score := func(arm, against [][]float32) (worst float64, agree int) {
		worst = 1
		for p := range positions {
			var dot, na, nb float64
			ga, wa := 0, 0
			for i, w := range against[p] {
				g := float64(arm[p][i])
				if math.IsNaN(g) || math.IsInf(g, 0) {
					t.Fatalf("position %d logit %d is %v", p, i, g)
				}
				dot, na, nb = dot+g*float64(w), na+g*g, nb+float64(w)*float64(w)
				if arm[p][i] > arm[p][ga] {
					ga = i
				}
				if w > against[p][wa] {
					wa = i
				}
			}
			worst = math.Min(worst, dot/math.Sqrt(na*nb))
			if ga == wa {
				agree++
			}
		}
		return worst, agree
	}
	lane, _ := score(got, cpuQ4K)
	dw, da := score(got, ref)
	cw, _ := score(cpuQ4K, ref)
	ow, oa := score(oldDef, ref)
	t.Logf("over %d positions: the default (q4k, Metal) against the CPU at q4k, worst cosine %.6f; against the f32 reference: the default %.6f, argmax %d; the CPU at q4k %.6f; the old default (int8int8 per-32, CPU) %.6f, argmax %d",
		positions, lane, dw, da, cw, ow, oa)
	if lane < 0.99 {
		t.Errorf("the default against the CPU at q4k: worst cosine %.6f, bar 0.99", lane)
	}
	if dw < ow || dw < cw || da < oa {
		t.Errorf("against the f32 reference the default reads worst cosine %.6f, argmax %d; bars: the old default's %.6f and %d, the CPU q4k's %.6f",
			dw, da, ow, oa, cw)
	}
}

// tinyPhi3Q4K loads decoder.WritePhi3Q4KTinyGGUFForTest's Phi-3 at --quant q4k, resident on Metal's q4k lane, with every layer's
// norm weights divided by 128 on the device. The fixture's random blocks carry its residual past half's range in one layer (the
// batched pass then declines on its overflow check); scaled, it peaks in the thousands, and the sequential path and the pass read
// the same buffers, so they still run one model.
func tinyPhi3Q4K(t *testing.T) (*decoder.Model, *metalResident) {
	t.Helper()
	src := filepath.Join(t.TempDir(), "phi3.gguf")
	if err := decoder.WritePhi3Q4KTinyGGUFForTest(src); err != nil {
		t.Fatal(err)
	}
	m, err := decoder.Load(src, decoder.Options{Backend: "metal", Quant: "q4k", ResidentContext: 256})
	if err != nil {
		t.Fatal(err)
	}
	a, ok := m.ResidentForwardForTest().(*metalResident)
	if !ok || !a.r.q4kLane {
		m.Close()
		t.Fatalf("resident %T (%s), want metal on the q4k lane", m.ResidentForwardForTest(), m.DecodePath())
	}
	for l := range a.r.layers {
		for _, b := range []Buffer{a.r.layers[l].preNorm, a.r.layers[l].postNorm} {
			f := b.Floats()
			for i := range f {
				f[i] /= 128
			}
		}
	}
	return m, a
}

// TestQ4KLane_prefillTakesTheMMAPass: the q4k lane is admitted to the batched f16 MMA pass (prefillOK), PrefillPath names that
// route, and a prompt above the step's bound runs it: the pass's attention launches, which the step never makes, are counted.
func TestQ4KLane_prefillTakesTheMMAPass(t *testing.T) {
	m, a := tinyPhi3Q4K(t)
	defer m.Close()
	ok, path := a.PrefillPath()
	if !a.r.prefillOK || !ok || !strings.HasPrefix(path, "batched f16-MMA") {
		t.Errorf("q4k lane: pass %v, PrefillPath (%v, %q); want the pass and a batched f16-MMA route", a.r.prefillOK, ok, path)
	}
	_, _, _, _, _, _, vocab := m.Dims()
	embs := make([][]float32, 40)
	for i := range embs {
		embs[i] = m.EmbedResidentForTest((i*7 + 3) % vocab)
	}
	prefillAttnRanForTest = map[string]int{}
	defer func() { prefillAttnRanForTest = nil }()
	if _, err := a.PrefillLast(context.Background(), embs, 0); err != nil {
		t.Fatalf("PrefillLast: %v", err)
	}
	launches := 0
	for _, n := range prefillAttnRanForTest {
		launches += n
	}
	if launches != a.r.nL {
		t.Errorf("a 40-token prompt made %d batched-pass attention launches (%v), want one a layer (%d)", launches, prefillAttnRanForTest, a.r.nL)
	}
}

// TestQ4KLane_mmaPrefillTracksTheSequentialPath is the pass's tier-0 fidelity check on the tiny Phi-3: its prompt-final logits
// against the lane's own sequential Forward loop, at 40 and 100 tokens. The pass rounds weights and activations to half where the
// lane's decode keeps f32, so it is not bit-identical. Bar, set before the first run: worst 1 - cosine at most 1e-3 and no NaN; a
// wrong segment, offset or kind is far outside it. (Phi-3 at int4 is not resident on Metal, so no int4 arm compares here.)
func TestQ4KLane_mmaPrefillTracksTheSequentialPath(t *testing.T) {
	m, a := tinyPhi3Q4K(t)
	defer m.Close()
	worst := 0.0
	_, _, _, _, _, _, vocab := m.Dims()
	for _, n := range []int{40, 100} {
		embs := make([][]float32, n)
		for i := range embs {
			embs[i] = m.EmbedResidentForTest((i*7 + 3) % vocab)
		}
		var seq []float32
		for i := range n {
			lg, err := a.Forward(embs[i], i)
			if err != nil {
				t.Fatalf("Forward %d: %v", i, err)
			}
			seq = append(seq[:0], lg...)
		}
		got, err := a.PrefillLast(context.Background(), embs, 0)
		if err != nil {
			t.Fatalf("PrefillLast: %v", err)
		}
		var dot, na, nb float64
		for i := range seq {
			if math.IsNaN(float64(got[i])) {
				t.Fatalf("%d tokens: NaN logit at %d", n, i)
			}
			dot += float64(got[i]) * float64(seq[i])
			na += float64(got[i]) * float64(got[i])
			nb += float64(seq[i]) * float64(seq[i])
		}
		d := 1 - dot/math.Sqrt(na*nb)
		fmt.Fprintf(os.Stderr, "[q4k MMA prefill] %d tokens: pass vs sequential 1-cosine %.3g\n", n, d)
		worst = math.Max(worst, d)
	}
	if worst > 1e-3 {
		t.Errorf("q4k pass vs sequential: worst 1-cosine %.3g; bar at most 1e-3", worst)
	}
}

func loadTinyQ4KModel(t *testing.T, backend string) *decoder.Model {
	t.Helper()
	raw, err := os.ReadFile("../../decoder/selftestdata/llama-q4k-tiny/model.gguf.fixture")
	if err != nil {
		t.Fatalf("read llama-q4k-tiny fixture: %v", err)
	}
	path := filepath.Join(t.TempDir(), "llama-q4k-tiny.gguf")
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatalf("write temp gguf: %v", err)
	}
	m, err := decoder.Load(path, decoder.Options{Backend: backend, Quant: "q4k"})
	if err != nil {
		t.Fatalf("load llama-q4k-tiny (%s): %v", backend, err)
	}
	t.Cleanup(func() { _ = m.Close() })
	return m
}

func TestQ4KLane_forwardBatchMatchesSequential(t *testing.T) {
	requireMetal(t)

	m := loadTinyQ4KModel(t, "metal")
	emb0 := m.EmbedResidentForTest(1)
	emb1 := m.EmbedResidentForTest(2)

	res, ok := m.ResidentForwardForTest().(*metalResident)
	if !ok || res == nil || !res.r.q4kLane {
		t.Fatalf("expected q4k metalResident, got %T (q4kLane=%v)", m.ResidentForwardForTest(), res != nil && res.r.q4kLane)
	}

	seq0, err := res.Forward(emb0, 0)
	if err != nil {
		t.Fatalf("seq Forward(0): %v", err)
	}
	seq0 = slices.Clone(seq0)
	seq1, err := res.Forward(emb1, 1)
	if err != nil {
		t.Fatalf("seq Forward(1): %v", err)
	}
	seq1 = slices.Clone(seq1)

	batch, err := res.ForwardN([][]float32{emb0, emb1}, 0)
	if err != nil {
		t.Fatalf("ForwardN: %v", err)
	}
	if len(batch) != 2 {
		t.Fatalf("ForwardN returned %d rows, want 2", len(batch))
	}
	for pos, want := range [][]float32{seq0, seq1} {
		var maxDiff float64
		for i := range want {
			d := math.Abs(float64(batch[pos][i] - want[i]))
			if math.IsNaN(d) || d > maxDiff {
				maxDiff = d
			}
		}
		if math.IsNaN(maxDiff) || maxDiff > 1e-3 {
			t.Errorf("pos %d: ForwardBatch vs sequential maxDiff=%g (want <= 1e-3)", pos, maxDiff)
		}
	}
}

func TestQ4KLane_hiddenLastNonZeroAndMatchesCPU(t *testing.T) {
	requireMetal(t)

	mMetal := loadTinyQ4KModel(t, "metal")
	mCPU := loadTinyQ4KModel(t, "cpu")

	res, ok := mMetal.ResidentForwardForTest().(*metalResident)
	if !ok || res == nil || !res.r.q4kLane {
		t.Fatalf("expected q4k metalResident")
	}

	embs := [][]float32{mMetal.EmbedResidentForTest(1), mMetal.EmbedResidentForTest(2)}
	got, err := res.HiddenLast(context.Background(), embs, 0)
	if err != nil {
		t.Fatalf("metal HiddenLast: %v", err)
	}
	want, err := mCPU.HiddenLast([]int{1, 2})
	if err != nil {
		t.Fatalf("cpu HiddenLast: %v", err)
	}
	var sumSq float64
	for _, v := range got {
		sumSq += float64(v) * float64(v)
	}
	if sumSq == 0 {
		t.Fatalf("metal q4k HiddenLast returned all zeros")
	}
	var dot, normG, normW float64
	for i := range want {
		dot += float64(got[i]) * float64(want[i])
		normG += float64(got[i]) * float64(got[i])
		normW += float64(want[i]) * float64(want[i])
	}
	cos := dot / (math.Sqrt(normG) * math.Sqrt(normW))
	if math.IsNaN(cos) || cos < 0.99 {
		t.Errorf("metal q4k HiddenLast vs CPU cosine=%g (want >= 0.99)", cos)
	}
}

func TestForwardSample_surfacesExecErr(t *testing.T) {
	requireMetal(t)

	m := loadTinyQ4KModel(t, "metal")
	res, ok := m.ResidentForwardForTest().(*metalResident)
	if !ok || res == nil {
		t.Fatalf("expected metalResident")
	}
	if !res.SampleAvailable() {
		t.Skip("SampleAvailable is false on this resident")
	}

	sentinel := errors.New("injected gpu fault")
	res.r.recordExecErr(sentinel)
	_, err := res.ForwardSample(m.EmbedResidentForTest(1), 0, 1.0, 42, 0)
	if !errors.Is(err, sentinel) {
		t.Fatalf("ForwardSample error = %v, want %v", err, sentinel)
	}
}

// TestWeightAlias_directQ4KGGUF verifies that a direct q4k .gguf load on Metal binds 16-byte-aligned Q4_K projections
// (including Phi-3's contiguous fused attn_qkv and ffn_up runs, and Llama's un-permuted projections) in place via
// newBufferWithBytesNoCopy, and produces bit-identical float32 logits to GOINFER_METAL_ALIAS=0.
func TestWeightAlias_directQ4KGGUF(t *testing.T) {
	requireMetal(t)

	for _, tc := range []struct {
		name       string
		writeGGUF  func(string) error
		minTensors int
		wantQ5K    int
	}{
		{"phi3_fused", decoder.WritePhi3Q4KTinyGGUFForTest, 14, 0},
		{"phi3_kmix", decoder.WritePhi3KMixTinyGGUFForTest, 6, 6},
		{"llama_split", decoder.WriteLlamaQ4KTinyGGUFForTest, 8, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), tc.name+".gguf")
			if err := tc.writeGGUF(path); err != nil {
				t.Fatalf("writeGGUF: %v", err)
			}

			const prefillLen, nSteps = 12, 4
			type run struct {
				logits     [][]float32
				q4kTensors int
				q4kBytes   int64
				q5kTensors int
				q5kBytes   int64
				summary    string
			}
			runOne := func(alias string) run {
				t.Helper()
				t.Setenv("GOINFER_METAL_ALIAS", alias)
				m, err := decoder.Load(path, decoder.Options{
					Backend:         "metal",
					Quant:           "q4k",
					DirectLoad:      true,
					ResidentContext: 64,
					ResidentKVSlots: 1,
				})
				if err != nil {
					t.Fatalf("Load: %v", err)
				}
				mr, ok := m.ResidentForwardForTest().(*metalResident)
				if !ok || mr == nil {
					m.Close()
					t.Fatalf("expected metalResident, got %T (decode path %q)", m.ResidentForwardForTest(), m.DecodePath())
				}
				r := mr.r
				var out run
				if r.alias != nil {
					out.q4kTensors = r.alias.q4kTensors
					out.q4kBytes = r.alias.q4kBytes
					out.q5kTensors = r.alias.q5kTensors
					out.q5kBytes = r.alias.q5kBytes
					out.summary = r.alias.summary()
				}
				embAt := func(step int) []float32 {
					e := make([]float32, r.H)
					for j := range e {
						e[j] = float32((step*37+j*13)%29-14) * 0.01
					}
					return e
				}
				embs := make([][]float32, prefillLen)
				for i := range embs {
					embs[i] = embAt(i)
				}
				if _, err := r.ForwardBatch(embs, 0); err != nil {
					t.Fatalf("ForwardBatch: %v", err)
				}
				for s := range nSteps {
					l := r.ForwardEmb(embAt(prefillLen+s), prefillLen+s)
					out.logits = append(out.logits, slices.Clone(l))
				}
				m.Close()
				return out
			}

			copied := runOne("0")
			aliased := runOne("1")
			if copied.q4kTensors != 0 || copied.q4kBytes != 0 || copied.q5kTensors != 0 || copied.q5kBytes != 0 {
				t.Fatalf("alias=0 arm aliased q4k=%d (%d B) q5k=%d (%d B), want 0", copied.q4kTensors, copied.q4kBytes, copied.q5kTensors, copied.q5kBytes)
			}
			if aliased.q4kTensors < tc.minTensors || aliased.q4kBytes <= 0 {
				t.Fatalf("alias=1 arm aliased %d q4k tensors (%d bytes), want >= %d tensors", aliased.q4kTensors, aliased.q4kBytes, tc.minTensors)
			}
			if tc.wantQ5K > 0 && (aliased.q5kTensors < tc.wantQ5K || aliased.q5kBytes <= 0) {
				t.Fatalf("alias=1 arm aliased %d q5k tensors (%d bytes), want >= %d tensors", aliased.q5kTensors, aliased.q5kBytes, tc.wantQ5K)
			}
			if !strings.Contains(aliased.summary, filepath.Base(path)) {
				t.Errorf("summary %q does not name %s", aliased.summary, filepath.Base(path))
			}

			for s := range copied.logits {
				a, c := aliased.logits[s], copied.logits[s]
				diff, maxAbs := 0, 0.0
				for i := range a {
					if math.Float32bits(a[i]) != math.Float32bits(c[i]) {
						diff++
						maxAbs = math.Max(maxAbs, math.Abs(float64(a[i]-c[i])))
					}
				}
				if diff > 0 {
					t.Errorf("step %d: aliased logits differ from copied in %d/%d positions (max |diff| %g)", s, diff, len(a), maxAbs)
				}
			}
		})
	}
}

// TestMetalDirectQ4K_pricesWhatTheBuildCopies: for a direct q4k load, the bytes the fit guard takes as sliced from the file and
// as copied into Metal buffers are the ones the build's aliaser counts, with binding on and off, over Phi-3's fused tensors, its
// Q4_K_M mix of Q5_K and Q6_K, and llama's separate ones, whose q and k are un-permuted into the heap. The prompt scratch priced is
// the build's own figure for the most rows it passes at once when memory is not short, at a context of one pass and of many.
func TestMetalDirectQ4K_pricesWhatTheBuildCopies(t *testing.T) {
	requireMetal(t)
	for _, tc := range []struct {
		name  string
		write func(string) error
	}{
		{"phi3_fused", decoder.WritePhi3Q4KTinyGGUFForTest},
		{"phi3_kmix", decoder.WritePhi3KMixTinyGGUFForTest},
		{"llama_split", decoder.WriteLlamaQ4KTinyGGUFForTest},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), tc.name+".gguf")
			if err := tc.write(path); err != nil {
				t.Fatal(err)
			}
			opts := decoder.Options{Backend: "metal", Quant: "q4k", DirectLoad: true, ResidentContext: 64, ResidentKVSlots: 1}
			inPlace, copied, _, err := decoder.MetalDirectQ4KBytesForTest(path, opts)
			if err != nil {
				t.Fatal(err)
			}
			m, err := decoder.Load(path, opts)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			mr, ok := m.ResidentForwardForTest().(*metalResident)
			if !ok {
				t.Fatalf("not resident on Metal: %q", m.DecodePath())
			}
			a := mr.r.alias
			if copied != a.copyB || a.copyB == 0 {
				t.Errorf("priced %d bytes copied, the build copied %d", copied, a.copyB)
			}
			var sliced int64
			w := m.Weights()
			for l := range w.Layers {
				lw := &w.Layers[l]
				for _, wm := range []*linalg.WeightMat{&lw.QProj, &lw.KProj, &lw.VProj, &lw.OProj, &lw.GateProj, &lw.UpProj, &lw.DownProj} {
					if raw, ok := wm.Q4K(); ok {
						if _, in := w.GGUFByteOffset(raw); in {
							sliced += int64(len(raw))
						}
					}
				}
			}
			if inPlace != sliced || sliced == 0 {
				t.Errorf("priced %d Q4_K bytes as sliced from the file, the load sliced %d", inPlace, sliced)
			}

			full := &metalResident{r: mr.r} // no need function: prefillBlockBudget is the whole budget
			rows := full.PrefillBlockRows()
			if rows == 0 || full.PrefillScratchBytes(rows) > prefillBlockScratch || full.PrefillScratchBytes(rows+64) <= prefillBlockScratch {
				t.Fatalf("VOID: %d rows is not the block that fills the budget", rows)
			}
			for _, ctx := range []int{64, 1000, rows - 1, rows, rows + 64, 4 * rows} {
				o := opts
				o.ResidentContext = ctx
				_, _, prompt, err := decoder.MetalDirectQ4KBytesForTest(path, o)
				if want := full.PrefillScratchBytes(min(ctx, rows)); err != nil || prompt != want || want == 0 {
					t.Errorf("context %d: priced %d bytes of prompt scratch (%v), the build takes %d", ctx, prompt, err, want)
				}
			}

			opts.Knobs = &decoder.Knobs{"GOINFER_METAL_ALIAS": "0"}
			_, off, _, err := decoder.MetalDirectQ4KBytesForTest(path, opts)
			if want := a.copyB + a.q4kBytes + a.q5kBytes; err != nil || off != want {
				t.Errorf("with binding off: priced %d bytes copied (%v), want the copied and the bound together, %d", off, err, want)
			}
		})
	}
}

// TestMetalDirectQ4K_slotCheckPricesTheLoad: for a q4k load built straight from its .gguf, the need metalKVSlots starts from
// (residentNeedBytes) covers the loader's heap weights, every weight byte the build copied and every one it bound in the file,
// beside one slot's KV; and a build through decoder.Load grants the default second slot only where live memory has room for it.
func TestMetalDirectQ4K_slotCheckPricesTheLoad(t *testing.T) {
	requireMetal(t)
	if os.Getenv("GOINFER_NO_RESIDENT_MEM_GUARD") != "" {
		t.Skip("GOINFER_NO_RESIDENT_MEM_GUARD is set: the slot check is off")
	}
	live := metalLiveAvailable
	t.Cleanup(func() { metalLiveAvailable = live })
	for _, tc := range []struct {
		name  string
		write func(string) error
	}{
		{"phi3_fused", decoder.WritePhi3Q4KTinyGGUFForTest},
		{"phi3_kmix", decoder.WritePhi3KMixTinyGGUFForTest},
		{"llama_split", decoder.WriteLlamaQ4KTinyGGUFForTest},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), tc.name+".gguf")
			if err := tc.write(path); err != nil {
				t.Fatal(err)
			}
			load := func(free int64) (*decoder.Model, *resident) {
				t.Helper()
				metalLiveAvailable = func() int64 { return free }
				m, err := decoder.Load(path, decoder.Options{Backend: "metal", Quant: "q4k", DirectLoad: true, ResidentContext: 64,
					ResidentKVSlots: 4, ResidentKVSlotsDefault: true})
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { m.Close() })
				mr, ok := m.ResidentForwardForTest().(*metalResident)
				if !ok {
					t.Fatalf("not resident on Metal: %q", m.DecodePath())
				}
				return m, mr.r
			}
			m, r := load(0) // 0: no live reading, so the static ceiling
			if got := r.kvSlotCount(); got != metalDefaultKVSlots {
				t.Fatalf("with room, %d slots, want %d", got, metalDefaultKVSlots)
			}
			plan := metalCtxPlan{}
			need, slot := residentNeedBytes(m, plan), metalSlotBytes(m, plan)
			a := r.alias
			held := m.ResidentHostCopyBytes(0) + a.copyB + a.q4kBytes + a.q5kBytes + residentKVBytes(m, plan)
			t.Logf("need %d, held %d (heap %d, copied %d, bound %d), slot %d", need, held, m.ResidentHostCopyBytes(0), a.copyB, a.q4kBytes+a.q5kBytes, slot)
			if need < held {
				t.Errorf("the slot check prices %d bytes, the build holds %d", need, held)
			}
			need += metalRaisedTableBytes(m, plan, metalDefaultKVSlots)
			if _, r := load(need + slot - 1); r.kvSlotCount() != 1 {
				t.Errorf("one byte short of a second slot: %d slots, want 1", r.kvSlotCount())
			}
			if _, r := load(need + slot + metalStepScratchReserve(m, plan)); r.kvSlotCount() != metalDefaultKVSlots {
				t.Errorf("with room for a second slot: %d slots, want %d", r.kvSlotCount(), metalDefaultKVSlots)
			}
		})
	}
}
