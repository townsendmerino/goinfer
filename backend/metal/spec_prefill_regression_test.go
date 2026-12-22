//go:build darwin

package metal

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/decoder"
	dresident "github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/mtp"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestMetalSpecPrefillRegression is the Metal half of the speculative-prefill regression that was measured on CUDA and
// asserted on Metal by interface only.
//
// THE DEFECT: decoder/model.go's generateInto ingests a prompt through the batched Prefiller seam
// (m.resident.(Prefiller).PrefillLast); decoder/spec_ngram.go's genNgramInto instead loops target.resident.Forward(...) one
// token at a time. Speculative decode therefore pays a per-prompt-token cost that plain generation does not, and the gap grows
// LINEARLY in prompt length (on CUDA, 2.66 ms/prompt-token, enough to make the speculative path several times SLOWER than not
// speculating at 839 tokens).
//
// THE GATE IS THE SLOPE, NOT THE RATIO. The spec-vs-off ratio moves with draft acceptance, which moves with the corpus, so it
// flaps; the slope of (spec - off) against prompt length is the defect's signature and is nearly acceptance-independent. Bar:
// 0.50 ms/prompt-token (CUDA measured 2.66 with the bug, 0.12 without).
//
// WHY THIS ASSERTS RATHER THAN LOGS: gpu/spec_ngram_resident_test.go measures the right quantity and only t.Logf's it ("speedup
// is logged per workload"), so a regression there printed and failed nothing. The slope check below is t.Fatalf.
//
// WHY THE CORPUS IS READ FROM DISK: specWorkloads/ngramWorkloads are hand-written, deliberately copy-heavy (4-7x the copy
// density of real code) and only 36-74 tokens long, so a regression that needs LENGTH to show goes unseen. This reads real
// repository source at run time instead.
//
// METAL-SPECIFIC PRECONDITION: GOINFER_METAL_BATCHED_PREFILL=1 stays set, and a green without it is meaningless. Batched
// prefill is default-ON above metalFastPrefillFloor (M-06/M-02, docs/audit-metal-2026-09-12.md), so the override is no longer
// strictly load-bearing past the floor; it is kept so this test's precondition never depends on the floor's current value or
// default. Below the floor (or with the override removed), PrefillLast declines and generateInto falls through to the same
// per-token loop the speculative path uses, so there would be NO asymmetry to measure and the slope would read ~0 for a reason
// unrelated to the fix. Metal also implements ResidentDecodeSubsystem (M-01: ForwardNoLogits skips the LM head on every prefill token
// but the last), but that lives inside residentPrefillSeed, which genNgramInto already shares with generateInto, so both arms of
// this comparison benefit identically: Metal's one exposure to the original bug is the batched-vs-per-token prefill seam this
// test targets, gated behind that variable.
func TestMetalSpecPrefillRegression(t *testing.T) {
	if os.Getenv("GOINFER_HEAVY_TESTS") == "" {
		t.Skip("heavy-checkpoint test: set GOINFER_HEAVY_TESTS=1 to opt in (loads a multi-GB model from ~/models)")
	}
	if testing.Short() {
		t.Skip("timing measurement: skipped in -short")
	}
	tpath := os.Getenv("GOINFER_SPEC_TARGET")
	if tpath == "" {
		home, _ := os.UserHomeDir()
		tpath = filepath.Join(home, "models", "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf")
	}
	if _, err := os.Stat(tpath); err != nil {
		t.Skipf("missing model %s: %v", tpath, err)
	}

	// Force the batched prefill ON. Without this Metal declines and both arms take the same
	// per-token path — see the METAL-SPECIFIC PRECONDITION above.
	t.Setenv("GOINFER_METAL_BATCHED_PREFILL", "1")

	target, err := decoder.Load(tpath, decoder.Options{Backend: "metal", Quant: "int4"})
	if err != nil {
		t.Fatalf("load target: %v", err)
	}
	defer target.Close()
	if !target.ResidentActive() {
		t.Skip("target not Metal-resident (ineligible / no residency)")
	}
	tk, err := tokenizer.LoadGGUF(tpath)
	if err != nil {
		t.Fatalf("load tokenizer: %v", err)
	}

	// Corpus: real repository source, read at run time, concatenated and encoded once. Prompt
	// lengths are then exact token prefixes of it, so the sweep varies LENGTH and nothing else.
	corpus := readRepoCorpus(t)
	allToks, err := tk.Encode(corpus, true)
	if err != nil {
		t.Fatalf("encode corpus: %v", err)
	}
	lengths := []int{33, 96, 253, 562, 839}
	if need := lengths[len(lengths)-1]; len(allToks) < need {
		t.Fatalf("corpus encodes to %d tokens, need >= %d", len(allToks), need)
	}

	ctx := context.Background()
	greedy := decoder.SamplingParams{Temperature: 0}
	const n = 64   // generated tokens per run; the gap under test is prefill-dominated
	const K = 8    // draft depth
	const reps = 3 // median of 3, per the CUDA harness
	const slopeBar = 0.50

	collect := func(ch <-chan int) []int {
		var v []int
		for id := range ch {
			v = append(v, id)
		}
		return v
	}
	runOff := func(prompt []int) ([]int, time.Duration) {
		t0 := time.Now()
		ch, _ := target.Generate(ctx, prompt, n, greedy)
		toks := collect(ch)
		return toks, time.Since(t0)
	}
	runSpec := func(prompt []int) ([]int, time.Duration) {
		t0 := time.Now()
		ch, _, gerr := target.GenerateNgramSpeculativeAdaptive(
			ctx, prompt, n, &decoder.NgramDrafter{}, &decoder.AdaptiveDepth{MaxDraft: K}, greedy)
		if gerr != nil {
			t.Fatalf("spec generate: %v", gerr)
		}
		toks := collect(ch)
		return toks, time.Since(t0)
	}
	medianMs := func(f func([]int) ([]int, time.Duration), prompt []int) float64 {
		f(prompt) // warm pipelines/caches; discarded
		ms := make([]float64, 0, reps)
		for range reps {
			_, d := f(prompt)
			ms = append(ms, float64(d.Microseconds())/1000.0)
		}
		slices.Sort(ms)
		return ms[len(ms)/2]
	}

	// 1. LOSSLESS GATE FIRST. Speculation must be a pure speed change; if the streams differ,
	// every timing number below is measuring two different computations and means nothing.
	{
		p := allToks[:lengths[2]]
		plain, _ := runOff(p)
		spec, _ := runSpec(p)
		if !slices.Equal(plain, spec) {
			t.Fatalf("LOSSLESS GATE FAILED at %d prompt tokens: speculative stream differs from "+
				"plain greedy (plain %d tok, spec %d tok) — timings below would be meaningless",
				len(p), len(plain), len(spec))
		}
		fmt.Fprintf(os.Stderr, "[spec-prefill] lossless gate OK at %d prompt tokens (%d tokens identical)\n",
			len(p), len(plain))
	}

	// 2. PROMPT-LENGTH SWEEP.
	pts := make([]fitPoint, 0, len(lengths))
	t.Logf("%8s %10s %10s %10s", "prompt", "off_ms", "spec_ms", "gap_ms")
	start := time.Now()
	for i, L := range lengths {
		p := allToks[:L]
		offMs := medianMs(runOff, p)
		specMs := medianMs(runSpec, p)
		gap := specMs - offMs
		pts = append(pts, fitPoint{float64(L), gap})
		t.Logf("%8d %10.1f %10.1f %10.1f", L, offMs, specMs, gap)
		fmt.Fprintf(os.Stderr, "[spec-prefill] %d/%d L=%d off=%.0fms spec=%.0fms gap=%.0fms elapsed=%s\n",
			i+1, len(lengths), L, offMs, specMs, gap, time.Since(start).Round(time.Second))
	}

	// 3. LEAST-SQUARES SLOPE of gap vs prompt tokens, and the gate.
	slope, r2 := leastSquares(pts)
	t.Logf("slope = %.3f ms/prompt-token (bar %.2f), R² = %.4f", slope, slopeBar, r2)
	if slope > slopeBar {
		t.Fatalf("SPECULATIVE PREFILL REGRESSION: gap grows %.3f ms per prompt token "+
			"(bar %.2f, R² %.4f). The speculative path is prefilling one token at a time while "+
			"plain generation uses the batched Prefiller seam — see decoder/spec_ngram.go's "+
			"genNgramInto vs decoder/model.go's generateInto.", slope, slopeBar, r2)
	}
}

// readRepoCorpus concatenates real repository source files. Real code, not a hand-written
// repetition-heavy fixture: the synthetic workloads run 4-7x the copy density of real code,
// which flatters a drafter and hides a length-dependent cost behind 36-74 token prompts.
func readRepoCorpus(t *testing.T) string {
	t.Helper()
	// Files chosen only for being real, sizeable, and stable — not for their content.
	rel := []string{
		"../../decoder/spec_ngram.go",
		"../../decoder/model.go",
		"../../decoder/attention.go",
	}
	var buf []byte
	for _, r := range rel {
		b, err := os.ReadFile(r)
		if err != nil {
			t.Fatalf("read corpus file %s: %v", r, err)
		}
		buf = append(buf, b...)
		buf = append(buf, '\n')
	}
	return string(buf)
}

// leastSquares fits gap = a + slope*x and returns the slope with the fit's R². R² is reported
// rather than gated: with the bug the fit is near-perfect (CUDA R² 0.9977) and without it the
// gap is noise around zero (R² 0.33), so a LOW R² is the healthy state and gating on it would
// invert the test.
type fitPoint struct{ x, gap float64 }

func leastSquares(pts []fitPoint) (slope, r2 float64) {
	n := float64(len(pts))
	if n < 2 {
		return 0, 0
	}
	var sx, sy, sxy, sxx float64
	for _, p := range pts {
		sx += p.x
		sy += p.gap
		sxy += p.x * p.gap
		sxx += p.x * p.x
	}
	den := n*sxx - sx*sx
	if den == 0 {
		return 0, 0
	}
	slope = (n*sxy - sx*sy) / den
	intercept := (sy - slope*sx) / n
	mean := sy / n
	var ssRes, ssTot float64
	for _, p := range pts {
		pred := intercept + slope*p.x
		ssRes += (p.gap - pred) * (p.gap - pred)
		ssTot += (p.gap - mean) * (p.gap - mean)
	}
	if ssTot == 0 {
		return slope, 0
	}
	return slope, 1 - ssRes/ssTot
}

var (
	mtpTestBackendOnce sync.Once
	mtpTestMu          sync.Mutex
	mtpTestBuilt       *metalResident
)

type mtpTestBackend struct {
	metalBackend
}

func (b *mtpTestBackend) BuildResident(m *decoder.Model) (dresident.Forward, bool, error) {
	rf, ok, err := b.metalBackend.BuildResident(m)
	if ok {
		if mr, isMR := rf.(*metalResident); isMR {
			mtpTestBuilt = mr
		}
	}
	return rf, ok, err
}

func registerMTPTestBackend() {
	mtpTestBackendOnce.Do(func() {
		decoder.RegisterBackend("metal-mtp-test", func() (decoder.Backend, error) { return &mtpTestBackend{}, nil })
	})
}

func requireMetalDevice(t *testing.T) {
	t.Helper()
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no metal device: %v", err)
	}
	d.ReleaseObjects()
}

func hasFixtureWeights(dir string) bool {
	for _, f := range []string{"model.safetensors", "model.safetensors-00001-of-00001.safetensors", "model.safetensors.index.json"} {
		if _, err := os.Stat(filepath.Join(dir, f)); err == nil {
			return true
		}
	}
	return false
}

func loadMetalMTPFixture(t *testing.T, dir, kv string, ctxCap int, exactPrefill bool) (*decoder.Model, *metalResident) {
	t.Helper()
	requireMetalDevice(t)
	if !hasFixtureWeights(dir) {
		t.Skipf("no fixture at %s", dir)
	}
	registerMTPTestBackend()
	mtpTestMu.Lock()
	mtpTestBuilt = nil
	mc, err := decoder.Load(dir, decoder.Options{
		Backend:         "metal-mtp-test",
		Quant:           "int4",
		ResidentContext: ctxCap,
		KVPrecision:     kv,
		ExactPrefill:    exactPrefill,
	})
	mr := mtpTestBuilt
	mtpTestMu.Unlock()
	if err != nil {
		t.Fatalf("load %s (kv=%s): %v", dir, kv, err)
	}
	if mr == nil || mr.r == nil {
		_ = mc.Close()
		t.Fatalf("load %s (kv=%s): Metal resident did not attach (decline=%q)", dir, kv, mc.ResidentDecline())
	}
	return mc, mr
}

func writeSyntheticQwen35MTP(t *testing.T, dir string, m *decoder.Model) {
	t.Helper()
	a := m.Weights().Arch
	h, hd, nH, nKV := a.HiddenDim, a.HeadDim, a.NumHeads, a.NumKVHeads
	inter := a.IntermediateDim
	if inter <= 0 {
		inter = max(h, 32)
	}
	type entry struct {
		name  string
		shape []int
		data  []float32
	}
	var entries []entry
	seed := 1
	add := func(name string, shape ...int) {
		n := 1
		for _, d := range shape {
			n *= d
		}
		data := make([]float32, n)
		for i := range data {
			data[i] = float32(((i*17+seed*11)%29)-14) * 0.02
		}
		seed++
		entries = append(entries, entry{name: name, shape: shape, data: data})
	}
	add("mtp.pre_fc_norm_embedding.weight", h)
	add("mtp.pre_fc_norm_hidden.weight", h)
	add("mtp.fc.weight", h, 2*h)
	const lp = "mtp.layers.0."
	add(lp+"input_layernorm.weight", h)
	add(lp+"self_attn.q_proj.weight", 2*nH*hd, h)
	add(lp+"self_attn.k_proj.weight", nKV*hd, h)
	add(lp+"self_attn.v_proj.weight", nKV*hd, h)
	add(lp+"self_attn.o_proj.weight", h, nH*hd)
	add(lp+"self_attn.q_norm.weight", hd)
	add(lp+"self_attn.k_norm.weight", hd)
	add(lp+"post_attention_layernorm.weight", h)
	add(lp+"mlp.gate_proj.weight", inter, h)
	add(lp+"mlp.up_proj.weight", inter, h)
	add(lp+"mlp.down_proj.weight", h, inter)
	add("mtp.norm.weight", h)

	header := make(map[string]any, len(entries))
	offset := 0
	for _, e := range entries {
		nbytes := len(e.data) * 4
		header[e.name] = map[string]any{
			"dtype":        "F32",
			"shape":        e.shape,
			"data_offsets": [2]int{offset, offset + nbytes},
		}
		offset += nbytes
	}
	hdrBytes, err := json.Marshal(header)
	if err != nil {
		t.Fatalf("marshal header: %v", err)
	}
	buf := make([]byte, 8+len(hdrBytes)+offset)
	binary.LittleEndian.PutUint64(buf[:8], uint64(len(hdrBytes)))
	copy(buf[8:], hdrBytes)
	pos := 8 + len(hdrBytes)
	for _, e := range entries {
		for _, v := range e.data {
			binary.LittleEndian.PutUint32(buf[pos:pos+4], math.Float32bits(v))
			pos += 4
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), buf, 0o644); err != nil {
		t.Fatalf("write mtp safetensors: %v", err)
	}
}

func mtpIDsFor(n, seed, vocab int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = (i*7919 + seed*104729 + 101) % (vocab - 1)
	}
	return out
}

func mtpDNSnapshot(r *resident) [][]float32 {
	r.stopExec()
	var out [][]float32
	for l := range r.layers {
		D := r.layers[l].delta
		if D == nil {
			continue
		}
		out = append(out, slices.Clone(D.win.Floats()), slices.Clone(D.state.Floats()))
	}
	return out
}

func mtpSnapDiff(a, b [][]float32) string {
	if len(a) != len(b) {
		return fmt.Sprintf("snapshot count %d vs %d", len(a), len(b))
	}
	for i := range a {
		if len(a[i]) != len(b[i]) {
			return fmt.Sprintf("snapshot[%d] len %d vs %d", i, len(a[i]), len(b[i]))
		}
		for j := range a[i] {
			if math.Float32bits(a[i][j]) != math.Float32bits(b[i][j]) {
				kind := "conv window"
				if i%2 == 1 {
					kind = "state"
				}
				return fmt.Sprintf("DeltaNet layer #%d %s, element %d: %g vs %g", i/2, kind, j, a[i][j], b[i][j])
			}
		}
	}
	return ""
}

func mtpDiverge(got, want []int) int {
	n := min(len(got), len(want))
	for i := range n {
		if got[i] != want[i] {
			return i
		}
	}
	if len(got) != len(want) {
		return n
	}
	return -1
}

type scriptedMetalMTPDrafter struct {
	oracle    []int
	promptLen int
	vocab     int
	mode      string // "alt", "all_accept", "all_reject"
	pos       int
	round     int
}

func (d *scriptedMetalMTPDrafter) Reset()             { d.pos = 0; d.round = 0 }
func (d *scriptedMetalMTPDrafter) Truncate(pos int)   { d.pos = pos }
func (d *scriptedMetalMTPDrafter) Pos() int           { return d.pos }
func (d *scriptedMetalMTPDrafter) DeviceBytes() int64 { return 0 }
func (d *scriptedMetalMTPDrafter) StepArgmax(embs, _ [][]float32, startPos int) (int, error) {
	d.pos = startPos + len(embs)
	idx := d.pos - d.promptLen + 1
	tok := 0
	if idx >= 0 && idx < len(d.oracle) {
		tok = d.oracle[idx]
	}
	corrupt := false
	switch d.mode {
	case "all_reject":
		corrupt = true
	case "alt":
		corrupt = d.round%2 == 1
	}
	d.round++
	if corrupt {
		tok = (tok + 1) % d.vocab
	}
	return tok, nil
}

func mtpPlainGreedy(t *testing.T, mc *decoder.Model, mr *metalResident, prompt []int, maxNew int, cold bool) ([]int, *decoder.Generation) {
	t.Helper()
	if cold {
		// Run a 1-token mismatched prefix so kvmgr drops any cached sequence without needing testhooks.
		_, _, _, _, _, _, vocab := mc.Dims()
		other := (prompt[0] + 1) % vocab
		ch, gen := mc.Generate(context.Background(), []int{other}, 1, decoder.SamplingParams{})
		for range ch {
		}
		if err := gen.Err(); err != nil {
			t.Fatalf("cold reset generate: %v", err)
		}
	}
	leave := mr.EnterExactAttention()
	defer leave()
	ch, gen := mc.Generate(context.Background(), prompt, maxNew, decoder.SamplingParams{})
	var toks []int
	for id := range ch {
		toks = append(toks, id)
	}
	if err := gen.Err(); err != nil {
		t.Fatalf("plain greedy Generate: %v", err)
	}
	return toks, gen
}

// TestMetalMTP_matchesCPU checks numerical parity between Metal residentMTP and the CPU mtp.Step
// reference across f16, f32, and i8 KV caches on chunked prefill (M=70 > 64) and incremental M=2/M=1.
func TestMetalMTP_matchesCPU(t *testing.T) {
	fixtures := []struct {
		name, path string
	}{
		{"qwen35-tiny", filepath.Join("../../testdata/qwen35-tiny")},
		{"qwen3_5-dense-tiny", filepath.Join("../../decoder/testdata/qwen3_5-tiny")},
	}
	for _, fx := range fixtures {
		for _, kv := range []string{"f16", "f32", "i8"} {
			t.Run(fx.name+"/kv="+kv, func(t *testing.T) {
				mc, mr := loadMetalMTPFixture(t, fx.path, kv, 256, true)
				dev := mr.r.d
				defer func() {
					_ = mc.Close()
					if nb, no := dev.LedgerLen(); nb != 0 || no != 0 {
						t.Errorf("after Close: LedgerLen = (%d, %d), want (0, 0)", nb, no)
					}
				}()

				if !mr.MTPHostAvailable() {
					t.Fatalf("MTPHostAvailable() = false on Metal %s kv=%s", fx.name, kv)
				}
				mtpDir := t.TempDir()
				writeSyntheticQwen35MTP(t, mtpDir, mc)
				w, err := mtp.LoadQwen35Safetensors(mtpDir, mc.Weights().Arch)
				if err != nil {
					t.Fatalf("LoadQwen35Safetensors: %v", err)
				}
				defer w.Close()

				rd, err := mr.AttachMTPDrafter(w)
				if err != nil {
					t.Fatalf("AttachMTPDrafter: %v", err)
				}
				rmtp := rd.(*residentMTP)

				hidden, vocab := mc.Weights().Arch.HiddenDim, mc.Weights().Arch.VocabSize
				mkRows := func(n, seed int) [][]float32 {
					out := make([][]float32, n)
					for i := range n {
						row := make([]float32, hidden)
						for j := range hidden {
							row[j] = float32(((i*19+j*11+seed)%31)-15) * 0.04
						}
						out[i] = row
					}
					return out
				}

				cpuState := mtp.NewQwen35State(w)
				checkStep := func(label string, embs, hids [][]float32, startPos int) {
					t.Helper()
					gpuID, gpuLogits, err := rmtp.stepLogits(embs, hids, startPos)
					if err != nil {
						t.Fatalf("%s GPU stepLogits: %v", label, err)
					}
					// Verify production StepArgmax agrees bit-for-bit on the same position.
					rmtp.Truncate(startPos)
					prodID, err := rmtp.StepArgmax(embs, hids, startPos)
					if err != nil {
						t.Fatalf("%s GPU StepArgmax: %v", label, err)
					}
					if prodID != gpuID {
						t.Fatalf("%s StepArgmax=%d != stepLogits argmax=%d", label, prodID, gpuID)
					}

					var cpuNormed []float32
					for i := range embs {
						cpuNormed, _ = mtp.Step(embs[i], hids[i], startPos+i, w, cpuState)
					}
					cpuLogits := mc.DrafterHeadLogits(cpuNormed)
					cpuID := argmaxF32(cpuLogits)
					var dot, na, nb float64
					for i := range vocab {
						a, b := float64(gpuLogits[i]), float64(cpuLogits[i])
						dot += a * b
						na += a * a
						nb += b * b
					}
					cos := dot / (math.Sqrt(na)*math.Sqrt(nb) + 1e-12)
					t.Logf("%s %s kv=%s: gpuID=%d cpuID=%d cosine=%.6f", fx.name, label, kv, gpuID, cpuID, cos)
					if cos < 0.995 {
						t.Fatalf("%s %s kv=%s: GPU vs CPU MTP logits cosine=%.6f < 0.995", fx.name, label, kv, cos)
					}
					if gpuID != cpuID {
						t.Fatalf("%s %s kv=%s: argmax mismatch gpu=%d cpu=%d (cos=%.6f)", fx.name, label, kv, gpuID, cpuID, cos)
					}
				}

				checkStep("chunked-M70", mkRows(70, 1), mkRows(70, 2), 0)
				checkStep("decode-M2", mkRows(2, 3), mkRows(2, 4), 70)
				checkStep("decode-M1", mkRows(1, 5), mkRows(1, 6), 72)
			})
		}
	}
}

// TestMetalMTP_stepAndReset exercises chunked prefill (M=70 > 64), KV growth across turns and
// mid-turn across block boundaries, Reset/Truncate replay determinism, ErrMTPSpanLimit, DeviceBytes
// accounting, and zero leaked buffers/objects on Close (LedgerLen == 0/0).
func TestMetalMTP_stepAndReset(t *testing.T) {
	fx := filepath.Join("../../testdata/qwen35-tiny")
	for _, kv := range []string{"f16", "f32", "i8"} {
		t.Run("kv="+kv, func(t *testing.T) {
			mc, mr := loadMetalMTPFixture(t, fx, kv, 64, true)
			dev := mr.r.d

			if !mr.MTPHostAvailable() {
				_ = mc.Close()
				t.Fatalf("MTPHostAvailable() = false on kv=%s", kv)
			}
			mtpDir := t.TempDir()
			writeSyntheticQwen35MTP(t, mtpDir, mc)
			w, err := mtp.LoadQwen35Safetensors(mtpDir, mc.Weights().Arch)
			if err != nil {
				_ = mc.Close()
				t.Fatalf("LoadQwen35Safetensors: %v", err)
			}
			defer w.Close()

			rd, err := mr.AttachMTPDrafter(w)
			if err != nil {
				_ = mc.Close()
				t.Fatalf("AttachMTPDrafter: %v", err)
			}
			if rd.DeviceBytes() <= 0 {
				_ = mc.Close()
				t.Fatalf("DeviceBytes() = %d, want > 0", rd.DeviceBytes())
			}

			hidden, vocab := mc.Weights().Arch.HiddenDim, mc.Weights().Arch.VocabSize
			mkRows := func(n, seed int) [][]float32 {
				out := make([][]float32, n)
				for i := range n {
					row := make([]float32, hidden)
					for j := range hidden {
						row[j] = float32(((i*13+j*7+seed)%23)-11) * 0.05
					}
					out[i] = row
				}
				return out
			}

			// Grow mid-turn across the 64-position initial KV block boundary:
			// step 60 rows, then 10 more rows -> must preserve rows [0..59] during KV grow.
			e70, h70 := mkRows(70, 5), mkRows(70, 6)
			if _, err := rd.StepArgmax(e70[:60], h70[:60], 0); err != nil {
				t.Fatalf("StepArgmax(M=60): %v", err)
			}
			idSplit, err := rd.StepArgmax(e70[60:], h70[60:], 60)
			if err != nil {
				t.Fatalf("StepArgmax(M=10 across grow): %v", err)
			}

			// Reset and run all 70 rows in one chunked call: must match the split-across-grow run.
			rd.Reset()
			if rd.Pos() != 0 {
				t.Fatalf("after Reset: pos=%d, want 0", rd.Pos())
			}
			idChunk, err := rd.StepArgmax(e70, h70, 0)
			if err != nil {
				t.Fatalf("StepArgmax(M=70): %v", err)
			}
			if idChunk < 0 || idChunk >= vocab || rd.Pos() != 70 {
				t.Fatalf("after M=70: id=%d pos=%d", idChunk, rd.Pos())
			}
			if idChunk != idSplit {
				t.Fatalf("mid-turn KV grow changed output: split=%d chunk=%d", idSplit, idChunk)
			}

			id2, err := rd.StepArgmax(mkRows(2, 3), mkRows(2, 4), 70)
			if err != nil {
				t.Fatalf("StepArgmax(M=2): %v", err)
			}
			if id2 < 0 || id2 >= vocab || rd.Pos() != 72 {
				t.Fatalf("after M=2: id=%d pos=%d", id2, rd.Pos())
			}

			// Truncate back to 70 and replay M=2: must match identically.
			rd.Truncate(70)
			if rd.Pos() != 70 {
				t.Fatalf("after Truncate(70): pos=%d", rd.Pos())
			}
			id2b, err := rd.StepArgmax(mkRows(2, 3), mkRows(2, 4), 70)
			if err != nil || id2b != id2 {
				t.Fatalf("replay M=2 mismatch: got (%d, %v), want %d", id2b, err, id2)
			}

			// Reset and force KV growth past current capacity on a new turn.
			bytesBeforeGrow := rd.DeviceBytes()
			rd.Reset()
			if _, err := rd.StepArgmax(mkRows(10, 9), mkRows(10, 10), 700); err != nil {
				t.Fatalf("StepArgmax with KV growth: %v", err)
			}
			if rd.DeviceBytes() <= bytesBeforeGrow {
				t.Fatalf("expected DeviceBytes to reflect grown KV cache: before=%d after=%d", bytesBeforeGrow, rd.DeviceBytes())
			}

			// Exceeding metalCtxCapMax must return ErrMTPSpanLimit cleanly.
			if _, err := rd.StepArgmax(mkRows(1, 1), mkRows(1, 2), metalCtxCapMax); !errors.Is(err, dresident.ErrMTPSpanLimit) {
				t.Fatalf("over-span error = %v, want ErrMTPSpanLimit", err)
			}

			if err := mc.Close(); err != nil {
				t.Fatalf("Close: %v", err)
			}
			if nb, no := dev.LedgerLen(); nb != 0 || no != 0 {
				t.Fatalf("after Close: LedgerLen = (%d, %d), want (0, 0)", nb, no)
			}
		})
	}
}

// TestMetalMTP_bitIdenticalGreedy verifies 100% bit-exact greedy token output AND final Gated
// DeltaNet conv/state snapshots versus plain L=1 decode across qwen35-tiny, qwen3next-tiny, and
// dense qwen3_5-tiny under real MTP weights, scripted alt/all_accept/all_reject, early exit after
// FoldVerified, warm-KV reuse, and MTP->MTP multi-turn.
func TestMetalMTP_bitIdenticalGreedy(t *testing.T) {
	fixtures := []struct {
		name, path string
	}{
		{"qwen35-tiny", filepath.Join("../../testdata/qwen35-tiny")},
		{"qwen3next-tiny", filepath.Join("../../testdata/qwen3next-tiny")},
		{"qwen3_5-dense-tiny", filepath.Join("../../decoder/testdata/qwen3_5-tiny")},
	}
	for _, fx := range fixtures {
		for _, kv := range []string{"f16", "f32"} {
			t.Run(fx.name+"/kv="+kv, func(t *testing.T) {
				mc, mr := loadMetalMTPFixture(t, fx.path, kv, 256, true)
				dev := mr.r.d
				defer func() {
					_ = mc.Close()
					if nb, no := dev.LedgerLen(); nb != 0 || no != 0 {
						t.Errorf("after Close: LedgerLen = (%d, %d), want (0, 0)", nb, no)
					}
				}()

				if !mr.RecurrentSpecAvailable() {
					t.Fatalf("RecurrentSpecAvailable() = false on %s kv=%s", fx.name, kv)
				}
				_, _, _, _, _, _, vocab := mc.Dims()

				mtpDir := t.TempDir()
				writeSyntheticQwen35MTP(t, mtpDir, mc)
				w, err := mtp.LoadQwen35Safetensors(mtpDir, mc.Weights().Arch)
				if err != nil {
					t.Fatalf("LoadQwen35Safetensors: %v", err)
				}
				defer w.Close()

				spec, err := decoder.NewMTPSpec(mc, w)
				if err != nil {
					t.Fatalf("NewMTPSpec: %v", err)
				}
				if spec.DeviceBytes() <= 0 {
					t.Fatalf("DeviceBytes = %d, want > 0", spec.DeviceBytes())
				}

				const maxNew = 24
				prompts := [][]int{mtpIDsFor(8, 7, vocab), mtpIDsFor(15, 13, vocab)}
				for pi, prompt := range prompts {
					want, _ := mtpPlainGreedy(t, mc, mr, prompt, maxNew, true)
					plainState := mtpDNSnapshot(mr.r)

					// 1. Real GPU MTP head.
					got, st, err := spec.Generate(context.Background(), prompt, decoder.MTPSpecOptions{MaxTokens: maxNew})
					if err != nil {
						t.Fatalf("prompt %d real MTP Generate: %v", pi, err)
					}
					if at := mtpDiverge(got, want); at >= 0 {
						t.Fatalf("prompt %d real MTP diverged at token %d:\n got  %v\n want %v", pi, at, got, want)
					}
					if dd := mtpSnapDiff(plainState, mtpDNSnapshot(mr.r)); dd != "" {
						t.Fatalf("prompt %d real MTP final GDN state differs from plain L=1: %s", pi, dd)
					}
					if st.Rounds == 0 || st.Drafted == 0 {
						t.Fatalf("prompt %d real MTP stats empty: %+v", pi, st)
					}

					// 2. Scripted alternating accept (keep=2) & reject (keep=1), all_accept, all_reject.
					for _, mode := range []string{"alt", "all_accept", "all_reject"} {
						sd := &scriptedMetalMTPDrafter{oracle: want, promptLen: len(prompt), vocab: vocab, mode: mode}
						ss, err := decoder.NewMTPSpecWithDrafter(mc, sd)
						if err != nil {
							t.Fatalf("NewMTPSpecWithDrafter: %v", err)
						}
						gotS, stS, err := ss.Generate(context.Background(), prompt, decoder.MTPSpecOptions{MaxTokens: maxNew})
						if err != nil {
							t.Fatalf("prompt %d mode=%s Generate: %v", pi, mode, err)
						}
						if at := mtpDiverge(gotS, want); at >= 0 {
							t.Fatalf("prompt %d mode=%s diverged at token %d:\n got  %v\n want %v", pi, mode, at, gotS, want)
						}
						if dd := mtpSnapDiff(plainState, mtpDNSnapshot(mr.r)); dd != "" {
							t.Fatalf("prompt %d mode=%s final GDN state differs from plain L=1: %s", pi, mode, dd)
						}
						switch mode {
						case "alt":
							if stS.Accepted == 0 || stS.Accepted == stS.Drafted {
								t.Fatalf("prompt %d mode=alt expected both accepts and rejects, got %+v", pi, stS)
							}
						case "all_accept":
							if stS.Accepted != stS.Drafted || stS.Accepted == 0 {
								t.Fatalf("prompt %d mode=all_accept expected 100%% accept, got %+v", pi, stS)
							}
						case "all_reject":
							if stS.Accepted != 0 || stS.Drafted == 0 {
								t.Fatalf("prompt %d mode=all_reject expected 0 accept, got %+v", pi, stS)
							}
						}
					}
				}

				// 3. Early exit after FoldVerified must flush/drop cleanly so the next turn stays exact.
				prompt := prompts[0]
				want, _ := mtpPlainGreedy(t, mc, mr, prompt, maxNew, true)
				plainState := mtpDNSnapshot(mr.r)
				emits := 0
				if _, _, err := spec.Generate(context.Background(), prompt, decoder.MTPSpecOptions{
					MaxTokens: maxNew,
					Emit:      func([]int) bool { emits++; return emits < 2 },
				}); err != nil {
					t.Fatalf("early-exit Generate: %v", err)
				}
				gotAfter, _, err := spec.Generate(context.Background(), prompt, decoder.MTPSpecOptions{MaxTokens: maxNew})
				if err != nil {
					t.Fatalf("turn after early exit: %v", err)
				}
				if at := mtpDiverge(gotAfter, want); at >= 0 {
					t.Fatalf("turn after early exit diverged at %d", at)
				}
				if dd := mtpSnapDiff(plainState, mtpDNSnapshot(mr.r)); dd != "" {
					t.Fatalf("state after early exit differs: %s", dd)
				}

				// 4. Subsequent plain turn AND subsequent MTP turn extending the MTP turn must match cold L=1.
				promptB := append(slices.Concat(prompt, gotAfter), mtpIDsFor(4, 91, vocab)...)
				warmB, gen := mtpPlainGreedy(t, mc, mr, promptB, 12, false)
				if gen.PrefillReused != len(prompt)+len(gotAfter) {
					t.Errorf("warm turn reused %d tokens, want %d", gen.PrefillReused, len(prompt)+len(gotAfter))
				}
				coldB, coldGen := mtpPlainGreedy(t, mc, mr, promptB, 12, true)
				if coldGen.PrefillReused != 0 {
					t.Errorf("cold turn reused %d tokens, want 0", coldGen.PrefillReused)
				}
				if at := mtpDiverge(warmB, coldB); at >= 0 {
					t.Fatalf("warm turn after MTP diverged from cold at token %d", at)
				}
				// MTP -> MTP multi-turn on the same resident.
				if _, _, err := spec.Generate(context.Background(), prompt, decoder.MTPSpecOptions{MaxTokens: maxNew}); err != nil {
					t.Fatalf("MTP turn 1: %v", err)
				}
				gotMTP2, _, err := spec.Generate(context.Background(), promptB, decoder.MTPSpecOptions{MaxTokens: 12})
				if err != nil {
					t.Fatalf("MTP turn 2: %v", err)
				}
				if at := mtpDiverge(gotMTP2, coldB); at >= 0 {
					t.Fatalf("MTP turn 2 diverged from cold L=1 at token %d", at)
				}
			})
		}
	}
}

// TestMetalMTP_plantedBugsCaught proves that planted defects (skipping conv1d fold or letting
// verify mutate live Gated DeltaNet state) are caught loudly by the Tier-0 bit-identity check.
func TestMetalMTP_plantedBugsCaught(t *testing.T) {
	fx := filepath.Join("../../testdata/qwen35-tiny")
	mc, mr := loadMetalMTPFixture(t, fx, "f32", 256, true)
	dev := mr.r.d
	defer func() {
		_ = mc.Close()
		if nb, no := dev.LedgerLen(); nb != 0 || no != 0 {
			t.Errorf("after Close: LedgerLen = (%d, %d), want (0, 0)", nb, no)
		}
	}()
	_, _, _, _, _, _, vocab := mc.Dims()

	const maxNew = 24
	prompt := mtpIDsFor(10, 7, vocab)
	want, _ := mtpPlainGreedy(t, mc, mr, prompt, maxNew, true)
	plainState := mtpDNSnapshot(mr.r)

	for _, p := range []struct {
		name  string
		apply func(on bool)
	}{
		{"P1-fold-skips-conv", func(on bool) { mr.r.dnSpecPlantFoldSkipsConv = on }},
		{"P2-verify-writes-state", func(on bool) { mr.r.dnSpecPlantVerifyWritesState = on }},
	} {
		caught := false
		func() {
			p.apply(true)
			defer p.apply(false)
			sd := &scriptedMetalMTPDrafter{oracle: want, promptLen: len(prompt), vocab: vocab, mode: "alt"}
			ss, err := decoder.NewMTPSpecWithDrafter(mc, sd)
			if err != nil {
				t.Fatalf("NewMTPSpecWithDrafter: %v", err)
			}
			got, _, err := ss.Generate(context.Background(), prompt, decoder.MTPSpecOptions{MaxTokens: maxNew})
			if err != nil {
				t.Fatalf("plant %s Generate: %v", p.name, err)
			}
			at := mtpDiverge(got, want)
			dd := mtpSnapDiff(plainState, mtpDNSnapshot(mr.r))
			if at >= 0 || dd != "" {
				caught = true
				t.Logf("plant %s caught [expected]: token_diverge=%d state_diff=%q", p.name, at, dd)
			}
		}()
		if !caught {
			t.Errorf("plant %s passed undetected: Tier-0 gate failed to catch dirty state", p.name)
		}
	}
}

type syntheticMTPWeights struct {
	geo               dresident.MTPGeometry
	preEmb, preHidden []float32
	fc                linalg.WeightMat
	layer             dresident.MTPLayerWeights
	finalNorm         []float32
	q, k, v, o        linalg.WeightMat
	gate, up, down    linalg.WeightMat
}

func (w *syntheticMTPWeights) MTPGeometry() dresident.MTPGeometry  { return w.geo }
func (w *syntheticMTPWeights) MTPPreFCNorms() (emb, hid []float32) { return w.preEmb, w.preHidden }
func (w *syntheticMTPWeights) MTPFC() *linalg.WeightMat            { return &w.fc }
func (w *syntheticMTPWeights) MTPLayer() dresident.MTPLayerWeights { return w.layer }
func (w *syntheticMTPWeights) MTPFinalNorm() []float32             { return w.finalNorm }

func makeSyntheticMTPWeights(m *decoder.Model, gated, qkNorm bool) *syntheticMTPWeights {
	a := m.Weights().Arch
	h, hd, nH, nKV := a.HiddenDim, a.HeadDim, a.NumHeads, a.NumKVHeads
	inter := a.IntermediateDim
	if inter <= 0 {
		inter = max(h, 32)
	}
	rot := a.RotaryDim
	if rot <= 0 {
		rot = hd
	}
	half := rot / 2
	invFreq := make([]float64, half)
	for d := range half {
		invFreq[d] = 1.0 / math.Pow(10000.0, float64(2*d)/float64(rot))
	}
	seed := 1
	vec := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(((i*17+seed*11)%29)-14) * 0.02
		}
		seed++
		return out
	}
	mat := func(rows, cols int) linalg.WeightMat {
		return linalg.WrapF32(vec(rows*cols), rows, cols)
	}
	qRows := nH * hd
	if gated {
		qRows = 2 * nH * hd
	}
	w := &syntheticMTPWeights{
		geo: dresident.MTPGeometry{
			Hidden:       h,
			NumHeads:     nH,
			NumKVHeads:   nKV,
			HeadDim:      hd,
			RotaryDim:    rot,
			Intermediate: inter,
			NormEps:      a.NormEps,
			RMSAddOne:    false,
			GatedAttn:    gated,
			InvFreq:      invFreq,
		},
		preEmb:    vec(h),
		preHidden: vec(h),
		fc:        mat(h, 2*h),
		q:         mat(qRows, h),
		k:         mat(nKV*hd, h),
		v:         mat(nKV*hd, h),
		o:         mat(h, nH*hd),
		gate:      mat(inter, h),
		up:        mat(inter, h),
		down:      mat(h, inter),
		finalNorm: vec(h),
	}
	w.layer = dresident.MTPLayerWeights{
		InputNorm:    vec(h),
		Q:            &w.q,
		K:            &w.k,
		V:            &w.v,
		O:            &w.o,
		PostAttnNorm: vec(h),
		Gate:         &w.gate,
		Up:           &w.up,
		Down:         &w.down,
	}
	if qkNorm {
		w.layer.QNorm = vec(hd)
		w.layer.KNorm = vec(hd)
	}
	return w
}

func writeSyntheticTinyLlama(t *testing.T, dir string, vocab int) {
	t.Helper()
	const (
		h     = 64
		nH    = 4
		nKV   = 2
		hd    = 16
		inter = 128
		nL    = 2
	)
	cfg := fmt.Sprintf(`{
  "architectures": ["LlamaForCausalLM"],
  "attention_bias": false,
  "bos_token_id": 1,
  "eos_token_id": 2,
  "head_dim": %d,
  "hidden_act": "silu",
  "hidden_size": %d,
  "intermediate_size": %d,
  "max_position_embeddings": 128,
  "mlp_bias": false,
  "model_type": "llama",
  "num_attention_heads": %d,
  "num_hidden_layers": %d,
  "num_key_value_heads": %d,
  "rms_norm_eps": 1e-5,
  "rope_theta": 10000.0,
  "tie_word_embeddings": false,
  "vocab_size": %d
}`, hd, h, inter, nH, nL, nKV, vocab)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfg), 0o644); err != nil {
		t.Fatalf("write config.json: %v", err)
	}

	type entry struct {
		name  string
		shape []int
		data  []float32
	}
	var entries []entry
	seed := 3
	add := func(name string, shape ...int) {
		n := 1
		for _, d := range shape {
			n *= d
		}
		data := make([]float32, n)
		for i := range data {
			data[i] = float32(((i*13+seed*19)%31)-15) * 0.025
		}
		seed++
		entries = append(entries, entry{name: name, shape: shape, data: data})
	}
	add("model.embed_tokens.weight", vocab, h)
	for l := range nL {
		lp := fmt.Sprintf("model.layers.%d.", l)
		add(lp+"input_layernorm.weight", h)
		add(lp+"self_attn.q_proj.weight", nH*hd, h)
		add(lp+"self_attn.k_proj.weight", nKV*hd, h)
		add(lp+"self_attn.v_proj.weight", nKV*hd, h)
		add(lp+"self_attn.o_proj.weight", h, nH*hd)
		add(lp+"post_attention_layernorm.weight", h)
		add(lp+"mlp.gate_proj.weight", inter, h)
		add(lp+"mlp.up_proj.weight", inter, h)
		add(lp+"mlp.down_proj.weight", h, inter)
	}
	add("model.norm.weight", h)
	add("lm_head.weight", vocab, h)

	header := make(map[string]any, len(entries))
	offset := 0
	for _, e := range entries {
		nbytes := len(e.data) * 4
		header[e.name] = map[string]any{
			"dtype":        "F32",
			"shape":        e.shape,
			"data_offsets": [2]int{offset, offset + nbytes},
		}
		offset += nbytes
	}
	hdrBytes, err := json.Marshal(header)
	if err != nil {
		t.Fatalf("marshal llama header: %v", err)
	}
	buf := make([]byte, 8+len(hdrBytes)+offset)
	binary.LittleEndian.PutUint64(buf[:8], uint64(len(hdrBytes)))
	copy(buf[8:], hdrBytes)
	pos := 8 + len(hdrBytes)
	for _, e := range entries {
		for _, v := range e.data {
			binary.LittleEndian.PutUint32(buf[pos:pos+4], math.Float32bits(v))
			pos += 4
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), buf, 0o644); err != nil {
		t.Fatalf("write llama safetensors: %v", err)
	}
}

// TestMetalMTP_pureAttentionAndNonMod8Vocab exercises pure-attention (Fold == nil, non-recurrent)
// end-to-end MTPSpec via captured PrefillLastNArgmax (batch.go) AND the V%8 != 0 argmax fallback
// (pGemvW8 + pArgRowsPart + pArgFinish) in both forwardVerifyArgmax and residentMTP.
func TestMetalMTP_pureAttentionAndNonMod8Vocab(t *testing.T) {
	nonMod8Dir := t.TempDir()
	writeSyntheticTinyLlama(t, nonMod8Dir, 250)

	cases := []struct {
		name  string
		dir   string
		gated bool
	}{
		{"llama-tiny-mod8", filepath.Join("../../testdata/llama-tiny"), false},
		{"llama-tiny-vocab250-nonmod8", nonMod8Dir, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mc, mr := loadMetalMTPFixture(t, tc.dir, "f16", 128, true)
			dev := mr.r.d
			defer func() {
				_ = mc.Close()
				if nb, no := dev.LedgerLen(); nb != 0 || no != 0 {
					t.Errorf("after Close: LedgerLen = (%d, %d), want (0, 0)", nb, no)
				}
			}()

			if mr.RecurrentSpecAvailable() {
				t.Fatalf("expected non-recurrent fixture (RecurrentSpecAvailable=false), got true")
			}
			if !mr.DrafterHostAvailable() || !mr.MTPHostAvailable() {
				t.Fatalf("expected DrafterHostAvailable && MTPHostAvailable on %s", tc.name)
			}

			w := makeSyntheticMTPWeights(mc, tc.gated, tc.gated)
			rd, err := mr.AttachMTPDrafter(w)
			if err != nil {
				t.Fatalf("AttachMTPDrafter: %v", err)
			}
			rmtp := rd.(*residentMTP)
			hidden, vocab := mc.Weights().Arch.HiddenDim, mc.Weights().Arch.VocabSize

			// Check StepArgmax vs stepLogits agreement on the non-mod-8 and mod-8 LM head paths.
			mkRows := func(n, seed int) [][]float32 {
				out := make([][]float32, n)
				for i := range n {
					row := make([]float32, hidden)
					for j := range hidden {
						row[j] = float32(((i*11+j*7+seed)%23)-11) * 0.04
					}
					out[i] = row
				}
				return out
			}
			idL, _, err := rmtp.stepLogits(mkRows(3, 1), mkRows(3, 2), 0)
			if err != nil {
				t.Fatalf("stepLogits: %v", err)
			}
			rmtp.Reset()
			idA, err := rmtp.StepArgmax(mkRows(3, 1), mkRows(3, 2), 0)
			if err != nil || idA != idL {
				t.Fatalf("StepArgmax=%d err=%v != stepLogits=%d", idA, err, idL)
			}
			rmtp.Reset()

			const maxNew = 20
			prompt := mtpIDsFor(10, 5, vocab)
			want, _ := mtpPlainGreedy(t, mc, mr, prompt, maxNew, true)

			// Real GPU MTP on pure-attention target (exercises captured PrefillLastNArgmax).
			spec, err := decoder.NewMTPSpecWithDrafter(mc, rd)
			if err != nil {
				t.Fatalf("NewMTPSpecWithDrafter(real): %v", err)
			}
			got, st, err := spec.Generate(context.Background(), prompt, decoder.MTPSpecOptions{MaxTokens: maxNew})
			if err != nil {
				t.Fatalf("real MTP Generate: %v", err)
			}
			if at := mtpDiverge(got, want); at >= 0 {
				t.Fatalf("real MTP diverged at %d:\n got  %v\n want %v", at, got, want)
			}
			if st.Rounds == 0 || st.Drafted == 0 {
				t.Fatalf("empty stats: %+v", st)
			}

			// Scripted alt accept/reject on pure-attention target.
			sd := &scriptedMetalMTPDrafter{oracle: want, promptLen: len(prompt), vocab: vocab, mode: "alt"}
			ss, err := decoder.NewMTPSpecWithDrafter(mc, sd)
			if err != nil {
				t.Fatalf("NewMTPSpecWithDrafter(alt): %v", err)
			}
			gotAlt, stAlt, err := ss.Generate(context.Background(), prompt, decoder.MTPSpecOptions{MaxTokens: maxNew})
			if err != nil {
				t.Fatalf("scripted alt Generate: %v", err)
			}
			if at := mtpDiverge(gotAlt, want); at >= 0 {
				t.Fatalf("scripted alt diverged at %d:\n got  %v\n want %v", at, gotAlt, want)
			}
			if stAlt.Accepted == 0 || stAlt.Accepted == stAlt.Drafted {
				t.Fatalf("expected mixed accept/reject, got %+v", stAlt)
			}
		})
	}
}

// TestMetalMTP_guardsAndFoldHygiene pins availability/geometry refusals, exact-attention suppression
// of canUseAttnFAAt, stale avail clearing across Forward/useKVSlot/forwardMultiOut, and ckptSlot
// invalidation when PrefillSeedArgmax resets a slot at startPos == 0.
func TestMetalMTP_guardsAndFoldHygiene(t *testing.T) {
	t.Run("availability-and-geometry-refusals", func(t *testing.T) {
		mc, mr := loadMetalMTPFixture(t, filepath.Join("../../testdata/qwen35-tiny"), "f16", 128, true)
		dev := mr.r.d
		defer func() {
			_ = mc.Close()
			if nb, no := dev.LedgerLen(); nb != 0 || no != 0 {
				t.Errorf("after Close: LedgerLen = (%d, %d), want (0, 0)", nb, no)
			}
		}()
		r := mr.r

		// MTPHostAvailable refusals.
		r.attnSoftcap = 50
		if mr.MTPHostAvailable() {
			t.Error("MTPHostAvailable() = true with attnSoftcap != 0")
		}
		r.attnSoftcap = 0

		r.finalSoftcap = 30
		if mr.MTPHostAvailable() || mr.DrafterHostAvailable() {
			t.Error("MTPHostAvailable/DrafterHostAvailable = true with finalSoftcap > 0")
		}
		if err := mr.SetBatchedCapture([]int{0}); err == nil {
			t.Error("SetBatchedCapture succeeded when DrafterHostAvailable() = false")
		}
		r.finalSoftcap = 0

		r.logitScale = 0.5
		if mr.MTPHostAvailable() || mr.DrafterHostAvailable() {
			t.Error("MTPHostAvailable/DrafterHostAvailable = true with logitScale != 1")
		}
		r.logitScale = 0

		r.q4kLane = true
		if mr.MTPHostAvailable() {
			t.Error("MTPHostAvailable() = true with q4kLane")
		}
		r.q4kLane = false

		r.pleP = 8
		if mr.DrafterHostAvailable() {
			t.Error("DrafterHostAvailable() = true with pleP > 0")
		}
		if err := mr.SetBatchedCapture([]int{0}); err == nil {
			t.Error("SetBatchedCapture succeeded with pleP > 0")
		}
		r.pleP = 0

		// RecurrentSpecAvailable refusals.
		origK, origHK := r.dnet.convK, r.dnet.hk
		r.dnet.convK = 6
		if mr.RecurrentSpecAvailable() {
			t.Error("RecurrentSpecAvailable() = true with convK = 6")
		}
		r.dnet.convK = origK

		r.dnet.hk = 256
		if mr.RecurrentSpecAvailable() {
			t.Error("RecurrentSpecAvailable() = true with hk = 256")
		}
		r.dnet.hk = origHK

		// AttachMTPDrafter geometry refusals.
		badRot := makeSyntheticMTPWeights(mc, true, true)
		badRot.geo.InvFreq = make([]float64, badRot.geo.HeadDim/2+1)
		if _, err := mr.AttachMTPDrafter(badRot); err == nil {
			t.Error("AttachMTPDrafter accepted 2*len(InvFreq) > HeadDim")
		}
		badHD := makeSyntheticMTPWeights(mc, false, false)
		badHD.geo.HeadDim = 516
		if _, err := mr.AttachMTPDrafter(badHD); err == nil {
			t.Error("AttachMTPDrafter accepted HeadDim > 512")
		}
	})

	t.Run("canUseAttnFAAt-under-EnterExactAttention", func(t *testing.T) {
		fx := filepath.Join("../../testdata/llama-attnfa-tiny")
		mc, mr := loadMetalMTPFixture(t, fx, "f16", 2048, true)
		dev := mr.r.d
		defer func() {
			_ = mc.Close()
			if nb, no := dev.LedgerLen(); nb != 0 || no != 0 {
				t.Errorf("after Close: LedgerLen = (%d, %d), want (0, 0)", nb, no)
			}
		}()
		r := mr.r
		if !r.canUseAttnFAAt(0, attnFADepthFloor) {
			t.Fatalf("expected canUseAttnFAAt(0, %d) = true on llama-attnfa-tiny", attnFADepthFloor)
		}
		leave1 := mr.EnterExactAttention()
		if r.canUseAttnFAAt(0, attnFADepthFloor) {
			t.Error("canUseAttnFAAt = true inside EnterExactAttention scope")
		}
		leave2 := mr.EnterExactAttention()
		leave1()
		leave1() // idempotent double-leave must not decrement twice
		if r.canUseAttnFAAt(0, attnFADepthFloor) {
			t.Error("canUseAttnFAAt restored early while nested scope still active")
		}
		leave2()
		if !r.canUseAttnFAAt(0, attnFADepthFloor) {
			t.Error("canUseAttnFAAt not restored after outer leave()")
		}
	})

	t.Run("stale-avail-and-ckptSlot-hygiene", func(t *testing.T) {
		requireMetalDevice(t)
		fx := filepath.Join("../../testdata/qwen35-tiny")
		if !hasFixtureWeights(fx) {
			t.Skipf("no fixture at %s", fx)
		}
		registerMTPTestBackend()
		mtpTestMu.Lock()
		mtpTestBuilt = nil
		mc, err := decoder.Load(fx, decoder.Options{
			Backend:         "metal-mtp-test",
			Quant:           "int4",
			ResidentContext: 128,
			ResidentKVSlots: 2,
			KVPrecision:     "f16",
			ExactPrefill:    true,
		})
		mr := mtpTestBuilt
		mtpTestMu.Unlock()
		if err != nil {
			t.Fatalf("load 2-slot qwen35-tiny: %v", err)
		}
		dev := mr.r.d
		defer func() {
			_ = mc.Close()
			if nb, no := dev.LedgerLen(); nb != 0 || no != 0 {
				t.Errorf("after Close: LedgerLen = (%d, %d), want (0, 0)", nb, no)
			}
		}()

		if err := mr.PrepareRecurrentSpec(2); err != nil {
			t.Fatalf("PrepareRecurrentSpec: %v", err)
		}
		hidden := mc.Weights().Arch.HiddenDim
		emb := make([]float32, hidden)
		for i := range emb {
			emb[i] = float32((i%7)-3) * 0.05
		}

		// 1. Save recurrent checkpoint, then PrefillSeedArgmax at startPos == 0 must invalidate ckptSlot.
		if _, err := mr.PrefillSeedArgmax([][]float32{emb}, 0); err != nil {
			t.Fatalf("seed 0: %v", err)
		}
		if mr.RecurrentCheckpointBytes() > 0 {
			if err := mr.SaveRecurrentCheckpoint(); err != nil {
				t.Fatalf("SaveRecurrentCheckpoint: %v", err)
			}
			if !mr.RecurrentCheckpointHeld(0) {
				t.Fatal("expected RecurrentCheckpointHeld(0) = true after Save")
			}
			if _, err := mr.PrefillSeedArgmax([][]float32{emb}, 0); err != nil {
				t.Fatalf("seed reset 0: %v", err)
			}
			if mr.RecurrentCheckpointHeld(0) {
				t.Error("PrefillSeedArgmax(startPos=0) failed to invalidate ckptSlot")
			}
		}

		// 2. Verify leaves avail=2; Forward must clear stale avail so FoldVerified(1) fails.
		if _, err := mr.VerifyLastNArgmax([][]float32{emb, emb}, 1); err != nil {
			t.Fatalf("VerifyLastNArgmax: %v", err)
		}
		if mr.r.dnSpec.avail != 2 {
			t.Fatalf("avail = %d, want 2", mr.r.dnSpec.avail)
		}
		if _, err := mr.Forward(emb, 1); err != nil {
			t.Fatalf("Forward: %v", err)
		}
		if err := mr.FoldVerified(1); err == nil {
			t.Error("FoldVerified(1) succeeded after Forward cleared state")
		}

		// 3. Verify leaves avail=2; useKVSlot(1) must clear stale avail so FoldVerified(1) fails on slot 1.
		if _, err := mr.VerifyLastNArgmax([][]float32{emb, emb}, 2); err != nil {
			t.Fatalf("VerifyLastNArgmax before slot switch: %v", err)
		}
		if err := mr.UseKVSlot(1); err != nil {
			t.Fatalf("UseKVSlot(1): %v", err)
		}
		if err := mr.FoldVerified(1); err == nil {
			t.Error("FoldVerified(1) succeeded after UseKVSlot switched slots")
		}
		if err := mr.UseKVSlot(0); err != nil {
			t.Fatalf("UseKVSlot(0): %v", err)
		}

		// 4. Verify + FoldVerified(1) pending; forwardMultiOut (if batched step enabled) flushes & clears avail.
		if mr.r.batch != nil {
			if _, err := mr.VerifyLastNArgmax([][]float32{emb, emb}, 2); err != nil {
				t.Fatalf("VerifyLastNArgmax before StepBatch: %v", err)
			}
			if err := mr.FoldVerified(1); err != nil {
				t.Fatalf("FoldVerified(1): %v", err)
			}
			if _, err := mr.StepBatch([]dresident.BatchSeq{{Slot: 0, Pos: 3, Emb: emb}, {Slot: 1, Pos: 0, Emb: emb}}); err != nil {
				t.Fatalf("StepBatch: %v", err)
			}
			if mr.r.dnSpec.pend != 0 || mr.r.dnSpec.avail != 0 {
				t.Errorf("after StepBatch: pend=%d avail=%d, want 0, 0", mr.r.dnSpec.pend, mr.r.dnSpec.avail)
			}
		}
	})
}
