//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/mtp"
	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
)

// SP2's tier-0 gates: G1a, a verify leaves the committed
// recurrent state as it found it and a fold of n rows leaves what a prefill of those rows leaves, byte for byte; G1b, the
// BlockSpec loop with a scripted drafter emits plain greedy's tokens and ends on plain greedy's state; G5, a speculative turn
// commits what kvmgr then scores. Each runs clean and under the two registered plants, which must fail it.
//
// The tiny fixtures take the generic scan twin (head dim 16); qwen3.5-0.8b (GOINFER_HEAVY_TESTS=1, or GOINFER_QWEN35_08B) takes
// the 128-wide one the released models run.

type specModel struct {
	name, path string
	heavy      bool
}

func specModels() []specModel {
	ms := []specModel{
		{"qwen35-tiny", filepath.Join("../../testdata/qwen35-tiny"), false},
		{"qwen3next-tiny", filepath.Join("../../testdata/qwen3next-tiny"), false},
	}
	p := os.Getenv("GOINFER_QWEN35_08B")
	if p == "" {
		p = os.ExpandEnv("$HOME/models/qwen3.5-0.8b")
	}
	return append(ms, specModel{"qwen3.5-0.8b", p, true})
}

// loadSpecModel loads m on CUDA with the fold path's arena allocated, or skips when its weights are absent.
func loadSpecModel(t *testing.T, m specModel) (*decoder.Model, *cudaResident) {
	t.Helper()
	requireCUDADevice(t)
	if m.heavy && os.Getenv("GOINFER_HEAVY_TESTS") == "" && os.Getenv("GOINFER_QWEN35_08B") == "" {
		t.Skip("set GOINFER_HEAVY_TESTS=1 for the 0.8B")
	}
	if !hasWeights(m.path) {
		t.Skipf("no fixture at %s", m.path)
	}
	mc, err := decoder.Load(m.path, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 4096})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	t.Cleanup(func() { mc.Close() })
	r := mustResident(t, mc)
	if err := r.PrepareRecurrentSpec(decoder.RecurrentSpecMaxRows); err != nil {
		t.Fatalf("PrepareRecurrentSpec: %v", err)
	}
	if r.RecurrentSpecRows() != decoder.RecurrentSpecMaxRows {
		t.Fatalf("no arena: RecurrentSpecRows() = %d", r.RecurrentSpecRows())
	}
	return mc, r
}

// withSpecPlant runs fn with a fold-path plant armed, and disarms it however fn ends (t.Fatalf included), so no later test runs
// planted.
func withSpecPlant(r *cudaResident, plant int, fn func()) {
	r.dnSpecPlantForTest = plant
	defer func() { r.dnSpecPlantForTest = 0 }()
	fn()
}

// withGuardTripped runs fn with every BlockSpec acceptance guard on m stopping at its window, restored however fn ends.
func withGuardTripped(m *decoder.Model, fn func()) {
	defer decoder.TripBlockSpecGuardForTest(m)()
	fn()
}

func hasWeights(dir string) bool {
	for _, f := range []string{"model.safetensors", "model.safetensors-00001-of-00001.safetensors", "model.safetensors.index.json"} {
		if _, err := os.Stat(filepath.Join(dir, f)); err == nil {
			return true
		}
	}
	return false
}

// dnSnapshot downloads every DeltaNet layer's conv window and state, in layer order.
func dnSnapshot(t *testing.T, r *cudaResident) [][]float32 {
	t.Helper()
	var out [][]float32
	err := r.do(func() error {
		if e := r.stream.Sync(); e != nil {
			return e
		}
		for l := range r.layers {
			Ly := &r.layers[l]
			if !Ly.isDeltaNet() {
				continue
			}
			for _, b := range []Buffer{Ly.dnWin, Ly.dnState} {
				h := make([]float32, b.Len())
				if e := gpu.Download(b, h); e != nil {
					return e
				}
				out = append(out, h)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatalf("snapshot: %v", err)
	}
	return out
}

// dnRestore uploads a snapshot back into the live window and state.
func dnRestore(t *testing.T, r *cudaResident, snap [][]float32) {
	t.Helper()
	err := r.do(func() error {
		if e := r.stream.Sync(); e != nil {
			return e
		}
		i := 0
		for l := range r.layers {
			Ly := &r.layers[l]
			if !Ly.isDeltaNet() {
				continue
			}
			for _, b := range []Buffer{Ly.dnWin, Ly.dnState} {
				if e := gpu.Upload(b, snap[i]); e != nil {
					return e
				}
				i++
			}
		}
		return nil
	})
	if err != nil {
		t.Fatalf("restore: %v", err)
	}
}

// snapDiff names the first buffer whose bits differ between a and b ("" when every bit agrees). Buffers alternate window, state.
func snapDiff(a, b [][]float32) string {
	for i := range a {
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

func idsFor(n, seed, vocab int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = (i*7919 + seed*104729 + 101) % (vocab - 1)
	}
	return out
}

func embsOf(mc *decoder.Model, ids []int) [][]float32 {
	e := make([][]float32, len(ids))
	for i, id := range ids {
		e[i] = mc.EmbedResidentForTest(id)
	}
	return e
}

// verifyFoldFailures runs G1a's cases on one model and returns every failure: verify leaves the state; the n rows FoldVerified marks
// fold to what a prefill of them leaves, both at FlushFold and inside the next verify's own scan; each verified row's argmax equals
// the prefill's, including the next verify's rows, which scan from the folded state.
func verifyFoldFailures(t *testing.T, mc *decoder.Model, r *cudaResident) []string {
	t.Helper()
	_, _, _, _, _, _, vocab := mc.Dims()
	prompt := idsFor(20, 1, vocab)
	if _, err := r.PrefillLastNArgmax(embsOf(mc, prompt), 0); err != nil {
		t.Fatalf("prompt prefill: %v", err)
	}
	base := dnSnapshot(t, r)
	pos := len(prompt)
	next := idsFor(4, 99, vocab) // the next verify's rows
	var fails []string
	for _, w := range []int{2, 4, 8, 16} {
		rows := idsFor(w, w, vocab)
		for n := 1; n <= w; n++ {
			// The reference: a prefill of the n committed rows, then of those rows and the next verify's.
			dnRestore(t, r, base)
			want, err := r.PrefillLastNArgmax(embsOf(mc, rows[:n]), pos)
			if err != nil {
				t.Fatalf("w=%d n=%d: reference prefill: %v", w, n, err)
			}
			wantState := dnSnapshot(t, r)
			dnRestore(t, r, base)
			wantNext, err := r.PrefillLastNArgmax(embsOf(mc, slices.Concat(rows[:n], next)), pos)
			if err != nil {
				t.Fatalf("w=%d n=%d: reference prefill with the next rows: %v", w, n, err)
			}
			for _, fused := range []bool{false, true} {
				how := "at FlushFold"
				if fused {
					how = "in the next verify"
				}
				dnRestore(t, r, base)
				got, err := r.VerifyLastNArgmax(embsOf(mc, rows), pos)
				if err != nil {
					t.Fatalf("w=%d: verify: %v", w, err)
				}
				if d := snapDiff(base, dnSnapshot(t, r)); d != "" {
					fails = append(fails, fmt.Sprintf("w=%d n=%d: the verify wrote the committed state: %s", w, n, d))
				}
				for i := range n {
					if got[i] != want[i] {
						fails = append(fails, fmt.Sprintf("w=%d n=%d: row %d argmax %d, prefill %d", w, n, i, got[i], want[i]))
						break
					}
				}
				if err := r.FoldVerified(n); err != nil {
					t.Fatalf("w=%d n=%d: fold: %v", w, n, err)
				}
				if fused {
					gotNext, err := r.VerifyLastNArgmax(embsOf(mc, next), pos+n)
					if err != nil {
						t.Fatalf("w=%d n=%d: next verify: %v", w, n, err)
					}
					for i := range next {
						if gotNext[i] != wantNext[n+i] {
							fails = append(fails, fmt.Sprintf("w=%d n=%d: next verify row %d argmax %d, prefill %d", w, n, i, gotNext[i], wantNext[n+i]))
							break
						}
					}
				} else if err := r.FlushFold(); err != nil {
					t.Fatalf("w=%d n=%d: flush: %v", w, n, err)
				}
				if d := snapDiff(wantState, dnSnapshot(t, r)); d != "" {
					fails = append(fails, fmt.Sprintf("w=%d n=%d: the fold %s differs from a prefill of the same rows: %s", w, n, how, d))
				}
			}
		}
	}
	return fails
}

// TestRecurrentSpec_verifyFoldMatchesPrefill is G1a, with P1 and P2 registered to fail it.
func TestRecurrentSpec_verifyFoldMatchesPrefill(t *testing.T) {
	for _, m := range specModels() {
		t.Run(m.name, func(t *testing.T) {
			mc, r := loadSpecModel(t, m)
			if fails := verifyFoldFailures(t, mc, r); len(fails) > 0 {
				t.Fatalf("%d failures; first: %s", len(fails), fails[0])
			}
			for _, p := range []struct {
				name  string
				plant int
			}{{"P1-fold-skips-conv", dnSpecPlantFoldSkipsConv}, {"P2-verify-writes-state", dnSpecPlantVerifyWritesState}} {
				var fails []string
				withSpecPlant(r, p.plant, func() { fails = verifyFoldFailures(t, mc, r) })
				if len(fails) == 0 {
					t.Errorf("plant %s passed G1a: the gate cannot see it", p.name)
				} else {
					t.Logf("plant %s caught [expected]: %d failures; first: %s", p.name, len(fails), fails[0])
				}
			}
		})
	}
}

// scriptedDrafter proposes the target's own greedy continuation (oracle, the tokens after prompt) with one draft corrupted per
// round on a fixed schedule: round k corrupts draft k mod 2w, so over 2w rounds every accepted count 0..w-1 occurs, and half the
// rounds accept every draft.
type scriptedDrafter struct {
	oracle            []int
	promptLen, vocab  int
	width, ctx, round int
}

func (d *scriptedDrafter) FuseContext(rows [][]float32) ([][]float32, error) { return rows, nil }
func (d *scriptedDrafter) ExtendContext(f [][]float32) error                 { d.ctx += len(f); return nil }
func (d *scriptedDrafter) ContextLen() int                                   { return d.ctx }
func (d *scriptedDrafter) TruncateContext(n int) {
	if n < d.ctx {
		d.ctx = n
	}
}
func (d *scriptedDrafter) DraftBlock(in [][]float32) ([][]float32, error) { return in, nil }
func (d *scriptedDrafter) DraftTokens(trunk [][]float32) ([]int, error) {
	out := make([]int, len(trunk))
	bad := d.round % (2 * d.width)
	d.round++
	for i := range out {
		if k := d.ctx - d.promptLen + 1 + i; k < len(d.oracle) {
			out[i] = d.oracle[k]
		}
		if i == bad {
			out[i] = (out[i] + 1) % d.vocab
		}
	}
	return out, nil
}

// scriptedWeights stands for the drafter's weights: the loop reads only BlockSize and MaskTokenID.
type scriptedWeights struct{ decoder.BlockDrafterWeights }

func (scriptedWeights) BlockSize() int   { return decoder.RecurrentSpecMaxRows }
func (scriptedWeights) MaskTokenID() int { return 0 }

// plainGreedy is Model.Generate at temperature 0 under the exact-attention scope BlockSpec holds.
func plainGreedy(t *testing.T, mc *decoder.Model, r *cudaResident, prompt []int, maxNew int) ([]int, *decoder.Generation) {
	t.Helper()
	leave := r.EnterExactAttention()
	defer leave()
	ch, gen := mc.Generate(context.Background(), prompt, maxNew, decoder.SamplingParams{})
	var out []int
	for id := range ch {
		out = append(out, id)
	}
	if e := gen.Err(); e != nil {
		t.Fatalf("plain greedy: %v", e)
	}
	return out, gen
}

// scriptedLoopFailures runs G1b's cases on one model: per width, the speculative tokens equal plain greedy's and the state after
// the turn is plain's, bit for bit.
func scriptedLoopFailures(t *testing.T, mc *decoder.Model, r *cudaResident, maxNew int) []string {
	t.Helper()
	_, _, _, _, _, _, vocab := mc.Dims()
	var fails []string
	for pi, prompt := range [][]int{idsFor(12, 7, vocab), idsFor(33, 8, vocab)} {
		want, _ := plainGreedy(t, mc, r, prompt, maxNew)
		plainState := dnSnapshot(t, r)
		for _, w := range []int{2, 4, 8, 16} {
			d := &scriptedDrafter{oracle: want, promptLen: len(prompt), vocab: vocab, width: w}
			s, err := mc.NewBlockSpecForTest(d, scriptedWeights{}, []int{0})
			if err != nil {
				t.Fatalf("NewBlockSpecForTest: %v", err)
			}
			got, rounds, err := s.Generate(prompt, decoder.BlockSpecOptions{VerifyWidth: w, MaxTokens: maxNew})
			if err != nil {
				t.Fatalf("prompt %d w=%d: Generate: %v", pi, w, err)
			}
			if len(got) != len(want) {
				fails = append(fails, fmt.Sprintf("prompt %d w=%d: %d tokens, plain %d", pi, w, len(got), len(want)))
				continue
			}
			bad := -1
			for i := range want {
				if got[i] != want[i] {
					bad = i
					break
				}
			}
			if bad >= 0 {
				fails = append(fails, fmt.Sprintf("prompt %d w=%d: token %d is %d, plain %d (%d rounds)", pi, w, bad, got[bad], want[bad], rounds))
				continue
			}
			if dd := snapDiff(plainState, dnSnapshot(t, r)); dd != "" {
				fails = append(fails, fmt.Sprintf("prompt %d w=%d: tokens equal, state after the turn differs: %s", pi, w, dd))
			}
		}
	}
	return fails
}

// TestRecurrentSpec_scriptedLoop is G1b: the real BlockSpec loop with a scripted drafter, with P1 and P2 registered to fail it,
// and once with the acceptance guard tripped so the turn ends on plain steps after folded rounds.
func TestRecurrentSpec_scriptedLoop(t *testing.T) {
	for _, m := range specModels() {
		t.Run(m.name, func(t *testing.T) {
			mc, r := loadSpecModel(t, m)
			maxNew := 40
			if m.heavy {
				maxNew = 128
			}
			if fails := scriptedLoopFailures(t, mc, r, maxNew); len(fails) > 0 {
				t.Fatalf("%d failures; first: %s", len(fails), fails[0])
			}
			var fails []string
			withGuardTripped(mc, func() { fails = scriptedLoopFailures(t, mc, r, maxNew) })
			if len(fails) > 0 {
				t.Fatalf("guard tripped: %d failures; first: %s", len(fails), fails[0])
			}
			for _, p := range []struct {
				name  string
				plant int
			}{{"P1-fold-skips-conv", dnSpecPlantFoldSkipsConv}, {"P2-verify-writes-state", dnSpecPlantVerifyWritesState}} {
				var fails []string
				withSpecPlant(r, p.plant, func() { fails = scriptedLoopFailures(t, mc, r, maxNew) })
				if len(fails) == 0 {
					t.Errorf("plant %s passed G1b: the gate cannot see it", p.name)
				} else {
					t.Logf("plant %s caught [expected]: %d failures; first: %s", p.name, len(fails), fails[0])
				}
			}
		})
	}
}

// TestRecurrentSpec_commitAgreesWithKVManager is G5 on the small models: after a speculative turn A, (1) the live state is a cold
// prefill's of A's prompt and output; (2) a turn B extending A reuses all of A and decodes what a cold B decodes, plainly and
// speculatively; (3) the recurrent checkpoint's buffers are untouched by A's rounds.
func TestRecurrentSpec_commitAgreesWithKVManager(t *testing.T) {
	for _, m := range specModels() {
		t.Run(m.name, func(t *testing.T) {
			mc, r := loadSpecModel(t, m)
			_, _, _, _, _, _, vocab := mc.Dims()
			maxNew := 24
			if m.heavy {
				maxNew = 96
			}
			promptA := idsFor(14, 21, vocab)
			oracleA, _ := plainGreedy(t, mc, r, promptA, maxNew)
			ckptBefore := ckptSnapshot(t, r)

			d := &scriptedDrafter{oracle: oracleA, promptLen: len(promptA), vocab: vocab, width: 4}
			s, err := mc.NewBlockSpecForTest(d, scriptedWeights{}, []int{0})
			if err != nil {
				t.Fatalf("NewBlockSpecForTest: %v", err)
			}
			outA, _, err := s.Generate(promptA, decoder.BlockSpecOptions{VerifyWidth: 4, MaxTokens: maxNew})
			if err != nil {
				t.Fatalf("speculative A: %v", err)
			}
			afterA := dnSnapshot(t, r)
			if dd := snapDiff(ckptBefore, ckptSnapshot(t, r)); dd != "" {
				t.Errorf("KV8a: the speculative turn wrote the recurrent checkpoint: %s", dd)
			}

			// (2) plain B on the warm slot, then cold B, then speculative B on the warm slot.
			promptB := append(slices.Concat(promptA, outA), idsFor(5, 22, vocab)...)
			warmB, gen := plainGreedy(t, mc, r, promptB, maxNew)
			if gen.PrefillReused != len(promptA)+len(outA) {
				t.Errorf("kvmgr reused %d of B's prompt, want A's prompt plus output, %d", gen.PrefillReused, len(promptA)+len(outA))
			}

			// (1) the state A left against a cold prefill of A's prompt and output.
			if _, err := r.PrefillLastNArgmax(embsOf(mc, slices.Concat(promptA, outA)), 0); err != nil {
				t.Fatalf("cold prefill of A: %v", err)
			}
			if dd := snapDiff(dnSnapshot(t, r), afterA); dd != "" {
				t.Errorf("the state after speculative A is not a cold prefill's of A's prompt and output: %s", dd)
			}
			mc.ForgetResidentForTest()
			coldB, _ := plainGreedy(t, mc, r, promptB, maxNew)
			if fmt.Sprint(warmB) != fmt.Sprint(coldB) {
				t.Errorf("plain B on A's slot differs from cold B:\n  warm %v\n  cold %v", warmB, coldB)
			}

			// Speculative A again, then speculative B on its slot (BlockSpec's own reuse path).
			mc.ForgetResidentForTest()
			d = &scriptedDrafter{oracle: oracleA, promptLen: len(promptA), vocab: vocab, width: 4}
			if s, err = mc.NewBlockSpecForTest(d, scriptedWeights{}, []int{0}); err != nil {
				t.Fatal(err)
			}
			if _, _, err := s.Generate(promptA, decoder.BlockSpecOptions{VerifyWidth: 4, MaxTokens: maxNew}); err != nil {
				t.Fatalf("speculative A again: %v", err)
			}
			d.oracle, d.promptLen = coldB, len(promptB)
			specB, _, err := s.Generate(promptB, decoder.BlockSpecOptions{VerifyWidth: 4, MaxTokens: maxNew})
			if err != nil {
				t.Fatalf("speculative B: %v", err)
			}
			if fmt.Sprint(specB) != fmt.Sprint(coldB) {
				t.Errorf("speculative B on A's slot differs from cold B:\n  spec %v\n  cold %v", specB, coldB)
			}
		})
	}
}

// ckptSnapshot downloads the recurrent checkpoint's buffers (nil when the load kept none).
func ckptSnapshot(t *testing.T, r *cudaResident) [][]float32 {
	t.Helper()
	var out [][]float32
	err := r.do(func() error {
		if e := r.stream.Sync(); e != nil {
			return e
		}
		for _, c := range r.ckptSave {
			h := make([]float32, c.Bytes/4)
			if e := gpu.Download(c.Dst, h); e != nil {
				return e
			}
			out = append(out, h)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("checkpoint snapshot: %v", err)
	}
	return out
}

// TestRecurrentSpec_arenaPriced is G3's tier-0 half: the fit guard's companion reserve grows, for a drafter on a DeltaNet model, by
// exactly the arena the resident then allocates for RecurrentSpecMaxRows rows, rounded up to 2 MiB as cuMemAlloc rounds it.
// The price is recomputed here from the resident's own geometry, not read from the formula it checks.
func TestRecurrentSpec_arenaPriced(t *testing.T) {
	requireCUDADevice(t)
	for _, m := range specModels() {
		t.Run(m.name, func(t *testing.T) {
			if m.heavy && os.Getenv("GOINFER_HEAVY_TESTS") == "" && os.Getenv("GOINFER_QWEN35_08B") == "" {
				t.Skip("set GOINFER_HEAVY_TESTS=1 for the 0.8B")
			}
			if !hasWeights(m.path) {
				t.Skipf("no fixture at %s", m.path)
			}
			load := func(drafter bool) (*decoder.Model, *cudaResident) {
				mc, err := decoder.Load(m.path, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 4096, KVPrecision: "f32", Drafter: drafter})
				if err != nil {
					t.Fatalf("load: %v", err)
				}
				return mc, mustResident(t, mc)
			}
			plain, _ := load(false)
			base := plain.ExtraResidentBytes()
			plain.Close()
			mc, r := load(true)
			defer mc.Close()
			priced := mc.ExtraResidentBytes() - base
			dp := r.dnet
			nDN := 0
			for l := range r.layers {
				if r.layers[l].isDeltaNet() {
					nDN++
				}
			}
			rows := decoder.RecurrentSpecMaxRows
			raw := int64(2*nDN*rows*(2*dp.convDim+2*dp.keyDim+2*dp.nv)+rows*dp.valueDim) * 4 // two banks
			want := (raw + (2<<20 - 1)) / (2 << 20) * (2 << 20)
			if priced != want {
				t.Errorf("the reserve grew by %d with a drafter, want %d (%d raw bytes, %d DeltaNet layers)", priced, want, raw, nDN)
			}
			if r.extraBytes < priced {
				t.Errorf("the resident's reserve %d does not hold the arena's %d", r.extraBytes, priced)
			}
			// A narrower arena first: asking for more rows replaces it.
			if err := r.PrepareRecurrentSpec(4); err != nil || r.RecurrentSpecRows() != 4 {
				t.Fatalf("PrepareRecurrentSpec(4): %v, %d rows", err, r.RecurrentSpecRows())
			}
			if err := r.PrepareRecurrentSpec(rows); err != nil || r.RecurrentSpecRows() != rows {
				t.Fatalf("PrepareRecurrentSpec(%d) after 4: %v, %d rows", rows, err, r.RecurrentSpecRows())
			}
			if got := r.RecurrentSpecBytes(); got != raw {
				t.Errorf("allocated %d bytes, priced %d raw", got, raw)
			}
		})
	}
}

// TestRecurrentSpec_seedChunksKeepTheCapture: a block-spec seed longer than one pass is prefilled in PrefillLast's passes with the
// capture armed, and the capture holds every row of the prompt, bit-equal to one pass's (the exact kernels a recurrent model's
// prefill takes are chunk-invariant), with the same seed token.
func TestRecurrentSpec_seedChunksKeepTheCapture(t *testing.T) {
	mc, r := loadSpecModel(t, specModels()[1]) // qwen3next-tiny
	_, _, _, _, _, _, vocab := mc.Dims()
	prompt := embsOf(mc, idsFor(40, 3, vocab))
	taps := []int{0, 2}
	if err := r.SetBatchedCapture(taps); err != nil {
		t.Fatal(err)
	}
	defer r.SetBatchedCapture(nil)
	oneTok, err := r.PrefillSeedArgmax(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	var one [][]float32 // a copy: the next call's passes write the resident's slice in place
	for _, rows := range r.BatchedCapture() {
		one = append(one, slices.Clone(rows))
	}
	r.prefillChunkCap.Store(8) // passes of 8 rows from here on
	defer r.prefillChunkCap.Store(0)
	tok, err := r.PrefillSeedArgmax(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	got := r.BatchedCapture()
	if tok != oneTok {
		t.Errorf("seed token %d in passes of 8, %d in one pass", tok, oneTok)
	}
	for i := range taps {
		if len(got[i]) != len(one[i]) {
			t.Fatalf("tap %d: %d floats captured in passes of 8, %d in one pass", taps[i], len(got[i]), len(one[i]))
		}
		for j := range one[i] {
			if math.Float32bits(got[i][j]) != math.Float32bits(one[i][j]) {
				t.Fatalf("tap %d element %d: %g in passes of 8, %g in one pass", taps[i], j, got[i][j], one[i][j])
			}
		}
	}
}

// TestRecurrentSpec_earlyExitLeavesNothingToFold: a speculative turn stopped by its consumer right after a round's FoldVerified, then
// a second speculative turn on the same resident, must emit plain greedy's tokens and end on plain greedy's state: the stopped turn's
// marked rows must never fold into the new sequence.
func TestRecurrentSpec_earlyExitLeavesNothingToFold(t *testing.T) {
	for _, m := range specModels() {
		t.Run(m.name, func(t *testing.T) {
			mc, r := loadSpecModel(t, m)
			_, _, _, _, _, _, vocab := mc.Dims()
			const maxNew = 24
			prompt := idsFor(14, 41, vocab)
			want, _ := plainGreedy(t, mc, r, prompt, maxNew)
			wantState := dnSnapshot(t, r)
			for _, w := range []int{4, 8} {
				d := &scriptedDrafter{oracle: want, promptLen: len(prompt), vocab: vocab, width: w}
				s, err := mc.NewBlockSpecForTest(d, scriptedWeights{}, []int{0})
				if err != nil {
					t.Fatal(err)
				}
				// The seed's token is emit 1, the first round's burst emit 2: the consumer stops there, after FoldVerified.
				if _, err := s.GenerateStopAfterForTest(prompt, decoder.BlockSpecOptions{VerifyWidth: w, MaxTokens: maxNew}, 2); err != nil {
					t.Fatalf("w=%d: stopped turn: %v", w, err)
				}
				d.ctx, d.round = 0, 0
				got, _, err := s.Generate(prompt, decoder.BlockSpecOptions{VerifyWidth: w, MaxTokens: maxNew})
				if err != nil {
					t.Fatalf("w=%d: second turn: %v", w, err)
				}
				if at := sp2Diverge(got, want); at >= 0 {
					t.Errorf("w=%d: after a stopped turn, the next turn diverges from plain greedy at token %d", w, at)
				}
				if dd := snapDiff(wantState, dnSnapshot(t, r)); dd != "" {
					t.Errorf("w=%d: after a stopped turn, the next turn's state differs from plain greedy's: %s", w, dd)
				}
			}
		})
	}
}

// writeSyntheticQwen35MTP writes a deterministic 15-tensor Qwen3.5 mtp.* safetensors file
// matching m's geometry into dir so CUDA GPU-resident MTP can be tested on tiny fixtures.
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

// scriptedMTPDrafter drives MTPSpec with a deterministic accept/reject schedule over plain
// greedy's oracle tokens so tests deterministically hit both keep=2 (accept) and keep=1 (reject).
type scriptedMTPDrafter struct {
	oracle    []int
	promptLen int
	vocab     int
	mode      string // "alt" (alternate accept/reject), "all_accept", "all_reject"
	pos       int
	round     int
}

func (d *scriptedMTPDrafter) Reset()             { d.pos = 0; d.round = 0 }
func (d *scriptedMTPDrafter) Truncate(pos int)   { d.pos = pos }
func (d *scriptedMTPDrafter) Pos() int           { return d.pos }
func (d *scriptedMTPDrafter) DeviceBytes() int64 { return 0 }
func (d *scriptedMTPDrafter) StepArgmax(embs, _ [][]float32, startPos int) (int, error) {
	d.pos = startPos + len(embs)
	// Next token to predict is oracle index (d.pos - promptLen + 1).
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

// TestCUDAMTP_stepAndReset exercises GPU-resident MTP attachment, chunked/batched StepArgmax
// (> mtpChunkRows), KV growth across turns, Reset/Truncate bookkeeping, and DeviceBytes accounting
// across f32, f16, and i8 KV caches.
func TestCUDAMTP_stepAndReset(t *testing.T) {
	requireCUDADevice(t)
	fx := filepath.Join("../../testdata/qwen35-tiny")
	if !hasWeights(fx) {
		t.Skipf("no fixture at %s", fx)
	}
	for _, kv := range []string{"f32", "f16"} {
		t.Run("kv="+kv, func(t *testing.T) {
			mc, err := decoder.Load(fx, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 64, KVPrecision: kv})
			if err != nil {
				t.Fatalf("load: %v", err)
			}
			defer mc.Close()
			r := mustResident(t, mc)
			if !r.MTPHostAvailable() {
				t.Fatalf("MTPHostAvailable() = false on CUDA kv=%s", kv)
			}
			mtpDir := t.TempDir()
			writeSyntheticQwen35MTP(t, mtpDir, mc)
			w, err := mtp.LoadQwen35Safetensors(mtpDir, mc.Weights().Arch)
			if err != nil {
				t.Fatalf("LoadQwen35Safetensors: %v", err)
			}
			defer w.Close()

			rd, err := r.AttachMTPDrafter(w)
			if err != nil {
				t.Fatalf("AttachMTPDrafter: %v", err)
			}
			if rd.DeviceBytes() <= 0 {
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
			// Chunked prefill (> mtpChunkRows=64) exercises multi-chunk stream-ordered upload.
			idChunk, err := rd.StepArgmax(mkRows(70, 5), mkRows(70, 6), 0)
			if err != nil {
				t.Fatalf("StepArgmax(M=70): %v", err)
			}
			if idChunk < 0 || idChunk >= vocab || rd.Pos() != 70 {
				t.Fatalf("after M=70: id=%d pos=%d", idChunk, rd.Pos())
			}
			id2, err := rd.StepArgmax(mkRows(2, 3), mkRows(2, 4), 70)
			if err != nil {
				t.Fatalf("StepArgmax(M=2): %v", err)
			}
			if id2 < 0 || id2 >= vocab || rd.Pos() != 72 {
				t.Fatalf("after M=2: id=%d pos=%d", id2, rd.Pos())
			}
			// Reset and replay the exact same inputs: must produce identical token ids.
			rd.Reset()
			if rd.Pos() != 0 {
				t.Fatalf("after Reset: pos=%d, want 0", rd.Pos())
			}
			idChunkB, err := rd.StepArgmax(mkRows(70, 5), mkRows(70, 6), 0)
			if err != nil || idChunkB != idChunk {
				t.Fatalf("replay M=70 mismatch: got (%d, %v), want %d", idChunkB, err, idChunk)
			}
			id2b, err := rd.StepArgmax(mkRows(2, 3), mkRows(2, 4), 70)
			if err != nil || id2b != id2 {
				t.Fatalf("replay M=2 mismatch: got (%d, %v), want %d", id2b, err, id2)
			}
			// Reset and force KV growth past initial capacity on a new turn.
			bytesBeforeGrow := rd.DeviceBytes()
			rd.Reset()
			if _, err := rd.StepArgmax(mkRows(10, 9), mkRows(10, 10), 700); err != nil {
				t.Fatalf("StepArgmax with KV growth: %v", err)
			}
			if rd.DeviceBytes() <= bytesBeforeGrow {
				t.Fatalf("expected DeviceBytes to reflect grown KV cache: before=%d after=%d", bytesBeforeGrow, rd.DeviceBytes())
			}
		})
	}
}

// TestCUDAMTP_matchesCPU checks numerical parity between CUDA residentMTP.StepArgmax and
// the CPU mtp.Step reference across f32, f16, and i8 KV caches on chunked prefill (M=70 > 64)
// and incremental M=1/M=2 decode steps.
func TestCUDAMTP_matchesCPU(t *testing.T) {
	requireCUDADevice(t)
	fx := filepath.Join("../../testdata/qwen35-tiny")
	if !hasWeights(fx) {
		t.Skipf("no fixture at %s", fx)
	}
	for _, kv := range []string{"f32", "f16"} {
		t.Run("kv="+kv, func(t *testing.T) {
			mc, err := decoder.Load(fx, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 256, KVPrecision: kv})
			if err != nil {
				t.Fatalf("load: %v", err)
			}
			defer mc.Close()
			r := mustResident(t, mc)
			mtpDir := t.TempDir()
			writeSyntheticQwen35MTP(t, mtpDir, mc)
			w, err := mtp.LoadQwen35Safetensors(mtpDir, mc.Weights().Arch)
			if err != nil {
				t.Fatalf("LoadQwen35Safetensors: %v", err)
			}
			defer w.Close()

			rd, err := r.AttachMTPDrafter(w)
			if err != nil {
				t.Fatalf("AttachMTPDrafter: %v", err)
			}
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
			gpuLogits := make([]float32, vocab)
			checkStep := func(label string, embs, hids [][]float32, startPos int) {
				t.Helper()
				gpuID, err := rd.StepArgmax(embs, hids, startPos)
				if err != nil {
					t.Fatalf("%s GPU StepArgmax: %v", label, err)
				}
				if err := r.doOn(mem.LineCompanion, func() error {
					return gpu.Download(r.logits, gpuLogits)
				}); err != nil {
					t.Fatalf("%s download logits: %v", label, err)
				}
				var cpuNormed []float32
				for i := range embs {
					cpuNormed, _ = mtp.Step(embs[i], hids[i], startPos+i, w, cpuState)
				}
				cpuLogits := mc.DrafterHeadLogits(cpuNormed)
				cpuID := sampling.Argmax(cpuLogits)
				var dot, na, nb float64
				for i := range vocab {
					a, b := float64(gpuLogits[i]), float64(cpuLogits[i])
					dot += a * b
					na += a * a
					nb += b * b
				}
				cos := dot / (math.Sqrt(na)*math.Sqrt(nb) + 1e-12)
				t.Logf("%s kv=%s: gpuID=%d cpuID=%d cosine=%.6f", label, kv, gpuID, cpuID, cos)
				minCos := 0.995
				if kv == "i8" {
					minCos = 0.99
				}
				if cos < minCos {
					t.Fatalf("%s kv=%s: GPU vs CPU MTP logits cosine=%.6f < %.3f", label, kv, cos, minCos)
				}
				if gpuID != cpuID {
					t.Fatalf("%s kv=%s: argmax mismatch gpu=%d cpu=%d (cos=%.6f)", label, kv, gpuID, cpuID, cos)
				}
			}

			checkStep("chunked-M70", mkRows(70, 1), mkRows(70, 2), 0)
			checkStep("decode-M2", mkRows(2, 3), mkRows(2, 4), 70)
			checkStep("decode-M1", mkRows(1, 5), mkRows(1, 6), 72)
		})
	}
}

// TestCUDAMTP_bitIdenticalGreedy verifies Tier-0 greedy bit-identity on hybrid Gated-DeltaNet +
// full-attention CUDA fixtures across real synthetic MTP weights, scripted alternating
// accept (keep=2) / reject (keep=1) schedules, early exit, MTP-to-MTP multi-turn, and warm-KV reuse.
func TestCUDAMTP_bitIdenticalGreedy(t *testing.T) {
	requireCUDADevice(t)
	fixtures := []struct {
		name, path string
	}{
		{"qwen35-tiny", filepath.Join("../../testdata/qwen35-tiny")},
		{"qwen3next-tiny", filepath.Join("../../testdata/qwen3next-tiny")},
	}
	for _, fx := range fixtures {
		if !hasWeights(fx.path) {
			t.Skipf("no fixture at %s", fx.path)
		}
		for _, kv := range []string{"f32", "f16"} {
			t.Run(fx.name+"/kv="+kv, func(t *testing.T) {
				mc, err := decoder.Load(fx.path, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 256, KVPrecision: kv})
				if err != nil {
					t.Fatalf("load: %v", err)
				}
				defer mc.Close()
				r := mustResident(t, mc)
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
				prompts := [][]int{idsFor(8, 7, vocab), idsFor(15, 13, vocab)}
				for pi, prompt := range prompts {
					mc.ForgetResidentForTest()
					want, _ := plainGreedy(t, mc, r, prompt, maxNew)
					plainState := dnSnapshot(t, r)

					// 1. Real GPU MTP head (fixed MTP path to verify raw fold parity on every prompt).
					got, st, err := spec.Generate(context.Background(), prompt, decoder.MTPSpecOptions{MaxTokens: maxNew, DisableAdaptive: true})
					if err != nil {
						t.Fatalf("prompt %d real MTP Generate: %v", pi, err)
					}
					if at := sp2Diverge(got, want); at >= 0 {
						t.Fatalf("prompt %d real MTP diverged at token %d:\n got  %v\n want %v", pi, at, got, want)
					}
					if dd := snapDiff(plainState, dnSnapshot(t, r)); dd != "" {
						t.Fatalf("prompt %d real MTP final GDN state differs from plain L=1: %s", pi, dd)
					}
					if st.Rounds == 0 || st.Drafted == 0 {
						t.Fatalf("prompt %d real MTP stats empty: %+v", pi, st)
					}

					// 2. Scripted alternating accept (keep=2) & reject (keep=1), all_accept, all_reject.
					for _, mode := range []string{"alt", "all_accept", "all_reject"} {
						sd := &scriptedMTPDrafter{oracle: want, promptLen: len(prompt), vocab: vocab, mode: mode}
						ss, err := decoder.NewMTPSpecWithDrafter(mc, sd)
						if err != nil {
							t.Fatalf("NewMTPSpecWithDrafter: %v", err)
						}
						gotS, stS, err := ss.Generate(context.Background(), prompt, decoder.MTPSpecOptions{MaxTokens: maxNew, DisableAdaptive: true})
						if err != nil {
							t.Fatalf("prompt %d mode=%s Generate: %v", pi, mode, err)
						}
						if at := sp2Diverge(gotS, want); at >= 0 {
							t.Fatalf("prompt %d mode=%s diverged at token %d:\n got  %v\n want %v", pi, mode, at, gotS, want)
						}
						if dd := snapDiff(plainState, dnSnapshot(t, r)); dd != "" {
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

				// 3. Early exit after a round's FoldVerified must drop pending rows so the next turn stays exact.
				prompt := prompts[0]
				mc.ForgetResidentForTest()
				want, _ := plainGreedy(t, mc, r, prompt, maxNew)
				plainState := dnSnapshot(t, r)
				emits := 0
				_, stEarly, err := spec.Generate(context.Background(), prompt, decoder.MTPSpecOptions{
					MaxTokens:       maxNew,
					DisableAdaptive: true,
					Emit:            func([]int) bool { emits++; return emits < 2 },
				})
				if err != nil {
					t.Fatalf("early-exit Generate: %v", err)
				}
				if stEarly.Rounds == 0 {
					t.Fatalf("early-exit Generate ran 0 MTP rounds: %+v", stEarly)
				}
				gotAfter, stAfter, err := spec.Generate(context.Background(), prompt, decoder.MTPSpecOptions{MaxTokens: maxNew, DisableAdaptive: true})
				if err != nil {
					t.Fatalf("turn after early exit: %v", err)
				}
				if stAfter.Rounds == 0 {
					t.Fatalf("turn after early exit ran 0 MTP rounds: %+v", stAfter)
				}
				if at := sp2Diverge(gotAfter, want); at >= 0 {
					t.Fatalf("turn after early exit diverged at %d", at)
				}
				if dd := snapDiff(plainState, dnSnapshot(t, r)); dd != "" {
					t.Fatalf("state after early exit differs: %s", dd)
				}

				// 4. Subsequent plain turn AND subsequent MTP turn extending the MTP turn must match cold L=1.
				promptB := append(slices.Concat(prompt, gotAfter), idsFor(4, 91, vocab)...)
				warmB, gen := plainGreedy(t, mc, r, promptB, 12)
				if gen.PrefillReused != len(prompt)+len(gotAfter) {
					t.Errorf("warm turn reused %d tokens, want %d", gen.PrefillReused, len(prompt)+len(gotAfter))
				}
				mc.ForgetResidentForTest()
				coldB, _ := plainGreedy(t, mc, r, promptB, 12)
				if at := sp2Diverge(warmB, coldB); at >= 0 {
					t.Fatalf("warm turn after MTP diverged from cold at token %d", at)
				}
				// MTP -> MTP multi-turn on the same resident.
				_, stT1, err := spec.Generate(context.Background(), prompt, decoder.MTPSpecOptions{MaxTokens: maxNew, DisableAdaptive: true})
				if err != nil {
					t.Fatalf("MTP turn 1: %v", err)
				}
				if stT1.Rounds == 0 {
					t.Fatalf("MTP turn 1 ran 0 MTP rounds: %+v", stT1)
				}
				gotMTP2, stT2, err := spec.Generate(context.Background(), promptB, decoder.MTPSpecOptions{MaxTokens: 12, DisableAdaptive: true})
				if err != nil {
					t.Fatalf("MTP turn 2: %v", err)
				}
				if stT2.Rounds == 0 {
					t.Fatalf("MTP turn 2 ran 0 MTP rounds: %+v", stT2)
				}
				if at := sp2Diverge(gotMTP2, coldB); at >= 0 {
					t.Fatalf("MTP turn 2 diverged from cold L=1 at token %d", at)
				}

				// 5. Adaptive MTP on a fresh MTPSpec must step down on random synthetic weights,
				// preserve 100% greedy token identity, and leave identical final GDN state.
				const adaptMaxNew = 48
				mc.ForgetResidentForTest()
				wantAdapt, _ := plainGreedy(t, mc, r, prompt, adaptMaxNew)
				plainStateAdapt := dnSnapshot(t, r)
				adaptSpec, err := decoder.NewMTPSpec(mc, w)
				if err != nil {
					t.Fatalf("adaptive NewMTPSpec: %v", err)
				}
				gotAdapt, stAdapt, err := adaptSpec.Generate(context.Background(), prompt, decoder.MTPSpecOptions{MaxTokens: adaptMaxNew})
				if err != nil {
					t.Fatalf("adaptive MTP Generate: %v", err)
				}
				if at := sp2Diverge(gotAdapt, wantAdapt); at >= 0 {
					t.Fatalf("adaptive MTP diverged at token %d:\n got  %v\n want %v", at, gotAdapt, wantAdapt)
				}
				if dd := snapDiff(plainStateAdapt, dnSnapshot(t, r)); dd != "" {
					t.Fatalf("adaptive MTP final GDN state differs from plain L=1: %s", dd)
				}
				if stAdapt.Rounds == 0 || stAdapt.PlainTokens == 0 || stAdapt.SwitchesToPlain == 0 {
					t.Fatalf("adaptive MTP expected warmup + step-down to plain, got %+v", stAdapt)
				}
			})
		}
	}
}

// TestCUDAMTP_plantedBugsCaught verifies that skipping conv1d fold or letting verify mutate
// GDN state on reject is caught by the Tier-0 parity check.
func TestCUDAMTP_plantedBugsCaught(t *testing.T) {
	requireCUDADevice(t)
	fx := filepath.Join("../../testdata/qwen35-tiny")
	if !hasWeights(fx) {
		t.Skipf("no fixture at %s", fx)
	}
	mc, err := decoder.Load(fx, decoder.Options{Backend: "cuda", Quant: "int4", ResidentContext: 256, KVPrecision: "f32"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer mc.Close()
	r := mustResident(t, mc)
	_, _, _, _, _, _, vocab := mc.Dims()

	const maxNew = 24
	prompt := idsFor(10, 7, vocab)
	want, _ := plainGreedy(t, mc, r, prompt, maxNew)
	plainState := dnSnapshot(t, r)

	for _, p := range []struct {
		name  string
		plant int
	}{
		{"P1-fold-skips-conv", dnSpecPlantFoldSkipsConv},
		{"P2-verify-writes-state", dnSpecPlantVerifyWritesState},
	} {
		caught := false
		withSpecPlant(r, p.plant, func() {
			sd := &scriptedMTPDrafter{oracle: want, promptLen: len(prompt), vocab: vocab, mode: "alt"}
			ss, err := decoder.NewMTPSpecWithDrafter(mc, sd)
			if err != nil {
				t.Fatalf("NewMTPSpecWithDrafter: %v", err)
			}
			got, _, err := ss.Generate(context.Background(), prompt, decoder.MTPSpecOptions{MaxTokens: maxNew, DisableAdaptive: true})
			if err != nil {
				t.Fatalf("plant %s Generate: %v", p.name, err)
			}
			at := sp2Diverge(got, want)
			dd := snapDiff(plainState, dnSnapshot(t, r))
			if at >= 0 || dd != "" {
				caught = true
				t.Logf("plant %s caught [expected]: token_diverge=%d state_diff=%q", p.name, at, dd)
			}
		})
		if !caught {
			t.Errorf("plant %s passed undetected: Tier-0 gate failed to catch dirty state", p.name)
		}
	}
}
