//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/goinfer/backend/cuda/internal/expertloan"
	"github.com/townsendmerino/goinfer/backend/cuda/internal/fitdecide"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

// emResidualRows loads dir on CUDA and returns every prompt row's f32 residual after the last layer (ResidualAll). slots != ""
// turns C' expert staging on with that many slots (fewer than the expert count, so the cache evicts) and on selects the
// expert-major MoE prefill; slots == "" is the fully resident build, whose prefill is the per-row loop.
func emResidualRows(t *testing.T, dir string, on bool, slots string) [][]float32 {
	t.Helper()
	skip := t.Skipf
	if sharedExpertFixtures[dir] {
		skip = t.Fatalf // a committed fixture that cannot run this comparison is a failure, not a skip
	}
	if slots != "" {
		t.Setenv("GOINFER_MOE_CACHE_EXPERTS", "1")
		t.Setenv("GOINFER_MOE_CACHE_SLOTS", slots)
	} else {
		t.Setenv("GOINFER_MOE_CACHE_EXPERTS", "")
		t.Setenv("GOINFER_MOE_CACHE_SLOTS", "")
	}
	t.Setenv("GOINFER_CUDA_MOE_EXPERT_MAJOR", map[bool]string{true: "1", false: "0"}[on])
	mc, err := decoder.Load(dir, decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		skip("cuda load: %v", err)
	}
	defer mc.Close()
	r, ok := mc.ResidentForwardForTest().(*cudaResident)
	if !ok || r.cacheExperts != (slots != "") {
		skip("the resident did not engage as asked (C' staging wanted: %v)", slots != "")
	}
	if batched, why := r.PrefillPath(); !batched {
		skip("batched prefill declined: %s", why)
	}
	_, _, _, _, _, _, vocab := mc.Dims()
	const M = 40
	embs := make([][]float32, M)
	var s uint32 = 4242
	for i := range embs {
		s = s*1664525 + 1013904223
		embs[i] = slices.Clone(mc.EmbedResidentForTest(int(s>>8) % (vocab - 1)))
	}
	var fourByteUploads int
	if on {
		testgate.SetForTest(t, &gpu.TraceForTest, func(ev gpu.TraceEvent) {
			if ev.Op == gpu.TraceUpload && ev.Bytes == 4 {
				fourByteUploads++
			}
		})
	}
	before := cudaMoeExpertMajorRuns
	rows, err := r.ResidualAll(context.Background(), embs, 0)
	if err != nil {
		t.Fatalf("ResidualAll: %v", err)
	}
	if ran := cudaMoeExpertMajorRuns != before; ran != on {
		t.Fatalf("expert-major ran = %v with the flag %v: the arm is not the one named", ran, on)
	}
	if on && fourByteUploads != 0 {
		t.Fatalf("expert-major issued %d 4-byte synchronous slot uploads; want 0 (pre-uploaded slot table)", fourByteUploads)
	}
	return rows
}

// sharedExpertFixtures are the committed fixtures whose MoE layers carry a shared expert: sigmoid-gated beside DeltaNet layers
// (qwen3next-tiny) and ungated (glm-tiny). They are the only coverage of the expert-major path's shared-expert step, so on them
// TestMoEExpertMajorCUDA_residualIdentical fails where it skips on the others.
var sharedExpertFixtures = map[string]bool{"../../testdata/qwen3next-tiny": true, "../../testdata/glm-tiny": true}

// TestMoEExpertMajorCUDA_residualIdentical holds the expert-major MoE prefill to the per-row path on the f32 residual of
// EVERY prompt row, not on the last row's logits. The residual is where the two paths' arithmetic lands; the logits pass
// through an int8 requantization that hides a last-bit difference in it (TestMoEExpertMajorCUDA_bitIdentical compares
// logits and passed while the residuals differed). It also holds C' to the fully resident build's residuals.
func TestMoEExpertMajorCUDA_residualIdentical(t *testing.T) {
	// Checked before the device, so a checkout without them fails on any machine.
	for dir := range sharedExpertFixtures {
		if _, err := os.Stat(filepath.Join(dir, "model.safetensors")); err != nil {
			t.Fatalf("shared-expert fixture missing (it is committed): %v", err)
		}
	}
	// The W4A8 decode, which this test holds to the W4A8 CPU or prefill path; the float-activation decode a Gemma 4 MoE
	// takes by default has its own gate (TestGemma4MoE_floatParity).
	testgate.SetForTest(t, &floatActOffForTest, true)
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	if _, err := gc.GetDevice(0); err != nil {
		t.Skipf("no device: %v", err)
	}
	for _, dir := range []string{"../../testdata/qwen3moe-tiny", "../../testdata/qwen3moe-tiny-k3", "../../testdata/gemma4-moe-tiny", "../../testdata/gemma4-moe-tiny-k3",
		"../../testdata/qwen3next-tiny", "../../testdata/glm-tiny"} {
		t.Run(dir, func(t *testing.T) {
			if _, err := os.Stat(dir); err != nil && !sharedExpertFixtures[dir] {
				t.Skipf("no fixture at %s: %v", dir, err)
			}
			off := emResidualRows(t, dir, false, "3")
			on := emResidualRows(t, dir, true, "3")
			if len(off) != len(on) || len(off) == 0 {
				t.Fatalf("rows off=%d on=%d", len(off), len(on))
			}
			diff, total, rowsDiff := 0, 0, 0
			for m := range off {
				d := 0
				for i := range off[m] {
					if math.Float32bits(off[m][i]) != math.Float32bits(on[m][i]) {
						d++
					}
				}
				diff += d
				total += len(off[m])
				if d > 0 {
					rowsDiff++
				}
			}
			if diff != 0 {
				t.Errorf("expert-major differs from the per-row path on %d of %d residual elements (%d of %d rows)", diff, total, rowsDiff, len(off))
			} else {
				t.Logf("expert-major equals the per-row path on all %d residual elements of %d rows", total, len(off))
			}
			// And the fully resident build, whose prefill never takes expert-major: C' must give its residuals.
			res := emResidualRows(t, dir, false, "")
			d2 := 0
			for m := range res {
				for i := range res[m] {
					if math.Float32bits(res[m][i]) != math.Float32bits(on[m][i]) {
						d2++
					}
				}
			}
			if len(res) != len(on) || d2 != 0 {
				t.Errorf("C' with expert-major differs from the fully resident build on %d of %d residual elements", d2, total)
			}
		})
	}
}

var (
	emresModel = flag.String("emres.model", "", "a real MoE checkpoint for TestMoEExpertMajorCUDA_residualIdenticalReal (a path, or a name under the models folder)")
	emresRows  = flag.Int("emres.rows", 2100, "prompt rows for TestMoEExpertMajorCUDA_residualIdenticalReal")
	emresCtx   = flag.Int("emres.ctx", 32768, "-ctx for TestMoEExpertMajorCUDA_residualIdenticalReal")
)

// TestMoEExpertMajorCUDA_residualIdenticalReal is TestMoEExpertMajorCUDA_residualIdentical's comparison on a real checkpoint
// loaded as serve loads it with C' expert staging (-emres.model): the expert-major prefill against the per-row path on the f32
// residual of every prompt row, over more rows than one pass, so a later pass's experts meet the cache an earlier one left
// (the expert-major arm must take hits there).
func TestMoEExpertMajorCUDA_residualIdenticalReal(t *testing.T) {
	if *emresModel == "" {
		t.Skip("set -emres.model to a real MoE checkpoint")
	}
	path := *emresModel
	if _, err := os.Stat(path); err != nil {
		path = modelPath(*emresModel)
	}
	if err := gc.Init(); err != nil {
		t.Fatalf("cuInit: %v", err)
	}
	arm := func(on bool) [][]float32 {
		t.Setenv("GOINFER_CUDA_MOE_EXPERT_MAJOR", map[bool]string{true: "1", false: "0"}[on])
		t0 := time.Now()
		mc, err := loadLikeServe(t, path, "-backend", "cuda", "-quant", "int4", "-moe-cache-experts", "-ctx", strconv.Itoa(*emresCtx))
		if err != nil {
			t.Fatalf("load: %v", err)
		}
		defer debug.FreeOSMemory() // the second load's host fit check reads what this one returned
		defer mc.Close()
		r := mustResident(t, mc)
		if batched, why := r.PrefillPath(); !batched || !r.cacheExperts {
			t.Fatalf("batched prefill %v (%s), C' staging %v: not the path under test", batched, why, r.cacheExperts)
		}
		_, _, _, _, _, _, vocab := mc.Dims()
		embs := make([][]float32, *emresRows)
		var s uint32 = 0x9E3779B9
		for i := range embs {
			s = s*1664525 + 1013904223
			embs[i] = slices.Clone(mc.EmbedResidentForTest(int(s>>8) % (vocab - 1)))
		}
		before := cudaMoeExpertMajorRuns
		t1 := time.Now()
		rows, err := r.ResidualAll(context.Background(), embs, 0)
		if err != nil {
			t.Fatalf("ResidualAll: %v", err)
		}
		if ran := cudaMoeExpertMajorRuns != before; ran != on {
			t.Fatalf("expert-major ran = %v with the flag %v: the arm is not the one named", ran, on)
		}
		var hits, misses uint64
		for i := range r.layers {
			if c := r.layers[i].expCache; c != nil {
				hits += c.Hits()
				misses += c.Misses()
			}
		}
		if len(rows) <= r.prefillPassRows() {
			t.Fatalf("%d rows fit one pass of %d: raise -emres.rows so a second pass meets the first one's cache", len(rows), r.prefillPassRows())
		}
		if on && hits == 0 {
			t.Errorf("expert-major took no cache hits over %d passes: a pass does not reach the experts the one before left resident", (len(rows)+r.prefillPassRows()-1)/r.prefillPassRows())
		}
		t.Logf("expert-major=%v: %d rows, pass width %d, %d cache slots, %d hits, %d misses, load %v, prefill %v", on, len(rows), r.prefillPassRows(), r.cacheSlots,
			hits, misses, t1.Sub(t0).Round(time.Millisecond), time.Since(t1).Round(time.Millisecond))
		return rows
	}
	off := arm(false)
	on := arm(true)
	if len(off) != len(on) || len(off) == 0 {
		t.Fatalf("rows off=%d on=%d", len(off), len(on))
	}
	diff, total, rowsDiff, nonFinite := 0, 0, 0, 0
	for m := range off {
		d := 0
		for i := range off[m] {
			if math.Float32bits(off[m][i]) != math.Float32bits(on[m][i]) {
				d++
			}
			if f := float64(on[m][i]); math.IsNaN(f) || math.IsInf(f, 0) {
				nonFinite++
			}
		}
		diff += d
		total += len(off[m])
		if d > 0 {
			rowsDiff++
		}
	}
	if nonFinite != 0 {
		t.Errorf("%d of %d residual elements are not finite", nonFinite, total)
	}
	if diff != 0 {
		t.Fatalf("expert-major differs from the per-row path on %d of %d residual elements (%d of %d rows)", diff, total, rowsDiff, len(off))
	}
	t.Logf("expert-major equals the per-row path on all %d residual elements of %d rows", total, len(off))
}

// TestMoEExpertMajorCUDA_queuedCopiesEqualTheWaitedOnes holds the expert-major prefill with its cache misses queued on
// the DMA stream to the same prefill uploading each miss and waiting, on the f32 residual of every row, through the
// prefill itself. Three slots a layer, so nearly every miss overwrites a slot an expert a few launches back still reads,
// and two passes, so the second meets the cache the first left. The queued arm must issue more queued copies than the
// waited arm (whose only ones are the pass's KV table uploads), or the two arms are one path.
func TestMoEExpertMajorCUDA_queuedCopiesEqualTheWaitedOnes(t *testing.T) {
	testgate.SetForTest(t, &floatActOffForTest, true)
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	if _, err := gc.GetDevice(0); err != nil {
		t.Skipf("no device: %v", err)
	}
	for _, dir := range []string{"../../testdata/qwen3moe-tiny", "../../testdata/qwen3next-tiny", "../../testdata/glm-tiny"} {
		t.Run(dir, func(t *testing.T) {
			if _, err := os.Stat(dir); err != nil && !sharedExpertFixtures[dir] {
				t.Skipf("no fixture at %s: %v", dir, err)
			}
			t.Setenv("GOINFER_MOE_CACHE_EXPERTS", "1")
			t.Setenv("GOINFER_MOE_CACHE_SLOTS", "3")
			t.Setenv("GOINFER_CUDA_MOE_EXPERT_MAJOR", "1")
			mc, err := decoder.Load(dir, decoder.Options{Backend: "cuda", Quant: "int4"})
			if err != nil {
				t.Fatalf("cuda load: %v", err)
			}
			defer mc.Close()
			r := mustResident(t, mc)
			if !r.cacheExperts || !r.overlap {
				t.Fatalf("cacheExperts=%v overlap=%v: the load has no DMA stream to queue on", r.cacheExperts, r.overlap)
			}
			_, _, _, _, _, _, vocab := mc.Dims()
			const M = 40
			embs := make([][]float32, 2*M)
			var s uint32 = 977
			for i := range embs {
				s = s*1664525 + 1013904223
				embs[i] = slices.Clone(mc.EmbedResidentForTest(int(s>>8) % (vocab - 1)))
			}
			arm := func(waited bool) (rows [][]float32, queued int) {
				t.Run(fmt.Sprintf("waited=%v", waited), func(t *testing.T) { // a subtest, so the seam and the trace hook end with the arm
					testgate.SetForTest(t, &r.prefillDMAOff, waited)
					testgate.SetForTest(t, &gpu.TraceForTest, func(ev gpu.TraceEvent) {
						if ev.Op == gpu.TraceUploadAsync {
							queued++
						}
					})
					r.Reset()
					before := cudaMoeExpertMajorRuns
					for p := 0; p < 2; p++ {
						out, e := r.ResidualAll(context.Background(), embs[p*M:(p+1)*M], p*M)
						if e != nil {
							t.Fatalf("ResidualAll pass %d: %v", p, e)
						}
						for _, row := range out {
							rows = append(rows, slices.Clone(row))
						}
					}
					if cudaMoeExpertMajorRuns == before {
						t.Fatal("the prefill did not take the expert-major path")
					}
				})
				return rows, queued
			}
			want, q0 := arm(true)
			got, q1 := arm(false)
			if q1 <= q0 { // the waited arm's count is the prefill's own queued copies, which both arms make
				t.Fatalf("queued copies: %d in the waited arm, %d in the queued arm (want more: the expert copies)", q0, q1)
			}
			if len(want) != 2*M || len(got) != len(want) {
				t.Fatalf("rows: %d waited, %d queued, want %d", len(want), len(got), 2*M)
			}
			diff, total := 0, 0
			for m := range want {
				for i := range want[m] {
					if math.Float32bits(want[m][i]) != math.Float32bits(got[m][i]) {
						diff++
					}
				}
				total += len(want[m])
			}
			if diff != 0 {
				t.Errorf("queued copies differ from waited ones on %d of %d residual elements", diff, total)
			} else {
				t.Logf("queued copies (%d) equal waited ones on all %d residual elements of %d rows", q1, total, len(want))
			}
		})
	}
}

// TestMoEExpertMajorCUDA_queuedCopiesFromUnpinnedStacksAreStaged holds the queued expert copies of a --moe-experts-unpinned
// load, whose expert stacks are pageable file mappings, to the rule that no copy on the DMA stream reads pageable memory:
// every such expert goes through the pinned staging buffer. The prefill runs both arms (waited and queued) over the same
// rows; the queued arm must queue more copies than the waited one (so the lever ran), none of them from a pageable source, and
// its f32 residual must equal the waited arm's bit for bit.
func TestMoEExpertMajorCUDA_queuedCopiesFromUnpinnedStacksAreStaged(t *testing.T) {
	testgate.SetForTest(t, &floatActOffForTest, true)
	requireCUDADevice(t)
	const dir = "../../testdata/qwen3moe-tiny"
	if _, err := os.Stat(dir); err != nil && !sharedExpertFixtures[dir] {
		t.Skipf("no fixture at %s: %v", dir, err)
	}
	t.Setenv("GOINFER_MOE_CACHE_EXPERTS", "1")
	t.Setenv("GOINFER_MOE_CACHE_SLOTS", "3")
	t.Setenv("GOINFER_CUDA_MOE_EXPERT_MAJOR", "1")
	mc, err := decoder.Load(dir, decoder.Options{Backend: "cuda", Quant: "int4", MoEExpertsUnpinned: true})
	if err != nil {
		t.Fatalf("cuda load: %v", err)
	}
	defer mc.Close()
	r := mustResident(t, mc)
	if !r.cacheExperts || !r.overlap {
		t.Fatalf("cacheExperts=%v overlap=%v: the load has no DMA stream to queue on", r.cacheExperts, r.overlap)
	}
	if r.pageableStacks == 0 {
		t.Fatal("the --moe-experts-unpinned load built no pageable expert stack: the test would not exercise one")
	}
	_, _, _, _, _, _, vocab := mc.Dims()
	const M = 40
	embs := make([][]float32, 2*M)
	var s uint32 = 977
	for i := range embs {
		s = s*1664525 + 1013904223
		embs[i] = slices.Clone(mc.EmbedResidentForTest(int(s>>8) % (vocab - 1)))
	}
	arm := func(waited bool) (rows [][]float32, queued, pageable int) {
		t.Run(fmt.Sprintf("waited=%v", waited), func(t *testing.T) { // a subtest, so the seam and the trace hook end with the arm
			testgate.SetForTest(t, &r.prefillDMAOff, waited)
			testgate.SetForTest(t, &gpu.TraceForTest, func(ev gpu.TraceEvent) {
				if ev.Op == gpu.TraceUploadAsync {
					queued++
					if ev.Pageable {
						pageable++
					}
				}
			})
			r.Reset()
			before := cudaMoeExpertMajorRuns
			for p := 0; p < 2; p++ {
				out, e := r.ResidualAll(context.Background(), embs[p*M:(p+1)*M], p*M)
				if e != nil {
					t.Fatalf("ResidualAll pass %d: %v", p, e)
				}
				for _, row := range out {
					rows = append(rows, slices.Clone(row))
				}
			}
			if cudaMoeExpertMajorRuns == before {
				t.Fatal("the prefill did not take the expert-major path")
			}
		})
		return rows, queued, pageable
	}
	want, q0, p0 := arm(true)
	got, q1, p1 := arm(false)
	if q1 <= q0 {
		t.Fatalf("queued copies: %d in the waited arm, %d in the queued arm (want more: the expert copies)", q0, q1)
	}
	if p0 != 0 || p1 != 0 {
		t.Errorf("asynchronous copies from pageable memory: %d of %d in the waited arm, %d of %d in the queued arm (want 0: expert copies are staged through pinned memory)", p0, q0, p1, q1)
	}
	if len(want) != 2*M || len(got) != len(want) {
		t.Fatalf("rows: %d waited, %d queued, want %d", len(want), len(got), 2*M)
	}
	diff, total := 0, 0
	for m := range want {
		for i := range want[m] {
			if math.Float32bits(want[m][i]) != math.Float32bits(got[m][i]) {
				diff++
			}
		}
		total += len(want[m])
	}
	if diff != 0 {
		t.Errorf("queued copies differ from waited ones on %d of %d residual elements", diff, total)
	}
	stage := 0
	if r.pfStage != nil {
		stage = len(r.pfStage.Slice())
	}
	t.Logf("pageableStacks=%d, staging buffer %d bytes; async copies waited=%d queued=%d; pageable-source copies waited=%d queued=%d; %d residual elements compared", r.pageableStacks, stage, q0, q1, p0, p1, total)
}

// loanFixture loads dir with a 4-slot expert cache and passes of 16 rows, and returns its resident and n prompt rows.
func loanFixture(t *testing.T, dir string, n int) (*decoder.Model, *cudaResident, [][]float32) {
	t.Helper()
	if _, err := os.Stat(dir + "/model.safetensors"); err != nil {
		t.Skipf("no fixture: %v", err)
	}
	m, err := decoder.Load(dir, decoder.Options{Backend: "cuda", Quant: "int4", MoECacheExperts: true, MoECacheSlots: 4, MoEWidePrefill: true,
		Knobs: &decoder.Knobs{"GOINFER_PREFILL_CHUNK": "16"}})
	if err != nil {
		t.Skipf("cuda load: %v", err)
	}
	t.Cleanup(func() { m.Close() })
	r := mustResident(t, m)
	if ok, why := r.PrefillPath(); !ok || !r.cacheExperts || r.cacheSlots != 4 {
		t.Fatalf("batched %v (%s), expert cache %v of %d slots", ok, why, r.cacheExperts, r.cacheSlots)
	}
	return m, r, loanRows(m, n)
}

func loanRows(m *decoder.Model, n int) [][]float32 {
	_, _, _, _, _, _, vocab := m.Dims()
	rows := make([][]float32, n)
	s := uint32(4242)
	for i := range rows {
		s = s*1664525 + 1013904223
		rows[i] = slices.Clone(m.EmbedResidentForTest(int(s>>8) % (vocab - 1)))
	}
	return rows
}

func loanSameBits(a, b []float32) bool {
	return slices.EqualFunc(a, b, func(x, y float32) bool { return math.Float32bits(x) == math.Float32bits(y) })
}

// TestExpertLoan_bitExactTiny: a prompt read in one wide pass on lent memory gives the logits of its 16-row passes, and so do the
// decode steps after it; the cache shrinks for the pass and is whole when the prefill returns, with the experts it kept.
func TestExpertLoan_bitExactTiny(t *testing.T) {
	for _, dir := range []string{"../../testdata/qwen3moe-tiny", "../../testdata/gemma4-moe-kv-tiny32", "../../testdata/qwen3next-tiny", "../../testdata/glm-tiny"} {
		t.Run(dir, func(t *testing.T) {
			m, r, rows := loanFixture(t, dir, 48)
			prompt, steps := rows[:40], rows[40:]
			topK := r.topK
			run := func(force expertloan.Plan) (out [][]float32, widest, fewest int) {
				r.loan.force = force
				r.Reset()
				fewest = r.cacheSlots
				testgate.SetForTest(t, &prefillPassDoneForTest, func() { fewest = min(fewest, r.cacheSlots) })
				testgate.SetForTest(t, &prefillScratchSeenForTest, func(b int64) { widest = max(widest, int(b)/4/r.hidden) })
				lg, err := r.PrefillLast(context.Background(), prompt, 0)
				if err != nil {
					t.Fatal(err)
				}
				testgate.SetForTest(t, &prefillPassDoneForTest, nil)
				testgate.SetForTest(t, &prefillScratchSeenForTest, nil)
				out = append(out, slices.Clone(lg))
				if r.cacheSlots != 4 || r.loan.ledger.Rows() != 0 {
					t.Fatalf("after the prompt: %d slots, a loan of %d rows", r.cacheSlots, r.loan.ledger.Rows())
				}
				for i, e := range steps {
					lg, err := r.Forward(e, len(prompt)+i)
					if err != nil {
						t.Fatal(err)
					}
					out = append(out, slices.Clone(lg))
				}
				return out, widest, fewest
			}
			narrow, w0, s0 := run(expertloan.Plan{})
			if s0 != 4 {
				t.Fatalf("with no loan the cache went to %d slots", s0)
			}
			wide, w1, _ := run(expertloan.Plan{Rows: 64, Slots: topK})
			two, _, s2 := run(expertloan.Plan{Rows: 32, Slots: topK})
			if w1 <= w0 {
				t.Errorf("the widest buffer held %d rows with a loan, %d without: no wide pass ran", w1, w0)
			}
			if s2 != topK {
				t.Errorf("between two wide passes the cache had %d slots, want the loan's %d", s2, topK)
			}
			for i := range narrow {
				if !loanSameBits(narrow[i], wide[i]) || !loanSameBits(narrow[i], two[i]) {
					t.Fatalf("output %d of %d differs with a loan", i, len(narrow))
				}
			}
			_ = m
		})
	}
}

// TestExpertLoan_resizeKeepsExperts: an expert that stays resident through a shrink and a growth is not uploaded again, and
// reads the same bytes.
func TestExpertLoan_resizeKeepsExperts(t *testing.T) {
	_, r, rows := loanFixture(t, "../../testdata/qwen3moe-tiny", 4)
	want, err := r.Forward(rows[0], 0)
	if err != nil {
		t.Fatal(err)
	}
	want = slices.Clone(want)
	r.Reset()
	before, _ := r.ExpertCacheStats()
	for _, n := range []int{2, 4} {
		if err := r.do(func() error { _, e := expertSlots{r}.Resize(n); return e }); err != nil {
			t.Fatal(err)
		}
	}
	got, err := r.Forward(rows[0], 0)
	if err != nil {
		t.Fatal(err)
	}
	after, _ := r.ExpertCacheStats()
	if after.Misses != before.Misses {
		t.Errorf("the same token missed %d experts after a shrink to its own top-k and back, want 0", after.Misses-before.Misses)
	}
	if !loanSameBits(want, got) {
		t.Error("the experts a resize carried over give other logits")
	}
}

// TestExpertLoan_endsOnEveryPath: a cancelled prompt and a resize by another caller in the middle of one both end the loan.
func TestExpertLoan_endsOnEveryPath(t *testing.T) {
	m, r, rows := loanFixture(t, "../../testdata/qwen3moe-tiny", 60)
	r.loan.force = expertloan.Plan{Rows: 32, Slots: 2}
	ctx, cancel := context.WithCancel(context.Background())
	testgate.SetForTest(t, &prefillPassDoneForTest, func() { cancel() })
	if _, err := r.PrefillLast(ctx, rows, 0); !errors.Is(err, context.Canceled) {
		t.Fatalf("a cancelled prompt: %v", err)
	}
	if r.cacheSlots != 4 || r.loan.ledger.Rows() != 0 {
		t.Errorf("after a cancelled prompt: %d slots, a loan of %d rows", r.cacheSlots, r.loan.ledger.Rows())
	}
	testgate.SetForTest(t, &prefillPassDoneForTest, nil)
	r.Reset()
	want, err := r.PrefillLast(context.Background(), rows, 0)
	if err != nil {
		t.Fatal(err)
	}
	passes := 0
	testgate.SetForTest(t, &prefillPassDoneForTest, func() {
		if passes++; passes == 1 {
			if n, err := m.ResizeExpertCache(0); err != nil || n != 4 {
				t.Errorf("a resize during the loan: %d slots, %v; want the whole cache", n, err)
			}
		}
	})

	r.Reset()
	got, err := r.PrefillLast(context.Background(), rows, 0)
	if err != nil {
		t.Fatal(err)
	}
	if passes != 3 || r.cacheSlots != 4 { // 32 rows, then 16 and 12 once the loan is gone
		t.Errorf("%d passes and %d slots, want 3 and 4", passes, r.cacheSlots)
	}
	if !loanSameBits(want, got) {
		t.Error("the prompt's logits changed when its loan ended half way")
	}
}

// TestExpertLoan_markFiresAtOrdinaryBoundaries: a mark on the ordinary pass grid fires inside a wide pass's span.
func TestExpertLoan_markFiresAtOrdinaryBoundaries(t *testing.T) {
	_, r, rows := loanFixture(t, "../../testdata/qwen3moe-tiny", 60)
	r.loan.force = expertloan.Plan{Rows: 64, Slots: 2}
	for _, mark := range []int{16, 32, 17} {
		r.Reset()
		var at []int
		if _, err := r.PrefillLastMarked(context.Background(), rows, 0, mark, func(pos int) { at = append(at, pos) }); err != nil {
			t.Fatal(err)
		}
		want := []int{mark}
		if mark%16 != 0 {
			want = nil
		}
		if !slices.Equal(at, want) {
			t.Errorf("a mark at %d fired at %v, want %v", mark, at, want)
		}
	}
}

// peakLeaser records the most device bytes leased at once on the scratch line.
type peakLeaser struct {
	gpu.Leaser
	now, peak int64
}

func (p *peakLeaser) Lease(onDevice bool, line string, requested, charged int64) func() {
	done := func() {}
	if p.Leaser != nil {
		done = p.Leaser.Lease(onDevice, line, requested, charged)
	}
	if !onDevice || line != mem.LineScratch {
		return done
	}
	p.now += charged
	p.peak = max(p.peak, p.now)
	return func() { p.now -= charged; done() }
}

// TestExpertLoan_passIsPriced: a pass leases no more scratch than passPrice's terms at its own length, which a loan makes room for, and the
// experts' share of the price is most of what the M-row buffers leave out.
func TestExpertLoan_passIsPriced(t *testing.T) {
	for _, dir := range []string{"../../testdata/qwen3moe-tiny", "../../testdata/gemma4-moe-kv-tiny32", "../../testdata/qwen3next-tiny", "../../testdata/glm-tiny"} {
		t.Run(dir, func(t *testing.T) {
			_, r, rows := loanFixture(t, dir, 48)
			r.loan.force = expertloan.Plan{Rows: 48, Slots: r.topK}
			p := &peakLeaser{Leaser: r.dev.Leaser()}
			r.dev.SetLeaser(p)
			defer r.dev.SetLeaser(p.Leaser)
			if _, err := r.PrefillLast(context.Background(), rows, 0); err != nil {
				t.Fatal(err)
			}
			plain := r.PrefillScratchBytes(48)
			price := plain + r.PrefillSpanScratchBytes(48, 48) + r.expertPassBytes(48)
			t.Logf("a 48-row pass: %d B leased at once, priced %d B, %d B of it the experts'", p.peak, price, r.expertPassBytes(48))
			if p.peak > price {
				t.Errorf("the pass leased %d B, over its price %d", p.peak, price)
			}
			if p.peak <= plain {
				t.Errorf("the pass leased %d B, within the M-row buffers' %d: the experts' share was not seen", p.peak, plain)
			}
		})
	}
}

// loanPlanResident is a resident with a 35B-like expert cache (40 routed layers, 52 slots, top-k 8) and no device.
func loanPlanResident(knob string, on bool) *cudaResident {
	r := &cudaResident{hidden: 2048, inter: 2048, nH: 16, ctxCap: 32768, layers: make([]cudaLayer, 40)}
	r.moeInter, r.sharedInter, r.nE, r.topK = 512, 512, 256, 8
	r.cacheExperts, r.cacheSlots = true, 52
	r.loan = expertLoan{on: on, priced: true}
	r.planSlotGeom = &slotGeom{n: 40, strides: []int64{1 << 20, 128 << 10, 512 << 10, 64 << 10}}
	for l := range r.layers {
		r.layers[l].qDim, r.layers[l].kvDim = 4096, 512
	}
	r.knob = func(name string) (string, bool) { return knob, knob != "" && name == "GOINFER_PREFILL_CHUNK" }
	return r
}

// tight is free VRAM after a build that holds a 1,024-row pass beside the whole cache of loanPlanResident and not a 2,048-row one.
const tight = 400 << 20

// TestExpertLoan_bannerNamesWhatFits: whatever width the operator names, the width the build's line and the path report give for
// a pass beside the whole cache is one the card has room for, and the loan's line gives a width that fits beside the slots it names.
func TestExpertLoan_bannerNamesWhatFits(t *testing.T) {
	const free = tight
	for _, c := range []struct {
		knob string
		on   bool
		loan int // the loan's pass width, 0 for none
	}{{"", true, 4096}, {"4096", true, 4096}, {"2048", true, 2048}, {"256", true, 0}, {"", false, 0}, {"2048", false, 0}, {"4096", false, 0}} {
		r := loanPlanResident(c.knob, c.on)
		w, line := r.prefillWidthChoice(free)
		r.prefillWidth = w
		base, room := r.PrefillChunkRows(), int64(free)-allocFloorBytes
		if got := r.passPrice(base); got > room {
			t.Errorf("knob %q, loan %v: passes of %d rows take %d MiB, and %d are free", c.knob, c.on, base, got>>20, room>>20)
		}
		if want := fmt.Sprintf("passes take up to %d rows\n", base); !strings.Contains(line, want) {
			t.Errorf("knob %q, loan %v: the line %q does not say %q", c.knob, c.on, line, want)
		}
		p := r.loanPlan(r.ctxCap, base, r.cacheSlots)
		if p.Rows != c.loan {
			t.Errorf("knob %q, loan %v: a loan of %d rows, want %d", c.knob, c.on, p.Rows, c.loan)
		}
		if said := strings.Contains(line, fmt.Sprintf("keeps %d of its 52 slots/layer", p.Slots)); said != (c.loan > 0) {
			t.Errorf("knob %q, loan %v: the line %q, the loan %+v", c.knob, c.on, line, p)
		}
		if said := strings.Contains(r.loanNote(), fmt.Sprint(p.Rows)); said != (c.loan > 0) {
			t.Errorf("knob %q, loan %v: the path report says %q", c.knob, c.on, r.loanNote())
		}
		if freed := fitdecide.SlotRequirement(52, 40, r.planSlotGeom.strides) - fitdecide.SlotRequirement(p.Slots, 40, r.planSlotGeom.strides); c.loan > 0 && r.passPrice(p.Rows) > room+freed {
			t.Errorf("knob %q: the loan %+v does not fit", c.knob, p)
		}
	}
	// The same width with the experts' scratch left out of the price: the line then names passes the card has no room for.
	r := loanPlanResident("2048", false)
	r.loan.priced = false
	r.prefillWidth, _ = r.prefillWidthChoice(tight)
	if rows := r.PrefillChunkRows(); loanPlanResident("2048", false).passPrice(rows) <= tight-allocFloorBytes {
		t.Errorf("unpriced, passes of %d rows fit: this test cannot fail", rows)
	}
}
