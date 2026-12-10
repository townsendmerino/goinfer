//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strconv"
	"testing"
	"time"

	gc "github.com/eitamring/gocudrv/cuda"
	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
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
	floatActOffForTest = true
	t.Cleanup(func() { floatActOffForTest = false })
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
	floatActOffForTest = true
	t.Cleanup(func() { floatActOffForTest = false })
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
				r.prefillDMAOff = waited
				defer func() { r.prefillDMAOff = false }()
				t.Run(fmt.Sprintf("waited=%v", waited), func(t *testing.T) { // a subtest, so the trace hook ends with the arm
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
		r.prefillDMAOff = waited
		defer func() { r.prefillDMAOff = false }()
		t.Run(fmt.Sprintf("waited=%v", waited), func(t *testing.T) { // a subtest, so the trace hook ends with the arm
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
	if r.dmaStage != nil {
		stage = len(r.dmaStage.Slice())
	}
	t.Logf("pageableStacks=%d, staging buffer %d bytes; async copies waited=%d queued=%d; pageable-source copies waited=%d queued=%d; %d residual elements compared", r.pageableStacks, stage, q0, q1, p0, p1, total)
}
