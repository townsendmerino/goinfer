//go:build cuda && goinfer_testhooks

// Test-only hooks, compiled only under -tags goinfer_testhooks so they are not part of the public API (RELEASING.md).
// Mirrors decoder/testhooks.go and gpu/testhooks.go. Hand-maintained: there is no //go:generate directive and nothing
// regenerates it.

package cuda

import (
	"fmt"
	"time"

	gpu "github.com/townsendmerino/goinfer/backend/cuda/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder/resident"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// ArgmaxForTest runs the resident's on-device argmax_reduce over caller-supplied logits and returns the chosen index,
// the seam the tie-break gate uses to feed exact-tie inputs a real forward would almost never produce. len(logits) must
// be <= r.vocab (it reuses the resident's logits/argIdx buffers); the launch geometry is ForwardArgmax's.
func (r *cudaResident) ArgmaxForTest(logits []float32) (int, error) {
	var id int
	err := r.do(func() error {
		if e := gpu.Upload(r.logits, logits); e != nil {
			return e
		}
		var e error
		id, e = r.argmaxPick(len(logits))
		return e
	})
	return id, err
}

// ArgmaxRowsForTest runs the resident's argmaxRows (argmax_rows and its readback, the verify tail's and the drafter head's)
// over caller-supplied rows, each r.vocab wide, in the verify tail's logitsB, and returns the ids.
func (r *cudaResident) ArgmaxRowsForTest(rows [][]float32) ([]int, error) {
	M := len(rows)
	flat := make([]float32, 0, M*r.vocab)
	for m, row := range rows {
		if len(row) != r.vocab {
			return nil, fmt.Errorf("ArgmaxRowsForTest: row %d is %d wide, want the vocabulary's %d", m, len(row), r.vocab)
		}
		flat = append(flat, row...)
	}
	ids := make([]int, M)
	err := r.do(func() error {
		defer r.onLine(mem.LineScratch)()
		if M > r.logitsBCap {
			if r.logitsBCap > 0 {
				r.dev.ReleaseBuf(r.logitsB)
				r.dev.ReleaseBuf(r.logitsBIdx)
			}
			r.logitsB = r.af(M * r.vocab)
			r.logitsBIdx = r.ai(M)
			r.logitsBCap = M
		}
		if e := gpu.Upload(r.logitsB, flat); e != nil {
			return e
		}
		return r.argmaxRows(r.logitsB, r.logitsBIdx, M, ids)
	})
	return ids, err
}

// MoeSwigluForTest runs the resident's fused gate||up SwiGLU split (launchGluSplit, the dispatch the routed, shared and
// gemma-4 MoE experts use) over a crafted [gate|up] buffer and returns the f32 pre-quant output (glu_quant's dscratch =
// r.moeScr). It is the wiring gate for a gOff/uOff swap in launchGluSplit, which would compute silu(up)*gate: the
// end-to-end MoE parity cosine cannot catch that on random-weight experts, but it is obvious here where gate != up.
// len(gate) must be <= r.moeInter.
func (r *cudaResident) MoeSwigluForTest(gate, up []float32) ([]float32, error) {
	out := make([]float32, len(gate))
	err := r.do(func() error {
		gu := make([]float32, 2*len(gate))
		copy(gu, gate)
		copy(gu[len(gate):], up)
		if e := gpu.Upload(r.moeGU, gu); e != nil {
			return e
		}
		if e := r.launchGluSplit(r.moeGU, len(gate), r.moeQ, r.moeSc, r.moeScr); e != nil {
			return e
		}
		if e := r.stream.Sync(); e != nil {
			return e
		}
		return gpu.Download(r.moeScr, out)
	})
	return out, err
}

// CacheStatsForTest sums the LRU cache hits/misses across all layers. A miss is one expert's H2D DMA; hits/(hits+misses)
// is the fraction of per-token expert bytes that reuse saves.
func (r *cudaResident) CacheStatsForTest() (hits, misses uint64) {
	for i := range r.layers {
		if c := r.layers[i].expCache; c != nil {
			hits += c.Hits()
			misses += c.Misses()
		}
	}
	return hits, misses
}

// PerLayerCacheStatsForTest returns hits/misses for every MoE layer individually, in layer order (dense layers report
// 0/0), the per-layer breakdown CacheStatsForTest's sum discards: is C's per-layer slot budget wasted on some layers and
// starved on others, or is demand even across layers?
func (r *cudaResident) PerLayerCacheStatsForTest() (hits, misses []uint64) {
	hits = make([]uint64, len(r.layers))
	misses = make([]uint64, len(r.layers))
	for i := range r.layers {
		if c := r.layers[i].expCache; c != nil {
			hits[i], misses[i] = c.Hits(), c.Misses()
		}
	}
	return hits, misses
}

// PagerStageStatsForTest sums the expert pager's demand accounting across layers: stages is the number of staging events
// (one per routed MoE layer per forward position), distinct the total number of unique experts those stages asked for.
// Zero unless the model runs C' expert staging (GOINFER_MOE_CACHE_EXPERTS). distinct/stages separates two cases that
// wall-clock cannot: if a width-K verify presented all K positions' routing to the pager in one event, the ratio would
// rise with K and a slot budget tuned on decode traffic could be blown by a verify; if verify walks position by
// position, it stays at topK for every K.
func (r *cudaResident) PagerStageStatsForTest() (stages, distinct uint64) {
	for i := range r.layers {
		if c := r.layers[i].expCache; c != nil {
			stages += c.Stages()
			distinct += c.Distinct()
		}
	}
	return stages, distinct
}

// ResetPagerStatsForTest zeroes every layer's hit/miss and demand counters so one arm's numbers describe that arm;
// otherwise each arm reports the running total of all before it, a cumulative average that lags hardest where the arms
// differ.
func (r *cudaResident) ResetPagerStatsForTest() {
	for i := range r.layers {
		if c := r.layers[i].expCache; c != nil {
			c.ResetStats()
		}
	}
}

// CacheSlotsForTest is the per-layer slot depth the resident actually built, which is not always the requested one:
// capSlots caps the request to measured free VRAM, so an over-request degrades to fewer slots rather than failing. A
// slot-ladder arm that reported its request would collapse its top rungs into one.
func (r *cudaResident) CacheSlotsForTest() int { return r.cacheSlots }

// LoraCacheStatsForTest reports SetAdapter's bind counters: uploads is how many binds transferred an adapter to the
// device, hits how many reused the cached one.
func (r *cudaResident) LoraCacheStatsForTest() (uploads, hits uint64) {
	_ = r.do(func() error {
		uploads, hits = r.lora.uploads, r.lora.hits
		return nil
	})
	return uploads, hits
}

// TopKForTest runs the resident's on-device top-K over caller-supplied logits (len ≤ r.vocab) and
// returns the decoded row — the seam the kernel gates use to feed exact-tie, ±0 and short-vocab rows a
// real forward would (almost) never produce. It goes through topkReadback, the same launch-and-unpack
// ForwardTopK runs.
func (r *cudaResident) TopKForTest(logits []float32, k int, temperature float64, wantZ bool) (resident.TopKRow, error) {
	var row resident.TopKRow
	err := r.do(func() error {
		if e := gpu.Upload(r.logits, logits); e != nil {
			return e
		}
		var e error
		row, e = r.topkReadback(len(logits), k, temperature, wantZ)
		return e
	})
	return row, err
}

// TopKLaunchForTest runs the top-K over whatever r.logits currently holds (no upload) and decodes the
// row: the per-token cost the decode loop actually pays after a forward, without the H2D the other hook
// adds. Timing instrument only.
func (r *cudaResident) TopKLaunchForTest(v, k int, temperature float64, wantZ bool) error {
	return r.do(func() error {
		_, e := r.topkReadback(v, k, temperature, wantZ)
		return e
	})
}

// GumbelForTest runs the resident's on-device Gumbel-max draw over caller-supplied logits (len ≤ r.vocab) for an
// explicit (seed, draw), returning the id — the seam TestGumbelDeviceAgreesWithHost uses to compare the kernel
// with decoder's reference implementation on rows a real forward would not produce.
func (r *cudaResident) GumbelForTest(logits []float32, temperature float64, seed, draw uint64) (int, error) {
	var id int
	err := r.do(func() error {
		if e := gpu.Upload(r.logits, logits); e != nil {
			return e
		}
		var e error
		id, e = r.gumbelPick(len(logits), float32(1/temperature), seed, draw)
		return e
	})
	return id, err
}

// SetSMShapeForTest makes every cudaResident built after this call size its wave-based fused-projection grids as if the
// device had sms multiprocessors, threadsPerSM resident threads and smemPerSM bytes of shared memory per multiprocessor,
// and returns the restore. It changes only the numbers waveRowsPerWarp sees: the kernels are bit-identical for any
// rows-per-warp, so a decode under a forced shape must equal the real one. Set it BEFORE the model loads; BuildResident
// reads the shape once.
func SetSMShapeForTest(sms, threadsPerSM, smemPerSM int) (restore func()) {
	prev := smShapeOverride
	smShapeOverride = func() (int, int, int, bool) { return sms, threadsPerSM, smemPerSM, true }
	return func() { smShapeOverride = prev }
}

// prefillPlant is the batched prefill walk's planted defect (prefillPlantKind), set and restored by OP4cu-d1's D1-2 only; in other
// builds it is the constant prefillPlantNone (prefill_plant_off.go).
var prefillPlant prefillPlantKind

// prefillStepsBuildChecksOffForTest skips the build's two checks on the batched prefill steps (that they equal the flags' choice,
// and that a model the batched guards admit has them on every layer), so D1-1 can compare steps a regression got wrong instead of
// meeting a declined build. prefillStepsEmptyLayerForTest (>= 0) builds that layer with no steps. Both are set by tests only.
var (
	prefillStepsBuildChecksOffForTest bool
	prefillStepsEmptyLayerForTest     = -1
)

// RoutedClassProfForTest reports the sync-bounded decode split of the routed layers that are not Gemma 4's parallel block (see
// expertStream.profPre): pre (mixer, projections, router), rt (the routing round trip), routed (the routed experts), shared (the
// shared expert), head (final norm and LM head). Zero unless GOINFER_MOE_CACHE_PROF is set and the experts are cached. Each class
// drains the stream at its end, so each carries its own launch latency and the profiled token is slower than an unprofiled one.
func (r *cudaResident) RoutedClassProfForTest() (pre, rt, routed, shared, head time.Duration) {
	return r.profPre, r.profRT, r.profSegC, r.profShared, r.profHead
}

// ResetDecodeProfForTest zeroes every decode profiling accumulator, so a harness can read one cell's split.
func (r *cudaResident) ResetDecodeProfForTest() {
	r.profStall, r.profHost, r.profDMA, r.profCalls = 0, 0, 0, 0
	r.profBatchTime, r.profSyncCalls = 0, 0
	r.profWBytes, r.profSBytes, r.profWCalls, r.profSCalls = 0, 0, 0, 0
	r.profAttn, r.profDense, r.profRouter, r.profClear, r.profRT, r.profSegC, r.profHead = 0, 0, 0, 0, 0, 0, 0
	r.profPre, r.profShared = 0, 0
}

// SetCacheProfForTest turns the sync-bounded decode profiler on or off between tokens on a loaded model.
func (r *cudaResident) SetCacheProfForTest(on bool) { r.cacheProf = on }

// SetRouteRecordForTest installs (or, with nil, removes) the per-layer routing hook loadRoutedExperts calls once per routed
// layer per decode row with that row's routed expert ids in rank order. ids is the resident's scratch: copy it.
func (r *cudaResident) SetRouteRecordForTest(f func(layer int, ids []uint32)) { r.routeRecord = f }
