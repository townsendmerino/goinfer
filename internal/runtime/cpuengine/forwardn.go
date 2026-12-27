package cpuengine

import (
	"context"
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"

	"github.com/townsendmerino/aikit/v2/linalg"

	"github.com/townsendmerino/aikit/v2/linalg/attn"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/decoder/interp"
	"github.com/townsendmerino/goinfer/internal/runtime/normact"
)

// CPUFastAttention reports whether the live environment enables f32 prefill attention (GOINFER_CPU_FAST_ATTENTION; on unless
// set to "0", which is what --cpu-exact-prefill sets). It is the reading for a hand-built caller with no Model; a loaded model
// reads its own snapshot through (*Model).cpuFastAttention. It is read only here: every consumer receives the answer as an
// explicit argument, so no path can pick it up by accident (see runLayersFromEmbedN).
//
// Enabling it gives up two of the exact (acc64) path's guarantees for the model: spec-decode verify == sequential greedy
// (structurally prevented from applying there) and decode == prefill. A long prompt can therefore produce a different response at
// temperature 0 than under the exact kernel; decode itself is untouched. It also gives up split-invariance: f32 reassociation makes
// a prompt's KV depend on how the prompt was chunked, so a Session (a warm prefix, then a divergent suffix) stops matching a
// one-shot generate over the same tokens. That divergence is accepted (operator decision). TestSessionFastAttnDivergence pins
// it; the equality itself is gated under the exact kernel by TestSessionNgramSpecParity.
//
// It is floored by prompt length (FastAttnMinPrompt). MoE is deliberately not excluded, and nothing here checks the arch.
// Evidence, measured figures and the decision record: docs/code-notes/decoder.md#CPUFastAttention.
func CPUFastAttention() bool { return knobCPUFastAttention(nil) }

// CPUFastAttention is the per-model form: off when this model was loaded with Options.ExactPrefill or its attention carries learned
// sinks (gpt-oss), else the env var's answer. gpt-oss's f32 batched attention failed its fidelity gate against the exact path
// (docs/measurements/gptoss-cpu-prefill-2026-11-23, the f32-attention gate), so its batched prefill always runs the exact kernel.
func (m *Engine) CPUFastAttention() bool {
	if m.W != nil && m.W.Arch != nil && m.W.Arch.HasAttnSinks() {
		return false
	}
	return !m.ExactPrefill && knobCPUFastAttention(m.Knobs)
}

// FastAttnMinPrompt is the prompt length (K, the suffix being prefilled) below which f32 prefill attention is not used, even
// when enabled: attention is O(K*nKeys), so the win grows with K while the divergence does not, and a short prompt gets a
// different answer for almost nothing.
//
// 512 is a judgement, not a measured crossover (the smallest K measured with a win over ~15%); a sweep that finds one should move
// it and say so. It is deliberately not configurable: a knob would be another way for prefill numerics to vary between two runs
// of the same build. Measurements: docs/code-notes/decoder.md#FastAttnMinPrompt.
const FastAttnMinPrompt = 512

// attnHeadsParThreshold is the per-call work (K*nKeys, the QKᵀ/AV size driver) below which AttendBatchedHeads runs its heads
// serially through pool[0] instead of fanning out: the same "small work stays serial" rule Int4ParThreshold applies. It is 0, so
// the fan-out is never skipped on size.
const attnHeadsParThreshold = 0

// AttnGroupedNEONSize is one query-head group size (NumHeads/NumKVHeads) that aikit's grouped acc64 kernels
// (MatmulQKAcc64Group/MatmulAVAcc64Group) take on every architecture that has them. groupedAVDims lists them all.
const AttnGroupedNEONSize = 6

// attnGroupedNEONBlock is the 6- and 7-head grouped kernels' own block width (8 keys per QK block, 8 dims per AV block).
const attnGroupedNEONBlock = 8

// groupedAVDims is the width in dims of the scores·V slices groupedLayer hands out for KV heads that group query heads share, or 0
// for a group size where aikit's grouped kernels gain nothing over separate heads, which keeps the per-head path.
//
// The width follows the kernel. The 6- and 7-head kernels convert each score as they use it and run best on their own 8-dim block.
// The amd64 kernels behind 2, 4 and 8 heads widen every score once per call, so a slice has to be wide enough to earn that back.
// Neither width suits the other kernel (docs/code-notes/decoder.md#groupedAVDims).
func groupedAVDims(group int, f16 bool) int {
	amd64 := runtime.GOARCH == "amd64"
	ported := amd64 || runtime.GOARCH == "arm64"
	switch group {
	case 6:
		if ported || !f16 {
			return attnGroupedNEONBlock
		}
	case 7:
		if ported {
			return attnGroupedNEONBlock
		}
	case 2, 4, 8:
		if amd64 {
			return 32
		}
	}
	return 0
}

// attnGroupedQKGrain is the key-chunk width handed out by groupedLayer's dynamic work-stealing QK phase.
const attnGroupedQKGrain = 64

// AttnGroupedMinKeys is the number of attended keys below which the per-head path runs unchanged. 128 is the smallest depth
// either record below measured a win at: a conservative floor, not the cache probe's own crossover (the cache already dedups a GQA
// group's shared reads below roughly K=1024). Records: docs/measurements/r13-distinct-bytes-probe-2026-09-19.md and
// docs/measurements/r13-neon-kernel-ab-2026-09-20.md.
const AttnGroupedMinKeys = 128

// knobSet.attnGrouped (knobs.go) reports whether the grouped-kernel decode path may run; on unless GOINFER_ATTN_GROUPED=0, which
// restores the per-head path. The path also needs AttnGroupedKernels (cpu_tuning_*.go) and a group size groupedAVDims lists.

// AttnGroupedRuns counts kvAttend.groupedHeads/groupedLayer dispatches. Bit-identity hides dispatch inertness (a grouped path
// that never runs passes every correctness gate), so a test asserts it nonzero above AttnGroupedMinKeys and zero below;
// MoEExpertMajorRuns (mlp.go) is the same idiom.
var AttnGroupedRuns int64

// CanBatchN reports whether the batched M=K path applies: K>1 on a family without its own sequential forward, with a gated MLP
// and no learned position embedding (GPT-2-style models take the sequential fallback). Sparse MoE batches its attention, but its
// FFN stays per row because the router picks different experts per token.
func (m *Engine) CanBatchN(K int) bool {
	// The program decides (program.batchEligible), not a family list: a restated list once fell a family behind, and a 2-token
	// prompt ran the dense attention stack over conv layers that load no q/k/v/o.
	return K > 1 && m.W.Embed.Rows() != 0 && m.Program().BatchEligible()
}

// HasRecurrentState reports whether this model carries state mutated in place per token (a conv window, an SSM state, a
// linear-attention state), which no positional rewind can restore. It is the arch-side view of Cache.HasRecurrentState(), read
// from the dispatch table's Recurrent bit so it can be asked before any cache exists (the resident path has none).
//
// One predicate, read everywhere (specRollbackSafe, resident_reuse.go, generate_vl.go): a second hand-written family list is how
// a family gets missed at a consumer. A new state kind is added to the dispatch table once and every caller follows.
func (m *Engine) HasRecurrentState() bool {
	// Nil-safe because residentReuseLen is reachable from a Model with no weights loaded (its unit test builds one). A model with no
	// arch has no family and so no recurrent state.
	if m == nil || m.W == nil || m.W.Arch == nil {
		return false
	}
	return m.W.Arch.Recurrent()
}

// ForwardLayersN runs the embedding + all transformer layers + final norm over
// the K tokens in ids — appended as the next K positions of cache — and returns
// the [K, HiddenDim] post-final-norm hidden states (the LM head is the caller's).
// The weight matmuls run at M=K, so each weight streams from memory once and is
// reused across the K rows (aikit's column-blocked W8A8 kernel); attention stays
// per-position and causal. Bit-identical to K sequential forwards. Assumes
// canBatchN(len(ids)) — callers check.
func (m *Engine) ForwardLayersN(reqCtx context.Context, ids []int, cache *Cache, fastAttn bool) ([]float32, error) {
	t0 := CostStart(cache)
	h := m.EmbedN(ids)
	if cache.Cost != nil {
		m.CountEmbed(cache, len(ids), false, t0)
	}
	return m.RunLayersFromEmbedN(reqCtx, h, cache, fastAttn)
}

// EmbedN returns the [K*HiddenDim] embedding rows for ids (the per-row token embed
// times any embedding scale) — the text input to the batched stack.
func (m *Engine) EmbedN(ids []int) []float32 {
	return m.EmbedNInto(make([]float32, len(ids)*m.W.Arch.HiddenDim), ids)
}

// EmbedNInto is embedN into h, which holds exactly len(ids)*HiddenDim floats.
func (m *Engine) EmbedNInto(h []float32, ids []int) []float32 {
	hidden := m.W.Arch.HiddenDim
	for i, id := range ids {
		m.W.Embed.Row(id, h[i*hidden:i*hidden+hidden])
	}
	emb := m.Program().Embed
	if emb.PreScaleNormEps != 0 {
		if m.W.Arch.Inkling2Head == nil {
			panic("decoder: pre-scale embedding norm without Inkling 2 head weights")
		}
		normact.RMS(h, m.W.Arch.Inkling2Head.EmbedNorm, len(ids), hidden, emb.PreScaleNormEps, false)
	}
	if emb.Scale != 0 && emb.Scale != 1 {
		s := float32(emb.Scale)
		for i := range h {
			h[i] *= s
		}
	}
	if emb.NormEps != 0 {
		if len(m.W.Arch.EmbedNorm) == 0 {
			panic("decoder: post-scale embedding norm without EmbedNorm weights")
		}
		normact.RMS(h, m.W.Arch.EmbedNorm, len(ids), hidden, emb.NormEps, false)
	}
	return h
}

// RunLayersFromEmbedN runs the batched layer stack over K pre-embedded rows
// h [K*HiddenDim] — the batched analog of the streaming runLayersFromEmbed, so a
// multimodal caller can inject projected vision embeddings at <image> positions
// (and SetImageBlocks for the bidirectional mask) before the forward. Text rows
// must already carry the embedding scale; injected vision rows are raw (HF's
// masked_scatter overwrites the scaled placeholder embed). Returns the [K,
// HiddenDim] post-final-norm hidden states (the LM head is the caller's).
func (m *Engine) RunLayersFromEmbedN(reqCtx context.Context, h []float32, cache *Cache, fastAttn bool) ([]float32, error) {
	return m.RunLayersFromEmbedNFloor(reqCtx, h, cache, fastAttn, len(h)/m.W.Arch.HiddenDim, nil)
}

// RunLayersFromEmbedNFloor is runLayersFromEmbedN with the fast-attention floor keyed on floorK, the length of the whole
// suffix being prefilled, rather than on this pass's rows: a chunked prefill (Model.PrefillLogits) passes every chunk the
// suffix's length, so a short last chunk keeps the suffix's attention path and its rows equal a single pass's.
func (m *Engine) RunLayersFromEmbedNFloor(reqCtx context.Context, h []float32, cache *Cache, fastAttn bool, floorK int, ps *PrefillPassScratch) ([]float32, error) {
	if m.W.Arch.Bidirectional && cache.ImgBlocks == nil && cache.TreeMask == nil && cache.Seams.WalkBatchPlant != PlantBatchNoBidirectional {
		K := len(h) / m.W.Arch.HiddenDim
		if K > 1 {
			start := cache.Pos()
			cache.SetImageBlocks([][2]int{{start, start + K}})
		}
	}
	return m.WalkBatch(reqCtx, m.Program(), h, cache, fastAttn, floorK, ps, nil)
}

// attnTask is one unit of work handed to attnWorkerPool: run fn over the
// caller's own [lo,hi) slice, tagged with worker index w so fn can index its
// own per-worker scratch (pool[w] in kvAttend.groupedLayer).
type attnTask struct {
	fn        func(w, lo, hi int)
	w, lo, hi int
	done      *sync.WaitGroup
}

// attnWorkerPool is a small set of long-lived goroutines, parked on a channel between rounds and shared by every decode step's
// attention fan-out. It replaced a fresh goroutine per split: a decoded token does up to 28 layers x 2 kv heads x 2 phases of
// fan-outs, and the spawn overhead alone outweighed most of the grouped kernel's savings. A persistent pool pays goroutine
// creation once; each round is a channel send to a parked goroutine. Record:
// docs/measurements/r13-served-decode-2026-09-20.md.
type attnWorkerPool struct {
	tasks chan attnTask
}

func newAttnWorkerPool(n int) *attnWorkerPool {
	p := &attnWorkerPool{tasks: make(chan attnTask, n)}
	for range n {
		go func() {
			for t := range p.tasks {
				t.fn(t.w, t.lo, t.hi)
				t.done.Done()
			}
		}()
	}
	return p
}

// globalAttnWorkerPool is process-wide, not per-Model: total attention fan-out parallelism is bounded by MaxAttnWorkers across
// every concurrent request, the same oversubscription discipline applied within one call.
var globalAttnWorkerPool = sync.OnceValue(func() *attnWorkerPool {
	return newAttnWorkerPool(attnWorkerCap)
})

// runSplitAligned fans work over the independent-output range [0,n) into up to `workers` contiguous, non-overlapping slices, each
// width rounded up to a multiple of align, running fn(w, lo, hi) once per non-empty slice: worker 0 inline, the rest via the
// persistent globalAttnWorkerPool. fn must write only to worker w's own scratch (pool[w]) and to its own disjoint [lo,hi) region of
// any shared output; no combining is performed, so callers must not need one.
//
// The alignment matters: aikit's NEON grouped kernels process their range in 8-wide blocks and fall back to the plain-Go grouped
// kernel (6-10x slower) for a remainder that does not fill a block. Equal-width splitting would give every worker a ragged
// remainder; rounding up keeps each slice block-aligned at the cost of slightly uneven work.
func runSplitAligned(workers, n, align int, fn func(w, lo, hi int)) {
	if workers <= 1 || n < workers {
		fn(0, 0, n)
		return
	}
	pool := globalAttnWorkerPool()
	var wg sync.WaitGroup
	per := (n + workers - 1) / workers
	if align > 1 {
		per = ((per + align - 1) / align) * align
	}
	for w := 1; w < workers; w++ {
		lo, hi := w*per, min((w+1)*per, n)
		if lo >= hi {
			continue
		}
		wg.Add(1)
		pool.tasks <- attnTask{fn: fn, w: w, lo: lo, hi: hi, done: &wg}
	}
	hi0 := min(per, n)
	fn(0, 0, hi0)
	wg.Wait()
}

// AttendTileFor is AttendTileForK reading the live environment (tests that build scratch by hand).
func AttendTileFor(ws *HeadWorkerScratch, K, nKeys, hd int) int {
	return AttendTileForK(nil, ws, K, nKeys, hd)
}

// AttendTileForK returns how many query rows kvAttend.oneHead may process at once with this slot: the cache-sized tile from
// attnRowTileK, clamped to what the slot's buffers hold. The tile is a property of the pool, not of the call: the pool is sized
// once from maxKeys = startPos+K, but a local layer whose ring has wrapped assembles a shorter window and AttnRowTile is inverse
// in nKeys, so the per-layer tile can exceed the qh the slot was allocated and the Q gather would slice past its length. The
// slot's capacity is the binding constraint, so the slot decides: with kt <= tile and nKeys <= maxKeys every other slot buffer
// (scores, ch, kh, vt) fits once qh does. It also covers hand-built scratch in the ring tests.
func AttendTileForK(k KnobSource, ws *HeadWorkerScratch, K, nKeys, hd int) int {
	tile := AttnRowTileK(k, K, nKeys)
	if hd < 1 {
		return max(1, tile)
	}
	if rows := len(ws.QH) / hd; rows >= 1 && tile > rows {
		tile = rows
	}
	return max(1, tile)
}

// AttendBatchedHeads computes grouped-query causal attention for K query positions at once, per head: per KV head it gathers
// K_head and V_headᵀ once (f32 path), then per query head scores = Q·Kᵀ, a scaled causal/window-masked softmax per row (masked
// entries zeroed so they drop out of the next Matmul), and ctx = scores·V scattered into ctx[K,qDim].
//
// With useAcc64 the dots accumulate in f64 and are bit-identical to the per-token walker's attendToken. The f32 path
// (MatmulBT) reassociates the reduction, so its parity is argmax-exact plus cosine, the standard the GPU residency attention also
// meets. The softmax exp stays per row in float64. Scratch slices (qh, kh, vt, scores, ch) are caller-owned and reused across
// layers.
//
// keys/vals are the contiguous K/V the gather reads, physical row 0 holding absolute key position `base`: cache.Keys(layer) at
// base 0 for a global layer; for a local (sliding-window) layer an assembled [base, startPos+K) window, so the ring's wrap is
// invisible here and the math is byte-identical to append-forever. Per-query masking stays in absolute positions
// (WindowStart/attendHi), mapped to physical columns by s-base.
func AttendBatchedHeads(q, ctx, keys, vals []float32, base int, cache *Cache, layer, startPos, K int, global bool, arch *darch.Architecture, useAcc64 bool, pool []HeadWorkerScratch) {
	AttendBatchedHeadsP(q, ctx, keys, vals, base, cache, layer, startPos, K, AttnParamsFor(arch, cache, global), arch, useAcc64, pool)
}

// AttendBatchedHeadsP is AttendBatchedHeads with the window, scale and softcap given, not read from arch: the program walker's
// form (attentionParams). arch supplies the shapes and the knobs.
func AttendBatchedHeadsP(q, ctx, keys, vals []float32, base int, cache *Cache, layer, startPos, K int, ap attentionParams, arch *darch.Architecture, useAcc64 bool, pool []HeadWorkerScratch) {
	AttendBatchedHeadsKV(q, ctx, keys, vals, nil, nil, 0, base, cache, layer, startPos, K, ap, arch, useAcc64, pool)
}

// AttendBatchedHeadsKV is AttendBatchedHeadsP over K/V given either as f32 rows (keys, vals) or as an f16 cache's rows (keysH, valsH,
// IEEE binary16 bits, keys and vals nil), which the acc64 kernels read in place: bit-identical to widening them into f32 first. f16
// rows need useAcc64. rowStride is the elements between one key's row and the next (0: kvDim): a padded cache's rows, read in place.
func AttendBatchedHeadsKV(q, ctx, keys, vals []float32, keysH, valsH []uint16, rowStride, base int, cache *Cache, layer, startPos, K int, ap attentionParams, arch *darch.Architecture, useAcc64 bool, pool []HeadWorkerScratch) {
	// headsAt, not NumHeads: Laguna varies the query head count per layer (its KV heads stay uniform, so group is per-layer too).
	nH, nKV, hd := arch.HeadsAt(layer), arch.NumKVHeads, arch.HeadDim
	a := &kvAttend{q: q, ctx: ctx, keys: keys, vals: vals, keysH: keysH, valsH: valsH, base: base, cache: cache, startPos: startPos,
		K: K, ap: ap, arch: arch, useAcc64: useAcc64, nH: nH, nKV: nKV, hd: hd, qDim: nH * hd, group: nH / nKV, scale: ap.Scale,
		stats: cache.Seams.AttnScoreStats}
	a.rs = nKV * hd
	if rowStride != 0 {
		a.rs = rowStride
	}
	a.f16 = keysH != nil
	if a.f16 && !useAcc64 {
		panic("decoder: an f16 cache's rows are read in place only by the acc64 kernels")
	}
	a.nKeys = len(keys) / a.rs
	if a.f16 {
		a.nKeys = len(keysH) / a.rs
		cache.F16InPlaceReads++
	}
	if arch.HasAttnSinks() && ap.Sinks == nil {
		panic(fmt.Sprintf("decoder: layer %d: attention without its sinks (the caller built attentionParams without LayerWeights.AttnSinks)", layer))
	}
	if K == 1 {
		a.headAttnDst, a.topAttnM = cache.prepareHeadAttn(layer, nH)
		a.keyMask = cache.hasKeyMask()
	}
	// MoE routing is discontinuous: an f32 QKᵀ reassociation can flip a top-k expert at a near-tie and cascade, so the acc64 kernels
	// accumulate each dot in f64 (bit-identical to the sequential f64 reference); dense MLPs tolerate the f32 error. There is no
	// shared `Matmul` variable: acc64 calls MatmulQKAcc64/MatmulAVAcc64 directly (strided, no gather), and the f32 path is handed its
	// Matmul per head (package-level MatmulBT when the head loop is serial, the worker's serial Workspace when not).

	// The fused schedule is eligible only on the f32 path (it would break acc64's bit-identity), without a tree mask, logit softcap,
	// or attention sinks. A worker writes only its own ws.Fused; the gathered K and V it reads may be another slot's (f32Heads).
	a.fusedOK = !useAcc64 && cache.TreeMask == nil && ap.Softcap == 0 && ap.Sinks == nil && a.headAttnDst == nil && !a.keyMask
	// attnGroupedOK is this call's eligibility for the grouped path, checked once per call since none of it depends on qhead.
	// treeMask excludes speculative verify (kvAttend.groupedHeads has no per-(row,column) mask); K != 1 excludes prefill/batched M>1
	// (not wired); AttnGroupedKernels is the per-architecture platform gate.
	a.groupedOK = useAcc64 && K == 1 && cache.TreeMask == nil && a.headAttnDst == nil && !a.keyMask && AttnGroupedKernels &&
		groupedAVDims(a.group, a.f16) > 0 && a.nKeys >= AttnGroupedMinKeys && knobAttnGrouped(cache.Knobs)

	if !useAcc64 {
		a.f32Heads(pool)
		return
	}

	// With more than one pool slot, Arm B (kvAttend.groupedLayer) takes priority over Arm A, whose one-worker-per-group rule would strand
	// the other slots idle. With one slot Arm B has nothing to parallelise and the serial arm below already takes the grouped kernel
	// (runHeadRange's [0,nH) range spans whole groups), so Arm B is skipped rather than adding fork-join cost.
	if a.groupedOK && len(pool) > 1 {
		a.groupedLayer(pool)
		return
	}

	if K > 1 && cache.TreeMask == nil {
		a.exactTiles(pool)
		return
	}

	// One row, or a tree verify's rows: the nH query heads are independent (disjoint ctx writes, no shared mutable
	// state; kh/vt are unused here). Below the fan-out floor, or with one pool slot or one head, run serially through pool[0]: a
	// fork-join costs real time the per-head kernels have already shrunk to a few microseconds a head at shallow depth.
	if len(pool) <= 1 || nH <= 1 || K*a.nKeys < attnHeadsParThreshold {
		a.runHeadRange(&pool[0], 0, nH)
		return
	}
	workers := min(len(pool), nH)
	var wg sync.WaitGroup
	headsPer := (nH + workers - 1) / workers
	for w := 1; w < workers; w++ {
		h0, h1 := w*headsPer, min((w+1)*headsPer, nH)
		if h0 >= h1 {
			continue
		}
		wg.Go(func() {
			a.runHeadRange(&pool[w], h0, h1)
		})
	}
	h1_0 := min(headsPer, nH)
	a.runHeadRange(&pool[0], 0, h1_0)
	wg.Wait()
}

// kvAttend is one AttendBatchedHeadsKV call: its inputs and the shapes derived from them, shared read-only by the head workers.
// rs is the key row stride, nKeys the keys attended, f16 whether keysH/valsH carry the rows.
type kvAttend struct {
	q, ctx, keys, vals              []float32
	keysH, valsH                    []uint16
	rs, base, startPos, K           int
	cache                           *Cache
	ap                              attentionParams
	arch                            *darch.Architecture
	useAcc64, f16                   bool
	fusedOK, groupedOK              bool
	nH, nKV, hd, qDim, group, nKeys int
	scale                           float64
	stats                           *AttnScoreStats // cache.Seams.AttnScoreStats, read once per call
	headAttnDst                     []interp.HeadAttn
	topAttnM                        int
	keyMask                         bool
}

// sinkMax and sinkSum add query head qh's learned sink to a softmax: to the max-shift, then exp(sink − max) to the denominator. They
// do nothing when ap.Sinks is nil, so every other family runs the same operations as before.
func (a *kvAttend) sinkMax(qh int, maxS float64) float64 {
	if a.ap.Sinks != nil {
		if sl := float64(a.ap.Sinks[qh]); sl > maxS {
			return sl
		}
	}
	return maxS
}

func (a *kvAttend) sinkSum(qh int, maxS, sum float64) float64 {
	if a.ap.Sinks != nil {
		return sum + math.Exp(float64(a.ap.Sinks[qh])-maxS)
	}
	return sum
}

// attendRange is the physical key columns [loP, hiP] a query at absolute position pos attends, clamped to the keys present.
//
// Absolute attend range [start, hi]; map to physical columns by −base (base = absolute position of column 0). hi is the inclusive
// upper key bound: pos for a causal text query, or the image-block end for a bidirectional image position (so it also attends to
// the block's future tokens). Equals pos with no image blocks — inert for text.
func (a *kvAttend) attendRange(pos int) (loP, hiP int) {
	loP = a.ap.Start(pos) - a.base
	hiP = a.cache.attendHi(pos) - a.base
	if loP < 0 {
		loP = 0
	}
	if hiP >= a.nKeys {
		hiP = a.nKeys - 1
	}
	return loP, hiP
}

// softmaxRow is query head qh's scaled, soft-capped softmax over one score row's columns [loP, hiP], with the out-of-range entries
// zeroed so they contribute nothing to the scores·V Matmul.
func (a *kvAttend) softmaxRow(qh int, rowS []float32, loP, hiP int) {
	if loP > hiP {
		clear(rowS)
		return
	}
	active := rowS[loP : hiP+1]
	_ = active[len(active)-1]
	maxS := math.Inf(-1)
	for s, v := range active {
		if a.keyMask && a.cache.keyMasked(a.base+loP+s) {
			active[s] = float32(math.Inf(-1))
			continue
		}
		sc := softcapScore(float64(v)*a.scale, a.ap.Softcap, a.stats)
		active[s] = float32(sc)
		if sc > maxS {
			maxS = sc
		}
	}
	maxS = a.sinkMax(qh, maxS)
	if math.IsInf(maxS, -1) {
		clear(rowS)
		if a.headAttnDst != nil {
			a.headAttnDst[qh] = interp.HeadAttn{Head: qh}
		}
		return
	}
	sum := attn.SoftmaxExpAcc64(active, maxS) // exp(v - maxS) in place, summed in order: math.Exp's own arithmetic, four lanes at once
	sum = a.sinkSum(qh, maxS, sum)
	if sum <= 0 {
		clear(rowS)
		if a.headAttnDst != nil {
			a.headAttnDst[qh] = interp.HeadAttn{Head: qh}
		}
		return
	}
	inv := 1.0 / sum
	clear(rowS[:loP])
	for s, v := range active {
		active[s] = float32(float64(v) * inv)
	}
	clear(rowS[hiP+1:])
	if a.headAttnDst != nil {
		ha := interp.SummarizeHeadAttn(rowS, loP, hiP, a.base, a.topAttnM)
		ha.Head = qh
		a.headAttnDst[qh] = ha
	}
}

// softmaxTreeRow is softmaxRow for TREE attention (05): global row gi at position pos attends to the whole committed prefix
// [loP, batchCol0) plus only its ancestor batch columns (treeMask[gi][j]).
func (a *kvAttend) softmaxTreeRow(qhead, gi, pos int, rowS []float32) {
	cache, nKeys := a.cache, a.nKeys
	loP := a.ap.Start(pos) - a.base
	batchCol0 := a.startPos - a.base
	allowed := func(s int) bool {
		if s < batchCol0 {
			return s >= loP
		}
		j := s - batchCol0
		return j < a.K && cache.TreeMask[gi][j]
	}
	maxS := math.Inf(-1)
	for s := range nKeys {
		if allowed(s) {
			sc := softcapScore(float64(rowS[s])*a.scale, a.ap.Softcap, a.stats)
			rowS[s] = float32(sc)
			if sc > maxS {
				maxS = sc
			}
		}
	}
	maxS = a.sinkMax(qhead, maxS)
	var sum float64
	for s := range nKeys {
		if allowed(s) {
			e := math.Exp(float64(rowS[s]) - maxS)
			rowS[s] = float32(e)
			sum += e
		} else {
			rowS[s] = 0
		}
	}
	sum = a.sinkSum(qhead, maxS, sum)
	inv := 1.0 / sum
	for s := range nKeys {
		if rowS[s] != 0 {
			rowS[s] = float32(float64(rowS[s]) * inv)
		}
	}
	if a.headAttnDst != nil && a.K == 1 {
		ha := interp.SummarizeHeadAttn(rowS, 0, nKeys-1, a.base, a.topAttnM)
		ha.Head = qhead
		a.headAttnDst[qhead] = ha
	}
}

// oneHead runs one query head's QKᵀ → softmax → scores·V → scatter into ctx using ws's scratch. It runs concurrently across heads
// and is bit-identical regardless of pool slot, goroutine or finish order: each head's reduction order is unchanged and its ctx
// write is a disjoint qhead*hd slice. mm is the f32 Matmul to use (package-level MatmulBT on the serial arm, the worker's own
// serial Workspace on the head-parallel arm); it is unused on the acc64 path.
func (a *kvAttend) oneHead(qhead int, ws *HeadWorkerScratch, mm func(a, b, dst []float32, M, K, N int)) {
	K, hd, nKeys := a.K, a.hd, a.nKeys
	// Walk the query rows in tiles. Every step below is row-wise, so splitting rows splits independent outputs, which is what
	// bit-identity permits. No key-dimension split happens here and none may: it would re-associate the softmax denominator and the AV
	// fold, exactly what acc64 exists to prevent. The point is memory: scores is tile*nKeys, not K*nKeys, so a worker slot stops
	// growing with the square of the prompt and the pool can still fan out on a long prompt.
	//
	// `i` indexes the tile; `gi` is the global row. Positions and masks use `gi` (startPos+gi, treeRowPos[gi], treeMask[gi]), buffers
	// use `i`. The tile comes from AttendTileForK, not AttnRowTile: the slot's capacity binds, and recomputing it from this layer's key
	// count panicked a warm windowed session.
	tile := AttendTileForK(a.cache.Knobs, ws, K, nKeys, hd)
	for t0 := 0; t0 < K; t0 += tile {
		a.oneHeadTile(qhead, t0, min(tile, K-t0), ws, ws, mm)
	}
}

// oneHeadTile computes query rows [t0, t0+kt) of qhead into ctx, reading gathered KV from kvWS (which may be shared
// read-only across workers) and using ws for per-worker scratch.
func (a *kvAttend) oneHeadTile(qhead, t0, kt int, kvWS, ws *HeadWorkerScratch, mm func(a, b, dst []float32, M, K, N int)) {
	var fs *fusedScratch
	var vBlk []float32
	if a.fusedOK && ws.Fused != nil && kvWS.Fused != nil {
		fs = ws.Fused
		vBlk = kvWS.Fused.vBlk
	}
	hd, qDim, nKeys := a.hd, a.qDim, a.nKeys
	kvh := qhead / a.group
	qh, scores, ch, avAcc := ws.QH, ws.Scores, ws.CH, ws.AvAcc
	for i := range kt { // gather this tile's Q_head [kt,hd]
		b := (t0+i)*qDim + qhead*hd
		copy(qh[i*hd:i*hd+hd], a.q[b:b+hd])
	}
	// The fused schedule, when enabled and applicable, replaces the whole QKᵀ/softmax/scores·V sequence for this tile and keeps the
	// score block resident instead of materializing kt x nKeys (fusedattn.go). It declines, and falls through, for acc64 (whose
	// bit-identity it would break) and for tree attention (whose per-(row,column) mask is not the contiguous [lo,hi] bound it handles).
	if fs != nil {
		for i := range kt {
			gi := t0 + i
			pos := a.startPos + gi
			fs.lo[i] = a.ap.Start(pos) - a.base
			fs.hi[i] = a.cache.attendHi(pos) - a.base
		}
		if attn.AttendTileFused(mm, qh[:kt*hd], kvWS.KH[:nKeys*hd], vBlk, ch[:kt*hd], fs.sc,
			kt, hd, nKeys, a.scale, fs.lo[:kt], fs.hi[:kt]) {
			for i := range kt { // scatter this tile's ctx_head into ctx[K,qDim]
				b := (t0+i)*qDim + qhead*hd
				copy(a.ctx[b:b+hd], ch[i*hd:i*hd+hd])
			}
			return
		}
	}
	if a.useAcc64 && a.K > 1 && a.cache.TreeMask == nil { // an exactTiles unit
		nKeys = a.tileKeys(t0, kt)
	}
	// QKᵀ: scores[kt,nKeys] = Q_head[kt,hd] · K_head[nKeys,hd]ᵀ. Acc64 reads keys directly (row stride kvDim, element stride 1),
	// skipping the kh gather. MatmulQKAcc64 interleaves 8 keys' dot products as concurrent f64 accumulator chains to hide FMA latency;
	// each key's own d-order fold is unchanged, so the result is bit-identical to the plain strided reduction
	// (TestAttendStrided_matchesGatherReference checks it at this stride).
	if a.f16 {
		attn.MatmulQKAcc64F16(qh[:kt*hd], a.keysH, scores[:kt*nKeys], kt, hd, nKeys, kvh*hd, a.rs)
	} else if a.useAcc64 {
		attn.MatmulQKAcc64(qh[:kt*hd], a.keys, scores[:kt*nKeys], kt, hd, nKeys, kvh*hd, a.rs)
	} else {
		mm(qh[:kt*hd], kvWS.KH[:nKeys*hd], scores[:kt*nKeys], kt, hd, nKeys)
	}
	// Scaled, masked softmax per query row; zero the out-of-range entries
	// so they contribute nothing to the scores·V Matmul below.
	for i := range kt {
		gi := t0 + i // global row: positions and masks are indexed by it, buffers by i
		pos := a.startPos + gi
		if a.cache.TreeRowPos != nil {
			pos = a.cache.TreeRowPos[gi]
		}
		rowS := scores[i*nKeys : i*nKeys+nKeys]
		if a.cache.TreeMask != nil {
			a.softmaxTreeRow(qhead, gi, pos, rowS)
			continue
		}
		loP, hiP := a.attendRange(pos)
		a.softmaxRow(qhead, rowS, loP, hiP)
	}
	// scores·V: ctx_head[kt,hd] = scores[kt,nKeys] · V_head[nKeys,hd]. Acc64 reads vals directly, "as if transposed" (row stride 1,
	// element stride kvDim), skipping a vt gather and transpose. MatmulAVAcc64 reads V rows contiguously (keys-outer, dims-inner) into
	// hd independent f64 accumulators; each dim's accumulator sees the same key-ascending adds as the strided walk, so it is
	// bit-identical.
	//
	// A one-row tile (every K=1 decode) writes this head's context straight into ctx: MatmulAVAcc64 overwrites its destination and the
	// head's hd floats at ctx[t0*qDim+qhead*hd] are contiguous, so the scratch `ch` and the scatter copy are dead work. A multi-row
	// tile's [kt,hd] result is not contiguous in ctx (row stride qDim) and keeps the scatter.
	direct := a.useAcc64 && kt == 1
	if direct && a.f16 {
		b := t0*qDim + qhead*hd
		attn.MatmulAVAcc64F16(scores[:nKeys], a.valsH, a.ctx[b:b+hd], avAcc, 1, nKeys, hd, kvh*hd, a.rs)
	} else if direct {
		b := t0*qDim + qhead*hd
		attn.MatmulAVAcc64(scores[:nKeys], a.vals, a.ctx[b:b+hd], avAcc, 1, nKeys, hd, kvh*hd, a.rs)
	} else if a.f16 {
		attn.MatmulAVAcc64F16(scores[:kt*nKeys], a.valsH, ch[:kt*hd], avAcc, kt, nKeys, hd, kvh*hd, a.rs)
	} else if a.useAcc64 {
		attn.MatmulAVAcc64(scores[:kt*nKeys], a.vals, ch[:kt*hd], avAcc, kt, nKeys, hd, kvh*hd, a.rs)
	} else {
		mm(scores[:kt*nKeys], kvWS.VT[:hd*nKeys], ch[:kt*hd], kt, nKeys, hd)
	}
	if !direct {
		for i := range kt { // scatter this tile's ctx_head into ctx[K,qDim]
			b := (t0+i)*qDim + qhead*hd
			copy(a.ctx[b:b+hd], ch[i*hd:i*hd+hd])
		}
	}
}

// attnKeyBlock is the key block of the acc64 QK kernels' assembly; a shorter remainder goes through their Go tail.
const attnKeyBlock = 16

// tileKeys is how many leading keys query rows [t0, t0+kt) need: through the last one any of them attends, rounded up to a
// whole attnKeyBlock. A key past it has weight 0 in every row of the tile, so leaving it out of QKᵀ and scores·V changes no
// bit of a finite result.
func (a *kvAttend) tileKeys(t0, kt int) int {
	last := 0
	for i := range kt {
		_, hiP := a.attendRange(a.startPos + t0 + i)
		last = max(last, hiP)
	}
	return min(a.nKeys, (last/attnKeyBlock+1)*attnKeyBlock)
}

// exactTiles is the acc64 path for a multi-row causal sweep: the pool's workers claim (query head, row tile) units one at a
// time, as f32Heads's do, so no worker idles for the head count's sake and each tile reads only its own keys (tileKeys). The
// acc64 kernels work row by row, so the tile is short whatever the pool's size: a longer one only reads more masked keys. A
// unit's result does not depend on its worker or its tile (TestExactHeads_batchMatchesOneRowAtATime).
func (a *kvAttend) exactTiles(pool []HeadWorkerScratch) {
	tile := attnStealMinTile
	for w := range pool {
		tile = min(tile, AttendTileForK(a.cache.Knobs, &pool[w], a.K, a.nKeys, a.hd))
	}
	nTiles := (a.K + tile - 1) / tile
	total := a.nH * nTiles
	var next atomic.Int64
	runWorker := func(ws *HeadWorkerScratch) {
		for idx := int(next.Add(1) - 1); idx < total; idx = int(next.Add(1) - 1) {
			t0 := (nTiles - 1 - idx/a.nH) * tile // the last tile first: its rows read the most keys
			a.oneHeadTile(idx%a.nH, t0, min(tile, a.K-t0), ws, ws, nil)
		}
	}
	var wg sync.WaitGroup
	for w := 1; w < min(len(pool), total); w++ {
		wg.Go(func() { runWorker(&pool[w]) })
	}
	runWorker(&pool[0])
	wg.Wait()
}

// groupedHeads is the grouped-kernel path: one MatmulQKAcc64Group/MatmulAVAcc64Group pair covers all of one kv
// head's query heads, instead of that many oneHead calls re-reading the same K/V rows. The caller must have checked K==1 (decode;
// M>1 is not wired), no tree mask (its per-(row,column) mask needs oneHead's own branch), and a group size
// groupedAVDims lists.
//
// Q for these heads is contiguous in q's [K,qDim] layout (and so is ctx), so no gather is needed. Softmax stays per head, row by
// row, identical to oneHead's non-tree branch: grouping shares the QKᵀ and scores·V loads and folds, never the reduction inside each
// head's softmax.
func (a *kvAttend) groupedHeads(kvh int, ws *HeadWorkerScratch) {
	group, hd, nKeys := a.group, a.hd, a.nKeys
	qh0 := kvh * group
	q := a.q[qh0*hd : qh0*hd+group*hd]
	ws.growGrouped(group*nKeys, group*hd) // the batched forward's pool carries none until a one-row exact pass needs it
	gScores := ws.GroupScores[:group*nKeys]
	if a.f16 {
		attn.MatmulQKAcc64GroupF16(q, a.keysH, gScores, group, hd, nKeys, kvh*hd, a.rs)
	} else {
		attn.MatmulQKAcc64Group(q, a.keys, gScores, group, hd, nKeys, kvh*hd, a.rs)
	}
	loP, hiP := a.attendRange(a.startPos) // K==1 is a precondition, so this call's only row is gi=0
	for g := range group {
		a.softmaxRow(qh0+g, gScores[g*nKeys:g*nKeys+nKeys], loP, hiP)
	}
	// MatmulAVAcc64Group overwrites a [group, hd] destination and this kv group's query heads are contiguous in ctx, so it writes
	// straight into ctx with no scratch copy.
	gAvAcc := ws.GroupAvAcc[:group*hd]
	if a.f16 {
		attn.MatmulAVAcc64GroupF16(gScores, a.valsH, a.ctx[qh0*hd:qh0*hd+group*hd], gAvAcc, group, nKeys, hd, kvh*hd, a.rs)
	} else {
		attn.MatmulAVAcc64Group(gScores, a.vals, a.ctx[qh0*hd:qh0*hd+group*hd], gAvAcc, group, nKeys, hd, kvh*hd, a.rs)
	}
	atomic.AddInt64(&AttnGroupedRuns, 1)
}

// runHeadRange walks qhead across [h0,h1), taking the grouped path for any whole group of heads that starts on a
// kv-group boundary and fits inside [h0,h1); a worker whose range splits a kv group uses oneHead for that group's heads.
func (a *kvAttend) runHeadRange(ws *HeadWorkerScratch, h0, h1 int) {
	qhead := h0
	for qhead < h1 {
		if a.groupedOK && qhead%a.group == 0 && qhead+a.group <= h1 {
			a.groupedHeads(qhead/a.group, ws)
			qhead += a.group
			continue
		}
		a.oneHead(qhead, ws, nil)
		qhead++
	}
}

// groupedLayer is the grouped path for a pool of more than one slot (decode, K==1). Arm A (runHeadRange/groupedHeads) needs one
// worker to own a whole kv group's heads and so collapses worker count to nKV; this keeps the pool busy and still uses the grouped
// kernel by splitting within each kv head's group: QK by key range, softmax by row, AV by dim range, the three phases joined in
// between.
//
// All three are independent-output splits, not reduction splits (QK reduces over d and is split by key; AV reduces over keys and
// is split by dim), so no floating-point combining is needed: each worker's slice lands in a disjoint region of the shared buffer
// by plain copy. The result is bit-identical to the per-head path and to Arm A; TestAttendGroupedLayer_manyWorkers is the check.
// The softmax phase must stay split: see the note on it below.
func (a *kvAttend) groupedLayer(pool []HeadWorkerScratch) {
	nKV, group, hd, nKeys := a.nKV, a.group, a.hd, a.nKeys
	splitWorkers := max(len(pool), 1)
	if runtime.GOARCH == "arm64" {
		splitWorkers = max(min(len(pool), attnWorkerCap), 1)
	}
	leader := &pool[0]
	if c := nKV * group * nKeys; cap(leader.GroupScoresCombined) < c { // grows by nKV*group a token: headroom
		leader.GroupScoresCombined = make([]float32, growCap(cap(leader.GroupScoresCombined), c))
	}
	fullScores := leader.GroupScoresCombined[:nKV*group*nKeys]
	fullCtx := a.ctx[:nKV*group*hd] // kv head kvh's group is ctx[kvh*group*hd:(kvh+1)*group*hd]

	qkGrain := attnGroupedQKGrain
	nKeyChunks := (nKeys + qkGrain - 1) / qkGrain
	totalQK := int32(nKV * nKeyChunks)
	nRows := int32(nKV * group)
	use2DAV := hd%attnGroupedNEONBlock == 0
	avDims := groupedAVDims(group, a.f16)
	nDimBlks := (hd + avDims - 1) / avDims // the last slice is short where avDims does not divide hd
	totalAV := int32(nKV * nDimBlks)
	loP, hiP := a.attendRange(a.startPos)

	// One fan-out for QK → softmax → AV with data-dependency chunk-completion barriers:
	// early-waking workers absorb late-waking workers' chunks and advance as soon as all
	// work items finish, without blocking on a sleeping goroutine or spinning after AV.
	var qkNext, qkDone atomic.Int32
	var smNext, smDone atomic.Int32
	var avNext atomic.Int32

	runWorker := func(w int) {
		ws := &pool[w]
		ws.growGrouped(group*qkGrain, group*hd) // the batched forward's pool carries none until a one-row exact pass needs it
		for {
			idx := int(qkNext.Add(1) - 1)
			if idx >= int(totalQK) {
				break
			}
			kvh := idx / nKeyChunks
			ci := idx % nKeyChunks
			lo := ci * qkGrain
			hi := min(lo+qkGrain, nKeys)
			sliceLen := hi - lo
			slice := ws.GroupScores[:group*sliceLen]
			qh0 := kvh * group
			qg := a.q[qh0*hd : qh0*hd+group*hd]
			if a.f16 {
				attn.MatmulQKAcc64GroupF16(qg, a.keysH, slice, group, hd, sliceLen, kvh*hd+lo*a.rs, a.rs)
			} else {
				attn.MatmulQKAcc64Group(qg, a.keys, slice, group, hd, sliceLen, kvh*hd+lo*a.rs, a.rs)
			}
			dst := fullScores[kvh*group*nKeys : (kvh+1)*group*nKeys]
			for g := range group {
				copy(dst[g*nKeys+lo:g*nKeys+hi], slice[g*sliceLen:(g+1)*sliceLen])
			}
			qkDone.Add(1)
		}
		for qkDone.Load() < totalQK {
		}
		for {
			row := int(smNext.Add(1) - 1)
			if row >= int(nRows) {
				break
			}
			kvh, g := row/group, row%group
			rowS := fullScores[kvh*group*nKeys+g*nKeys : kvh*group*nKeys+g*nKeys+nKeys]
			a.softmaxRow(kvh*group+g, rowS, loP, hiP)
			smDone.Add(1)
		}
		for smDone.Load() < nRows {
		}
		if use2DAV {
			for {
				b := int(avNext.Add(1) - 1)
				if b >= int(totalAV) {
					break
				}
				kvh := b / nDimBlks
				d0 := (b % nDimBlks) * avDims
				d1 := min(d0+avDims, hd)
				sliceHd := d1 - d0
				sliceCtx := ws.GroupCtx[:group*sliceHd]
				sliceAcc := ws.GroupAvAcc[:group*sliceHd]
				rows := fullScores[kvh*group*nKeys : (kvh+1)*group*nKeys]
				if a.f16 {
					attn.MatmulAVAcc64GroupF16(rows, a.valsH, sliceCtx, sliceAcc, group, nKeys, sliceHd, kvh*hd+d0, a.rs)
				} else {
					attn.MatmulAVAcc64Group(rows, a.vals, sliceCtx, sliceAcc, group, nKeys, sliceHd, kvh*hd+d0, a.rs)
				}
				dst := fullCtx[kvh*group*hd : (kvh+1)*group*hd]
				for g := range group {
					copy(dst[g*hd+d0:g*hd+d1], sliceCtx[g*sliceHd:(g+1)*sliceHd])
				}
			}
		} else if w == 0 {
			sliceCtx := ws.GroupCtx[:group*hd]
			sliceAcc := ws.GroupAvAcc[:group*hd]
			for kvh := range nKV {
				rows := fullScores[kvh*group*nKeys : (kvh+1)*group*nKeys]
				if a.f16 {
					attn.MatmulAVAcc64GroupF16(rows, a.valsH, sliceCtx, sliceAcc, group, nKeys, hd, kvh*hd, a.rs)
				} else {
					attn.MatmulAVAcc64Group(rows, a.vals, sliceCtx, sliceAcc, group, nKeys, hd, kvh*hd, a.rs)
				}
				copy(fullCtx[kvh*group*hd:(kvh+1)*group*hd], sliceCtx)
			}
		}
	}

	var wg sync.WaitGroup
	for w := 1; w < splitWorkers; w++ {
		ww := w
		wg.Go(func() { runWorker(ww) })
	}
	runWorker(0)
	wg.Wait()

	atomic.AddInt64(&AttnGroupedRuns, int64(nKV))
}

// gatherKV fills ws's kh/vt for one kv head on the f32 path. It is a pure function of (keys, vals, kvh), so the slot it fills
// does not reach the result: f32Heads's serial arm gathers every kv head into one slot in turn and its fan-out arm gathers each
// into a slot of its own, and the two are bit-identical, not merely close (TestAttendF32Fanout_bitIdentical).
func (a *kvAttend) gatherKV(ws *HeadWorkerScratch, kvh int) {
	keys, vals, hd, rs, nKeys := a.keys, a.vals, a.hd, a.rs, a.nKeys
	// The fused schedule needs V block-major (a key-range slice of the [hd, nKeys]
	// layout is not contiguous), so the layout is chosen here at gather time rather
	// than re-transposed per block.
	if a.fusedOK && ws.Fused != nil {
		gatherKVFused(ws.KH, ws.Fused.vBlk, keys, vals, kvh, hd, rs, nKeys)
		return
	}
	for s := range nKeys {
		kvBase := s*rs + kvh*hd
		copy(ws.KH[s*hd:s*hd+hd], keys[kvBase:kvBase+hd])
		vrow := vals[kvBase : kvBase+hd]
		_ = vrow[hd-1]
		_ = ws.VT[(hd-1)*nKeys+s]
		for d := range hd {
			ws.VT[d*nKeys+s] = vrow[d]
		}
	}
}

// attnStealUnits is how many (query head, row tile) units f32Heads cuts a wave into for each worker. A worker that
// finishes early takes the next unit, so a sweep ends within about one unit of an even split whatever the head count,
// and a worker on a slower core takes fewer units instead of holding the sweep back.
const attnStealUnits = 16

// attnStealMinTile is the shortest row tile f32Heads cuts for the sake of balance. The fused kernel folds this many
// rows at a time, so a shorter tile uses the cache no better and only adds calls.
const attnStealMinTile = 32

// attnStealTile is the row tile for a wave of `heads` query heads over K rows on `workers` workers: slotTile, the most
// the pool's slots hold, cut down until the wave has about attnStealUnits units a worker.
func attnStealTile(K, heads, workers, slotTile int) int {
	want := K * heads / (attnStealUnits * workers) / attnStealMinTile * attnStealMinTile
	return max(1, min(slotTile, max(want, attnStealMinTile)))
}

// kvSlots is how many of the pool's leading slots can hold a gathered kv head for this sweep: the slots whose gather
// buffers (kh, and the V layout gatherKV fills) hold nKeys keys. The pool decides, as it decides the row tile
// (AttendTileForK): a prefill pool carries the buffers in as many slots as the model has kv heads, a hand-built one may
// carry them in every slot or in one. Never below 1, so a pool that cannot hold this sweep fails at its first gather.
func (a *kvAttend) kvSlots(pool []HeadWorkerScratch) int {
	need := a.nKeys * a.hd
	n := 0
	for i := range pool {
		p := &pool[i]
		v := p.VT
		if a.fusedOK && p.Fused != nil {
			v = p.Fused.vBlk
		}
		if len(p.KH) < need || len(v) < need {
			break
		}
		n++
	}
	return max(n, 1)
}

// f32Heads is the f32 path (the default for prefill above FastAttnMinPrompt).
//
// With one pool slot it walks the heads in order and the Matmul keeps its own column fan-out. With more it fans out over
// (query head, row tile) units that every worker claims one at a time. The kv heads are taken in waves of kvSlots: a
// wave gathers each of its kv heads once, into the pool slot of that index, and its units read that slot's K and V
// while each worker writes only its own slot's Q, score and context scratch. So a model with more kv heads than
// workers (plain multi-head attention) balances as a grouped one does, no slot holds more than one kv head, and a slot
// past the kv head count needs no gather buffers.
//
// Every arm gives the same bits: a unit is a pure function of (query head, rows), its ctx write is a disjoint slice,
// and rows computed in one tile or several are the same rows (TestF32Heads_unitStealingMatchesSerial).
func (a *kvAttend) f32Heads(pool []HeadWorkerScratch) {
	nKV, group := a.nKV, a.group
	if len(pool) <= 1 || a.nH <= 1 || a.K*a.nKeys < attnHeadsParThreshold {
		// Serial arm: one slot, and the Matmul keeps its OWN column-level
		// fan-out (package-level MatmulBT) since no head-level fan-out is
		// competing with it.
		ws := &pool[0]
		for kvh := range nKV {
			a.gatherKV(ws, kvh)
			for g := range group {
				a.oneHead(kvh*group+g, ws, linalg.MatmulBT)
			}
		}
		return
	}
	slotTile := AttendTileForK(a.cache.Knobs, &pool[0], a.K, a.nKeys, a.hd)
	for w := 1; w < len(pool); w++ {
		slotTile = min(slotTile, AttendTileForK(a.cache.Knobs, &pool[w], a.K, a.nKeys, a.hd))
	}
	wave := a.kvSlots(pool)
	for kv0 := 0; kv0 < nKV; kv0 += wave {
		kv1 := min(kv0+wave, nKV)
		var gwg sync.WaitGroup
		for kvh := kv0 + 1; kvh < kv1; kvh++ {
			gwg.Go(func() { a.gatherKV(&pool[kvh-kv0], kvh) })
		}
		a.gatherKV(&pool[0], kv0)
		gwg.Wait()

		h0, heads := kv0*group, (kv1-kv0)*group
		tile := attnStealTile(a.K, heads, len(pool), slotTile)
		nTiles := (a.K + tile - 1) / tile
		total := heads * nTiles
		var next atomic.Int64
		runWorker := func(w int) {
			ws := &pool[w]
			// Serial Matmul: the fan-out is at the unit level here, and nesting MatmulBT's column fan-out inside it
			// would oversubscribe. Bit-identical to the column-parallel form by MatmulBT's width contract.
			mm := ws.mmWS.MatmulBT
			for {
				idx := int(next.Add(1) - 1)
				if idx >= total {
					return
				}
				// The last tile first: under a causal mask its rows read the most keys, so the long units are
				// handed out while every worker is still busy and the short ones fill the end.
				ti := nTiles - 1 - idx/heads
				qhead := h0 + idx%heads
				t0 := ti * tile
				a.oneHeadTile(qhead, t0, min(tile, a.K-t0), &pool[qhead/group-kv0], ws, mm)
			}
		}
		var wg sync.WaitGroup
		for w := 1; w < min(len(pool), total); w++ {
			wg.Go(func() { runWorker(w) })
		}
		runWorker(0)
		wg.Wait()
	}
}

// LMHeadN projects M post-final-norm hidden rows (h is [M, HiddenDim]) to logits
// [M, VocabSize] (+ final-logit softcap), at M=K so the head weights stream once.
func (m *Engine) LMHeadN(h []float32, M int) []float32 {
	return m.LMHeadNInto(h, M, nil)
}

// LMHeadNInto is lmHeadN writing into dst (M*VocabSize long; nil allocates).
func (m *Engine) LMHeadNInto(h []float32, M int, dst []float32) []float32 {
	hp := &m.Program().Head
	logits := dst
	if logits == nil {
		logits = make([]float32, M*m.W.Arch.VocabSize)
	}
	if hp.Tied {
		Matmul(m.Be, &m.W.Embed, h, logits, M)
	} else {
		Matmul(m.Be, &m.W.LMHead, h, logits, M)
	}
	// logit_scale (Cohere / Muse Glimmer multiplier stored as goinfer's reciprocal; Granite logits_scaling divisor): mirrors logitsFromHidden's tail.
	// Applied before softcap so T*tanh(logits*mult/T) matches MuseGlimmer and GPU's BuildResident order.
	if hp.LogitScale != 0 && hp.LogitScale != 1 {
		inv := float32(1 / hp.LogitScale)
		for j := range logits {
			logits[j] *= inv
		}
	}
	if hp.Softcap > 0 {
		sc := float32(hp.Softcap)
		for j, val := range logits {
			logits[j] = sc * float32(math.Tanh(float64(val/sc)))
		}
	}
	return logits
}

// ForwardN runs a batched forward over ids and returns the logits at every
// position ([K][VocabSize]) — used by the speculative verifier. Bit-identical to
// K sequential forwards. Falls back to sequential for the non-batched archs. The
// rows may be the cache's own buffer, valid until the next batched prefill or verify on cache.
func (m *Engine) ForwardN(reqCtx context.Context, ids []int, cache *Cache) ([][]float32, error) {
	// Speculative VERIFY: never fast, whatever the operator asked for. See forwardNAttn.
	return m.ForwardNAttn(reqCtx, ids, cache, false)
}

// ForwardNAttn is forwardN with the attention-kernel choice made by the caller. Speculative verify must run the exact kernel
// (fastAttn=false) on both arms or its equality argument collapses. A caller that must produce KV identical to Generate's prefill
// passes CPUFastAttention(), as prefillLogits does; otherwise "token-identical to plain greedy" stops holding at temperature 0 for
// any prompt over the FastAttnMinPrompt floor.
func (m *Engine) ForwardNAttn(reqCtx context.Context, ids []int, cache *Cache, fastAttn bool) ([][]float32, error) {
	K := len(ids)
	if K == 0 {
		return nil, nil
	}
	// Tree verify needs the batched path: the sequential fallback ignores treeRowPos/
	// treeMask, so tree nodes would be attended as a linear chain (wrong parents) —
	// error rather than silently mis-verify.
	if cache.TreeMask != nil && !m.CanBatchN(K) {
		return nil, fmt.Errorf("decoder.ForwardN: tree verify unsupported on this arch (not batchable)")
	}
	// Compute-time LoRA is wired only into the sequential forward, so an active adapter must take the M=1 path (as prefillLogits
	// does): the batched verify would project every position with the base model and commit base K/V, silently verifying drafts
	// against the wrong model.
	if len(cache.LoRALayers) > 0 || !m.CanBatchN(K) {
		out := make([][]float32, K)
		for i, id := range ids {
			l, err := m.Forward(id, cache)
			if err != nil {
				return nil, err
			}
			out[i] = slices.Clone(l) // forward reuses scr.logits — copy
		}
		return out, nil
	}
	h, err := m.ForwardLayersN(reqCtx, ids, cache, fastAttn)
	if err != nil {
		return nil, err
	}
	vocab := m.W.Arch.VocabSize
	t0 := CostStart(cache)
	logits := m.LMHeadNInto(h, K, cache.HeadLogits(K*vocab))
	if cache.Cost != nil {
		m.CountHead(cache, K, t0)
	}
	out := make([][]float32, K)
	for i := range K {
		out[i] = logits[i*vocab : i*vocab+vocab]
	}
	return out, nil
}

// PrefillLogits processes the whole prompt and returns the logits at its last position (the seed for the first generated token),
// in the cache's own buffer (Cache.headLogits), valid until the next batched prefill or verify on cache.
// On the batched archs it runs the layers at M=len(prompt) in one pass (each weight streamed once, reused across all positions)
// and the LM head on the last position only. Otherwise it falls back to sequential runLayers + forward. Bit-identical to the
// sequential prefill when the exact kernel is in use; the cache is filled with the whole prompt either way.
func (m *Engine) PrefillLogits(ctx context.Context, prompt []int, cache *Cache) ([]float32, error) {
	// Compute-time LoRA (#7) is wired only into the per-token walker (projQKVToken
	// + GatedMLPAct), so an active adapter takes the M=1 path — the prompt's K/V must carry
	// the delta or decode would continue a base-projected context. The RAM-density win
	// (N adapters share one base) is unaffected; only adapter'd prefill speed regresses.
	if len(cache.LoRALayers) > 0 || !m.CanBatchN(len(prompt)) {
		for _, id := range prompt[:len(prompt)-1] {
			// The sequential fallback checks the context per token: it has no layer batch to bound, and a LoRA'd or non-batchable arch
			// prefills here.
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			if _, err := m.RunLayers(id, cache); err != nil {
				return nil, err
			}
		}
		return m.Forward(prompt[len(prompt)-1], cache)
	}
	h, err := m.PrefillPassesN(ctx, len(prompt), cache, func(dst []float32, lo, hi int) {
		t0 := CostStart(cache)
		m.EmbedNInto(dst, prompt[lo:hi])
		if cache.Cost != nil {
			m.CountEmbed(cache, hi-lo, false, t0)
		}
	}, nil)
	if err != nil {
		return nil, err
	}
	cache.ReserveRows(cache.PlanRows - cache.Pos()) // a one-pass prefill reserves the request's generation here
	hidden := m.W.Arch.HiddenDim
	t0 := CostStart(cache)
	logits := m.LMHeadNInto(h[len(h)-hidden:], 1, cache.HeadLogits(m.W.Arch.VocabSize)) // the LM head on the last row only
	if cache.Cost != nil {
		m.CountHead(cache, 1, t0)
	}
	if len(prompt) >= prefillReleaseRows {
		if fn := activeHooks().ReleaseHostMemory; fn != nil {
			fn()
		}
	}
	return logits, nil
}

// PrefillPassesN runs the n rows of a prefill through the batched layers, in passes of at most PrefillChunkRows rows when the
// cache allows it (prefillChunkable) and in one otherwise. embed fills dst with the prefill's rows [lo, hi), embedded and with any
// image features spliced in. keep, if non-nil, sees each pass's output rows, which start at row lo and are valid only during the
// call. It returns the last pass's output rows, post final norm.
//
// A sliding-window layer's fast attention is not chunk-invariant (its output depends on where the pass's key window starts),
// so a cache with one keeps the single pass whenever the prefill takes fast attention. A cut never falls inside an image block
// (Cache.prefillCut), so every block's rows share a pass.
func (m *Engine) PrefillPassesN(ctx context.Context, n int, cache *Cache, embed func(dst []float32, lo, hi int), keep func(lo int, rows []float32)) ([]float32, error) {
	fast := m.CPUFastAttention() && n >= FastAttnMinPrompt
	C := n
	if cache.prefillChunkable() && !(cache.LocalAny && fast) {
		C = PrefillChunkRows
	}
	hidden, start := m.W.Arch.HiddenDim, cache.Pos()
	// One working set for every chunk, sized by the first (the largest, unless an image block stretches a later one) and the
	// whole prefill's keys.
	ps := &PrefillPassScratch{poolKeys: start + n}
	var h []float32
	for c0, i := 0, 0; c0 < n; i++ {
		c1 := cache.prefillCut(start, c0, min(c0+C, n))
		if i == 1 {
			cache.ReserveRows(max(start+n, cache.PlanRows) - cache.Pos()) // the first chunk taught the cache each layer's width
			if PrefillChunkDone != nil {
				PrefillChunkDone(-1) // the KV reserve, which a gate on working buffers reads apart from them
			}
		}
		dst := ps.Take(&ps.H, (c1-c0)*hidden)
		embed(dst, c0, c1)
		var err error
		atomic.AddInt64(&PrefillPasses, 1)
		if h, err = m.RunLayersFromEmbedNFloor(ctx, dst, cache, m.CPUFastAttention(), n, ps); err != nil {
			return nil, err
		}
		if keep != nil {
			keep(c0, h)
		}
		if PrefillChunkDone != nil {
			PrefillChunkDone(i)
		}
		c0 = c1
	}
	if PrefillScratchSeen != nil {
		PrefillScratchSeen(ps)
	}
	return h, nil
}

// PrefillScratchSeen PrefillScratchSeen, when set (tests only), sees the working set a prefill's passes used, after the last one.
var PrefillScratchSeen func(ps *PrefillPassScratch)

// PrefillPassScratch is a batched pass's working set. A chunked prefill (Model.PrefillLogits) makes one and passes it to
// every chunk, so the chunks after the first allocate no working buffers; any other caller passes nil and gets fresh ones.
// take clears what it returns, so a chunk starts from the state a fresh allocation gives.
type PrefillPassScratch struct {
	H, Norm, Q, K, V, Ctx, Att, Gate, Up, MLPOut, ALK, ALV, GBuf []float32
	ws                                                           linalg.Workspace
	hq                                                           W4A8Act
	Pool                                                         []HeadWorkerScratch
	PoolWant                                                     bool
	poolKeys                                                     int                // the whole prefill's keys, which the attention pool is sized for
	moe                                                          *MoEBatchScratch   // the MoE expert-major buffers; nil until a MoE layer runs
	qwen35                                                       *qwen35PassScratch // qwen3.5's mixer buffers; nil until such a layer runs
}

// MoEScratch returns the pass's MoE expert-major buffers, starting them on first use so a dense pass carries none.
func (ps *PrefillPassScratch) MoEScratch() *MoEBatchScratch {
	if ps.moe == nil {
		ps.moe = &MoEBatchScratch{}
	}
	return ps.moe
}

// Take returns (*buf)[:n], cleared, growing *buf when it holds less.
func (ps *PrefillPassScratch) Take(buf *[]float32, n int) []float32 {
	if cap(*buf) < n {
		*buf = make([]float32, n)
		return *buf
	}
	b := (*buf)[:n]
	clear(b)
	return b
}

// PrefillChunkRows is how many rows one pass of a long text prefill holds: the pass's working set is sized by its rows, so a chunk bounds it. A variable so a test can cross chunk boundaries on a
// tiny fixture; 2048 in production.
var PrefillChunkRows = 2048

// PrefillChunkDone PrefillChunkDone, when set (tests only), is called after each chunk of a chunked prefill with its index, and with -1 right
// after the KV reserve: the chunked-prefill allocation gates read the allocator there.
var PrefillChunkDone func(chunk int)

// PrefillPasses counts the batched passes prefillLogits runs, so a test can see that a chunked prefill really chunked: a
// bit-identity gate cannot tell a prefill that never split from one that split correctly.
var PrefillPasses int64

// prefillReleaseRows is the prompt length from which prefillLogits returns freed memory to the OS once the prefill is done: a
// long prompt's scratch is garbage by then, and the runtime would otherwise keep it mapped. Shorter prompts skip the forced
// collection.
const prefillReleaseRows = 4096

// AddDeepstack adds DeepStack set l to the rows of h ([K*hidden], positions startPos..startPos+K) that fall in the image
// run: HF's hidden_states[visual_pos_masks] += deepstack_visual_embeds[l], after decoder layer l.
func AddDeepstack(h []float32, ds *DeepstackRows, l, startPos, K, hidden int) {
	set := ds.Rows[l]
	off := 0 // the first row of this span within the set
	for _, s := range ds.Spans {
		for p := max(s.Pos, startPos); p < min(s.Pos+s.Len, startPos+K); p++ {
			dst := h[(p-startPos)*hidden : (p-startPos+1)*hidden]
			src := set[(off+p-s.Pos)*hidden : (off+p-s.Pos+1)*hidden]
			for j := range dst {
				dst[j] += src[j]
			}
		}
		off += s.Len
	}
}
