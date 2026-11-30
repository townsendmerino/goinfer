package decoder

import (
	"context"
	"fmt"
	"sync/atomic"

	"github.com/townsendmerino/goinfer/internal/runtime/residency"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
	"github.com/townsendmerino/goinfer/internal/runtime/vlprep"
)

// vlDecodeLoop is the shared sampler/stream/stop decode loop behind GenerateVL and GenerateQwenVL, so the control-flow
// branches they need (CPU decode, resident decode, and each of those again inside the image-reuse fast path,
// docs/multimodal.md) do not each carry a copy. logits is the seed (from prefill or from the reused prefix's last
// resident position); forward advances exactly one token (its closure decides CPU, resident or resident m-RoPE). It
// returns every token actually streamed, for the caller's commit-or-forget decision; g.err is set on any early exit.
func (m *Model) vlDecodeLoop(ctx context.Context, out chan<- int, g *Generation, sampler *Sampler, maxTokens int, sp SamplingParams, logits []float32, forward func(next int) ([]float32, error)) (generated []int) {
	for range maxTokens {
		select {
		case <-ctx.Done():
			g.err = ctx.Err()
			return generated
		default:
		}
		if sp.LogitProcessor != nil {
			sp.LogitProcessor(generated, logits)
		}
		info, err := sampler.SampleWithInfo(logits)
		if err != nil {
			g.err = err
			return generated
		}
		next := info.ID
		if m.isStop(next, sp) {
			return generated
		}
		if sp.Logprobs {
			g.Logprobs = append(g.Logprobs, info)
		}
		// Select on ctx.Done so a consumer that stops ranging cannot wedge this goroutine forever on a bare send while it
		// holds the KV cache.
		select {
		case <-ctx.Done():
			g.err = ctx.Err()
			return generated
		case out <- next:
		}
		generated = append(generated, next)
		if logits, err = forward(next); err != nil {
			g.err = err
			return generated
		}
	}
	return generated
}

// residentVLDecode is m's decode of an image turn once a resident start has prefilled its prompt and holds the claim: it streams up to
// maxTokens from logits, commits the prompt and its image blocks to the resident slot when the decode ends cleanly (forgets them
// otherwise), and releases the claim. mropeDelta is nil for 1-D positions, else the m-RoPE offset of every position past the prompt.
func residentVLDecode(ctx context.Context, m *Model, out chan<- int, g *Generation, ids []int, spans []ImageSpan, logits []float32, maxTokens int, sp SamplingParams, mropeDelta *int) {
	committed := false
	defer func() {
		if !committed {
			m.resHost().ForgetIDsIn(kvScopeOf(ctx))
		}
		atomic.StoreInt32(&m.resBusy, 0)
	}()
	gpuPos := len(ids)
	if c, clamped := m.clampToResidentCap(gpuPos, maxTokens); clamped {
		maxTokens, g.BudgetClamped = c, true
	}
	g.Budget = maxTokens // publish the effective (possibly clamped) budget so a cap-truncated turn reports finish_reason "length"
	sampler := NewSampler(sp)
	sampler.Observe(ids...)
	var row [1][]float32
	generated := m.vlDecodeLoop(ctx, out, g, sampler, maxTokens, sp, logits, func(next int) ([]float32, error) {
		defer func() { gpuPos++ }()
		if mropeDelta == nil {
			return m.resident.Forward(m.embedResident(next), gpuPos)
		}
		row[0] = m.embedResident(next)
		sr, err := m.step(stepBatch{Pass: passToken, In: inMRoPE, Emb: row[:], Pos: gpuPos, RopePos: gpuPos + *mropeDelta})
		return sr.Logits, err
	})
	if g.err == nil {
		m.resHost().CommitIDs(ids, generated, residentImageBlocksOf(spans), 0)
		committed = true
	}
}

// GenerateVL streams a continuation for a multimodal (vision-language) prompt. ids are the text token ids with a run of
// imgLen image-placeholder ids starting at imgPos; imgHash is a content hash of the raw image bytes behind that run,
// used for resident prefix reuse (docs/multimodal.md). A caller with no reuse story of its own may pass 0, which
// residentReuseLen treats as "no claim" and never matches. features is invoked at most once, and only when the image
// cannot be fully reused from the resident KV: a lazy closure, so an unchanged, resent screenshot never re-runs the
// vision tower.
//
// Prefill runs through the bidirectional image-block mask (prefillLogitsVL): image tokens attend mutually, text
// attends causally, and tokens decoded after the image attend causally too. It then decodes up to maxTokens like
// Generate (same Sampler, LogitProcessor and stop rule).
//
// Resident GPU decode claims the shared resident KV when available and not busy with a concurrent generation, and falls
// back to the CPU decode loop otherwise. Before paying for the tower or the CPU prefill, it checks whether this turn's
// image and everything before it is already in the resident KV from a prior turn; if so, decode resumes from there
// with no re-tower, re-prefill or re-upload. Any other outcome (no resident, a different image, busy) takes the
// full-prefill path. The caller ranges over the returned channel, then checks Generation.Err for a terminal error.
func (m *Model) GenerateVL(ctx context.Context, ids []int, imgPos, imgLen int, imgHash uint64, features func() ([]float32, error), maxTokens int, sp SamplingParams) (<-chan int, *Generation) {
	return m.GenerateVLSpans(ctx, ids, []ImageSpan{{Pos: imgPos, Len: imgLen, Hash: imgHash}}, features, maxTokens, sp)
}

// GenerateVLSpans is GenerateVL for a prompt with several images: spans are the images' placeholder runs in prompt
// order, each its own bidirectional block, and features returns every span's rows concatenated in span order. Reuse
// claims every span; the resident image prefill takes them all when the backend implements
// ImageBlocksPrefillAvailable (one span needs only ImagePrefillAvailable), and otherwise the turn takes the CPU-prefill +
// UploadKV bridge with the reason in Generation.ImgPrefillDecline.
func (m *Model) GenerateVLSpans(ctx context.Context, ids []int, spans []ImageSpan, features func() ([]float32, error), maxTokens int, sp SamplingParams) (<-chan int, *Generation) {
	return m.generateVLSpans(ctx, ids, spans, features, maxTokens, sp, false)
}

// GenerateVLCausalSpans is GenerateVLSpans for a family whose image tokens attend causally, with plain 1-D positions
// (Ministral 3's Pixtral): features fill only the [IMG] positions, one span per merged row, the [IMG_BREAK]/[IMG_END]
// between them ordinary text. No bidirectional block and no window check; the resident prefill is the backend's plain
// batched pass (Prefiller) over the spliced rows.
func (m *Model) GenerateVLCausalSpans(ctx context.Context, ids []int, spans []ImageSpan, features func() ([]float32, error), maxTokens int, sp SamplingParams) (<-chan int, *Generation) {
	return m.generateVLSpans(ctx, ids, spans, features, maxTokens, sp, true)
}

func (m *Model) generateVLSpans(ctx context.Context, ids []int, spans []ImageSpan, features func() ([]float32, error), maxTokens int, sp SamplingParams, causal bool) (<-chan int, *Generation) {
	out := make(chan int)
	g := &Generation{}
	m.runGen(ctx, out, g, nil, func(ctx context.Context) {

		if len(spans) == 0 {
			g.err = fmt.Errorf("decoder: GenerateVLSpans needs at least one image span")
			return
		}
		for _, s := range spans {
			if causal {
				break // no bidirectional block, so no window to outgrow
			}
			if err := vlprep.CheckImageBlockFitsWindow(m.w.Arch.SlidingWindow, s.Len); err != nil {
				g.err = err
				return
			}
		}
		lastEnd := spans[len(spans)-1].Pos + spans[len(spans)-1].Len

		// Reuse fast path: peek the resident KV for a full-image reuse before touching the tower or the CPU prefill. Held only
		// long enough to check and use; released either way.
		var logits []float32
		onRes := false
		if m.tryClaimResident() {
			claim := residentImageClaimsOf(spans)
			// A prompt in (ResidentContextCap, MaxPositions) has passed prepare's MaxPositions check, so residentPrefillSeed
			// below would die mid-prefill with no CPU fallback (its error just sets g.err and returns). Decline the fast path up
			// front when it would overrun the cap, falling through to the "not fully reused" path (release resBusy, tower + CPU
			// prefill + re-claim).
			if reuseFrom := m.resHost().ReuseLenIn(ids, claim, 0, kvScopeOf(ctx)); reuseFrom >= lastEnd {
				if ctxCap := m.ResidentContextCap(); ctxCap <= 0 || len(ids) <= ctxCap {
					// FULL reuse: the image, and everything before it, is already resident.
					// Stay inside THIS claim (no release/reclaim) — reseed via the ordinary
					// ResidentForward.Forward path (no CPU prefill, no tower call at all).
					g.PrefillReused = reuseFrom             // observable proof the fast path actually fired
					m.resHost().ForgetIDsIn(kvScopeOf(ctx)) // forget first: from here the cache is mid-write
					var err error
					if logits, err = m.residentPrefillSeed(ctx, ids, reuseFrom, false); err != nil { // no adapter path here yet
						atomic.StoreInt32(&m.resBusy, 0)
						g.err = err
						return
					}
					onRes = true
				}
			}
			if !onRes { // not fully reused, or declined by the cap check above: do not hold the claim across the tower call below
				atomic.StoreInt32(&m.resBusy, 0)
			}
		}
		if onRes {
			residentVLDecode(ctx, m, out, g, ids, spans, logits, maxTokens, sp, nil)
			return
		}

		// Ordinary path: the tower runs outside any claim, then a full CPU prefill (always from=0; this branch never partially
		// reuses), then a fresh re-claim for upload and decode only.
		feats, err := features()
		if err != nil {
			g.err = err
			return
		}

		// Resident image-prefill fast path, tried before the CPU prefillLogitsVL call: a cold image turn's prefill, not only
		// its decode, runs on the resident GPU when the backend implements ImagePrefillAvailable. Any decline (no capability,
		// prompt too large for one chunk, resident busy) falls through unchanged to the CPU-prefill + UploadKV bridge; the
		// claim is released first so the tower and CPU-prefill work never run while holding it.
		var resPrefill func() ([]float32, int, error)
		if causal {
			if canStep(m.resident, stepBatch{Pass: passRows, Emb: stepProbe}) && m.knobs.get(knobBatchedPrefill) != "0" {
				resPrefill = func() ([]float32, int, error) {
					return m.residentCausalImagePrefill(ctx, m.resident, ids, feats, spans)
				}
			}
		} else if canStep(m.resident, stepBatch{Pass: passRows, In: inImage, Emb: stepProbe, Spans: stepProbeSpan}) {
			resPrefill = func() ([]float32, int, error) { return m.residentImagePrefill(ctx, m.resident, ids, feats, spans) }
		}
		if resPrefill != nil && m.tryClaimResident() {
			if logits, _, ferr := resPrefill(); ferr == nil {
				g.ImgPrefillResident = true
				residentVLDecode(ctx, m, out, g, ids, spans, logits, maxTokens, sp, nil)
				return
			} else {
				g.ImgPrefillDecline = ferr.Error()
			}
			atomic.StoreInt32(&m.resBusy, 0) // declined: release before falling through
		}

		cache := m.NewCache(len(ids) + maxTokens)
		logits, err = m.prefillLogitsVLSpans(ctx, ids, spans, feats, cache, causal)
		if err != nil {
			g.err = err
			return
		}

		useGPU := false
		gpuPos := 0
		committed := false
		if m.tryClaimResident() {
			// The resident cache is about to hold this turn's image content. If decode completes naturally, residentCommitIDs
			// below records it and this defer's forget is skipped (committed=true); any other exit (error, cancel, or the
			// claim or upload never engaging) forgets unconditionally, so a later caller never trusts a stale or half-written
			// record.
			defer func() {
				if !committed {
					m.resHost().ForgetIDsIn(kvScopeOf(ctx))
				}
				atomic.StoreInt32(&m.resBusy, 0)
			}()
			if uerr := m.residentUploadPrefill(cache); uerr == nil {
				useGPU = true
				gpuPos = len(ids)
				if c, clamped := m.clampToResidentCap(gpuPos, maxTokens); clamped {
					maxTokens, g.BudgetClamped = c, true
				}
			}
		}

		g.Budget = maxTokens // publish the effective (possibly clamped) budget so a cap-truncated turn reports finish_reason "length"
		sampler := NewSampler(sp)
		sampler.Observe(ids...) // repetition penalties see the whole prompt
		generated := m.vlDecodeLoop(ctx, out, g, sampler, maxTokens, sp, logits, func(next int) ([]float32, error) {
			if useGPU {
				l, err := m.resident.Forward(m.embedResident(next), gpuPos)
				gpuPos++
				return l, err
			}
			return m.forward(next, cache)
		})
		if useGPU && g.err == nil {
			m.resHost().CommitIDs(ids, generated, residentImageBlocksOf(spans), 0)
			committed = true
		}
	})
	return out, g
}

// GenerateQwenVL streams a continuation for a Qwen2.5-VL multimodal prompt. Like GenerateVL, but the merged vision
// features (the ViT+merger output, [imgLen*HiddenDim]) replace the <image> run at [imgPos,imgPos+imgLen), and rotary
// positions are m-RoPE, computed from the image grid(s) (gridTHW, t/h/w in patch units; merge = spatial_merge_size;
// imageToken = the placeholder id). Image tokens attend causally (Qwen's bidirectionality is in the ViT). Decode past
// the prompt resumes scalar positions at the block max + 1 (the cache's m-RoPE delta). imgHash and the lazy features:
// see GenerateVL.
//
// Resident GPU decode additionally needs MRoPEDecodeAvailable, not only the base ResidentForward GenerateVL uses: decode past
// an image block needs the rope-angle position (pos+rope.MRoPEDelta) and the KV/attention position (pos) to differ, which
// only ForwardMRoPE can express. A resident backend without it falls back to the CPU decode loop as if no resident were
// configured, including for image reuse: that fast path is gated on MRoPEDecodeAvailable too, for the same reason.
func (m *Model) GenerateQwenVL(ctx context.Context, ids []int, imgPos, imgLen int, imgHash uint64, features func() ([]float32, error), gridTHW [][3]int, merge, imageToken, maxTokens int, sp SamplingParams) (<-chan int, *Generation) {
	return m.GenerateQwenVLDeepstack(ctx, ids, imgPos, imgLen, imgHash, func() ([]float32, [][]float32, error) {
		f, err := features()
		return f, nil, err
	}, gridTHW, merge, imageToken, maxTokens, sp)
}

// GenerateQwenVLDeepstack is GenerateQwenVL for a tower that also returns DeepStack sets (Qwen3-VL): features returns
// the merged rows and, per early decoder layer, a set of imgLen rows the prefill adds to the image positions' hidden
// state after that layer. nil sets are GenerateQwenVL. The sets touch only the prefill: a resident whose m-RoPE prefill
// cannot inject them is not offered it, and the CPU prefill carries them before the usual upload.
func (m *Model) GenerateQwenVLDeepstack(ctx context.Context, ids []int, imgPos, imgLen int, imgHash uint64, features func() ([]float32, [][]float32, error), gridTHW [][3]int, merge, imageToken, maxTokens int, sp SamplingParams) (<-chan int, *Generation) {
	return m.GenerateQwenVLDeepstackSpans(ctx, ids, []ImageSpan{{Pos: imgPos, Len: imgLen, Hash: imgHash}}, features, gridTHW, merge, imageToken, maxTokens, sp)
}

// GenerateQwenVLDeepstackSpans is GenerateQwenVLDeepstack for several images: spans are the images' placeholder runs in
// prompt order and gridTHW holds one (t, h, w) per image in the same order, each image its own t = 1 grid, never a pair
// merged into one (docs/multimodal.md, "Do not pair images"). features returns every span's merged rows concatenated in
// span order and, per DeepStack layer, a set laid out the same way.
func (m *Model) GenerateQwenVLDeepstackSpans(ctx context.Context, ids []int, spans []ImageSpan, features func() ([]float32, [][]float32, error), gridTHW [][3]int, merge, imageToken, maxTokens int, sp SamplingParams) (<-chan int, *Generation) {
	out := make(chan int)
	g := &Generation{}
	m.runGen(ctx, out, g, nil, func(ctx context.Context) {
		if len(spans) == 0 || len(gridTHW) != len(spans) {
			g.err = fmt.Errorf("decoder: %d image spans and %d grids; each image needs its own grid", len(spans), len(gridTHW))
			return
		}
		lastEnd := spans[len(spans)-1].Pos + spans[len(spans)-1].Len
		mropePos, err := rope.MRoPEPositions(ids, imageToken, gridTHW, merge)
		if err != nil {
			g.err = err
			return
		}
		// rope.MRoPEDelta only depends on the placeholder run and the image grid's own dimensions —
		// never the tower's output — so it's available up front, before any reuse decision.
		mropeDelta := rope.MRoPEDelta(mropePos, len(ids))

		// A recurrent family (the Gated DeltaNet hybrids) takes neither the positional reuse start nor the CPU-prefill-then-UploadKV
		// bridge, and must be refused them, not merely not engaged: every resident executor implements MRoPEDecodeAvailable, so the
		// type assertions below succeed on a CUDA-resident qwen3.5, and the bridge copies only layers that have KV. A DeltaNet layer
		// has none, so resident decode would start from a zeroed recurrent state, with no error and wrong tokens. Its resident
		// routes are the m-RoPE prefill, taken only when the resident says it builds the recurrent state itself
		// (ResidentHybridMRoPEPrefill): resumed from what its slot holds when the resident keeps a recurrent checkpoint, else over
		// the whole prompt. Otherwise an image turn on a recurrent family is CPU prefill + CPU decode. See the docs/multimodal.md,
		// the Qwen3.x-VL image path record, item 5.
		recurrent := m.hasRecurrentState()

		// Each resident start ends holding the claim with the last row's logits, for the decode they share; a decline releases it.
		tower := vlprep.OnceFeatures(features)
		var logits []float32
		onRes := false
		if canStep(m.resident, stepBatch{Pass: passToken, In: inMRoPE, Emb: stepProbe}) && !recurrent && m.tryClaimResident() {
			claim := residentImageClaimsOf(spans)
			// Same cap decline as GenerateVL's reuse site: a prompt in (ResidentContextCap, MaxPositions) already passed prepare's
			// MaxPositions check, so residentPrefillSeedMRoPE below would die mid-prefill with no CPU fallback. Decline up front
			// and fall through to the "not fully reused" release and re-claim path.
			if reuseFrom := m.resHost().ReuseLenIn(ids, claim, 0, kvScopeOf(ctx)); reuseFrom >= lastEnd {
				if ctxCap := m.ResidentContextCap(); ctxCap <= 0 || len(ids) <= ctxCap {
					g.PrefillReused = reuseFrom // observable proof the fast path actually fired
					m.resHost().ForgetIDsIn(kvScopeOf(ctx))
					if logits, err = m.residentPrefillSeedMRoPE(ctx, ids, reuseFrom, mropeDelta); err != nil {
						atomic.StoreInt32(&m.resBusy, 0)
						g.err = err
						return
					}
					onRes = true
				}
			}
			if !onRes {
				atomic.StoreInt32(&m.resBusy, 0)
			}
		}

		// A recurrent family with a recurrent checkpoint resumes from its slot: the live state on a strict extension, else the state
		// saved at the end of the last prompt (kvmgr's recurrent scoring; its images match by hash, so no tower or prefill runs over
		// them again). A cold turn starts here at row 0 to save that state; a decline forgets the slot (its state may be half-written).
		if !onRes && recurrent && m.resHost().RecurrentCheckpointer() != nil &&
			canStep(m.resident, stepBatch{Pass: passRows, In: inMRoPE, Emb: stepProbe, Recurrent: true}) &&
			canStep(m.resident, stepBatch{Pass: passToken, In: inMRoPE, Emb: stepProbe}) && m.tryClaimResident() {
			acq := m.resHost().AcquireIn(ids, residentImageClaimsOf(spans), 0, nil, residency.ScopeWithCheckpoint(kvScopeOf(ctx), true))
			m.resHost().ForgetIDs()
			rows, ferr := vlprep.ResumeRows(m.embedN, ids, spans, acq.Reuse, m.w.Arch.HiddenDim, tower)
			var sr stepResult
			if ferr == nil {
				sr, ferr = stepOn(m.resident, stepBatch{Pass: passRows, Ctx: ctx, In: inMRoPE, Emb: rows, Pos: acq.Reuse, MRoPE: mropePos, Recurrent: true})
			}
			if ferr == nil {
				logits, onRes = sr.Logits, true
				g.ImgPrefillResident, g.PrefillReused, g.CheckpointRestored = true, acq.Reuse, acq.CkptRestored
				g.CheckpointSave, g.CheckpointSaved = m.resHost().CheckpointSave(ids) // the state at the prompt's end, before decode moves it
			} else {
				g.ImgPrefillDecline = ferr.Error()
				m.resHost().ForgetIDsIn(kvScopeOf(ctx))
				atomic.StoreInt32(&m.resBusy, 0)
			}
		}

		var feats []float32
		var deep [][]float32
		if !onRes {
			if feats, deep, err = tower(); err == nil {
				err = vlprep.CheckDeepstack(m.w.Arch.NumLayers, m.w.Arch.HiddenDim, deep, imageSpansTotal(spans))
			}
			if err != nil {
				g.err = err
				return
			}
			// Resident m-RoPE prefill fast path (Qwen2.5-VL's twin of GenerateVL's resident image-prefill branch), tried before the
			// CPU prefillLogitsQwenVL call: a cold image turn's prefill, not only its decode, runs on the resident GPU when the
			// backend implements MRoPEPrefillAvailable. It needs that and MRoPEDecodeAvailable (this path's decode continuation via
			// ForwardMRoPE): a resident that can prefill but not decode m-RoPE would strand the turn right after prefill. Any
			// decline (no capability, prompt too large for one chunk, resident busy) falls through unchanged to the CPU-prefill +
			// UploadKV bridge; the claim is released first so the CPU prefill never runs while holding it.
			//
			// A recurrent family joins this branch only if the resident says its prefill builds the recurrent state itself
			// (ResidentHybridMRoPEPrefill). It has no UploadKV bridge below, and the resident's recorded ids are forgotten before
			// the attempt: a prefill that fails partway has already overwritten the recurrent state, and a stale record of the
			// previous conversation would let a later strict-extension reuse (residentReuseLen) continue from that garbage.
			// canStep asks HybridMRoPEPrefill of a recurrent model's m-RoPE prefill; a turn with DeepStack sets needs a resident that
			// injects them.
			mropeOK := canStep(m.resident, stepBatch{Pass: passRows, In: inMRoPE, Emb: stepProbe, Recurrent: recurrent})
			deepOK := canStep(m.resident, stepBatch{Pass: passRows, In: inMRoPEDeepstack, Emb: stepProbe, Spans: stepProbeSpan})
			if mropeOK && (deep == nil || deepOK) && canStep(m.resident, stepBatch{Pass: passToken, In: inMRoPE, Emb: stepProbe}) && m.tryClaimResident() {
				if recurrent {
					m.resHost().ForgetIDsIn(kvScopeOf(ctx))
				}
				var ferr error
				if logits, _, ferr = m.residentMRoPEPrefillDeep(ctx, m.resident, ids, feats, spans, mropePos, deep); ferr == nil {
					g.ImgPrefillResident, onRes = true, true
				} else {
					g.ImgPrefillDecline = ferr.Error()
					atomic.StoreInt32(&m.resBusy, 0) // declined: release before falling through
				}
			}
		}
		if onRes {
			residentVLDecode(ctx, m, out, g, ids, spans, logits, maxTokens, sp, &mropeDelta)
			return
		}

		cache := m.NewCache(len(ids) + maxTokens)
		if deep != nil {
			cache.c.Deepstack = &deepstackRows{Spans: spans, Rows: deep}
		}
		logits, err = m.prefillLogitsQwenVLSpans(ctx, ids, spans, feats, mropePos, cache)
		cache.c.Deepstack = nil // the prefill's alone; nothing after it may see the sets
		if err != nil {
			g.err = err
			return
		}

		useGPU := false
		gpuPos := 0
		committed := false
		// Gate the resBusy claim on MRoPEDecodeAvailable support BEFORE claiming — a resident that
		// cannot do Qwen decode (no m-RoPE support) shouldn't contend with a concurrent
		// plain-text Generate for a claim it can't use. Safe on a nil m.resident: a type
		// assertion on a nil interface value just reports ok=false.
		if canStep(m.resident, stepBatch{Pass: passToken, In: inMRoPE, Emb: stepProbe}) && !recurrent && m.tryClaimResident() {
			defer func() {
				if !committed {
					m.resHost().ForgetIDsIn(kvScopeOf(ctx)) // see GenerateVL's identical comment
				}
				atomic.StoreInt32(&m.resBusy, 0)
			}()
			if uerr := m.residentUploadPrefill(cache); uerr == nil {
				useGPU = true
				gpuPos = len(ids)
				if c, clamped := m.clampToResidentCap(gpuPos, maxTokens); clamped {
					maxTokens, g.BudgetClamped = c, true
				}
			}
		}

		g.Budget = maxTokens // publish the effective (possibly clamped) budget so a cap-truncated turn reports finish_reason "length"
		sampler := NewSampler(sp)
		sampler.Observe(ids...)
		var row [1][]float32
		generated := m.vlDecodeLoop(ctx, out, g, sampler, maxTokens, sp, logits, func(next int) ([]float32, error) {
			if useGPU {
				row[0] = m.embedResident(next)
				sr, err := m.step(stepBatch{Pass: passToken, In: inMRoPE, Emb: row[:], Pos: gpuPos, RopePos: gpuPos + mropeDelta})
				gpuPos++
				return sr.Logits, err
			}
			return m.forward(next, cache) // decode m-RoPE via cache.rope.MRoPEDelta
		})
		if useGPU && g.err == nil {
			m.resHost().CommitIDs(ids, generated, residentImageBlocksOf(spans), 0)
			committed = true
		}
	})
	return out, g
}
