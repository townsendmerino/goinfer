package decoder

import (
	"context"
	"fmt"
	"sync/atomic"

	"github.com/townsendmerino/goinfer/internal/runtime/rope"
	"github.com/townsendmerino/goinfer/internal/runtime/vlprep"
)

// vlDecodeLoop is the shared sampler/stream/stop decode loop behind GenerateVL and GenerateQwenVL.
// forward advances one token (CPU, resident, or resident m-RoPE); g.err is set on any early exit.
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

// residentVLDecode decodes a resident image turn under an already-held claim, commits on clean exit, and releases the claim.
func residentVLDecode(ctx context.Context, m *Model, out chan<- int, g *Generation, ids []int, spans []ImageSpan, logits []float32, maxTokens int, sp SamplingParams, mropeDelta *int) {
	committed := false
	defer func() {
		if !committed {
			m.resHost().ForgetIDsIn(kvScopeOf(ctx))
		}
		m.resHost().EndNoEvict(kvScopeOf(ctx))
		atomic.StoreInt32(&m.resBusy, 0)
	}()
	g.DecodeResident = true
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

// GenerateVL streams a continuation for a single-image multimodal prompt; see GenerateVLSpans.
func (m *Model) GenerateVL(ctx context.Context, ids []int, imgPos, imgLen int, imgHash uint64, features func() ([]float32, error), maxTokens int, sp SamplingParams) (<-chan int, *Generation) {
	return m.GenerateVLSpans(ctx, ids, []ImageSpan{{Pos: imgPos, Len: imgLen, Hash: imgHash}}, features, maxTokens, sp)
}

func claimVL(m *Model, ctx context.Context, ids []int, claims []residentImageClaim, g *Generation) (kvAcquired, func(), bool) {
	if !m.tryClaimResident() {
		return kvAcquired{}, noopLeave, false
	}
	acq, done, err := m.resHost().AcquireVL(ids, claims, kvScopeOf(ctx))
	if err != nil {
		atomic.StoreInt32(&m.resBusy, 0)
		g.err = err
		return acq, noopLeave, false
	}
	return acq, done, true
}

// GenerateVLSpans is GenerateVL for a multi-image prompt: spans are placeholder runs in prompt order and features
// concatenates their rows; resident image prefill runs when supported, else CPU prefill + UploadKV.
func (m *Model) GenerateVLSpans(ctx context.Context, ids []int, spans []ImageSpan, features func() ([]float32, error), maxTokens int, sp SamplingParams) (<-chan int, *Generation) {
	return m.generateVLSpans(ctx, ids, spans, features, maxTokens, sp, false)
}

// GenerateVLCausalSpans is GenerateVLSpans for causal 1-D media rows (audio, Pixtral, Granite Docling v2), splitting
// trailing DeepStack sets for CPU prefill when features packs (1+k)*total*HiddenDim values.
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
		if g.err = m.checkPromptIDs("decoder.GenerateVLSpans", ids, nil); g.err != nil { // every path embeds every id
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

		var logits []float32
		onRes := false
		claim := residentImageClaimsOf(spans)
		if acq, doneNE, ok := claimVL(m, ctx, ids, claim, g); ok {
			reuseFrom := acq.Reuse
			if !kvScopeOf(ctx).NoEvict {
				reuseFrom = m.resHost().ReuseLenIn(ids, claim, 0, kvScopeOf(ctx))
			}
			if reuseFrom >= lastEnd {
				if ctxCap := m.ResidentContextCap(); ctxCap <= 0 || len(ids) <= ctxCap {
					g.PrefillReused = reuseFrom
					m.resHost().ForgetIDsIn(kvScopeOf(ctx))
					var err error
					if logits, err = m.residentPrefillSeed(ctx, ids, reuseFrom, false); err != nil {
						doneNE()
						atomic.StoreInt32(&m.resBusy, 0)
						g.err = m.resHost().PrefillPoolErr(kvScopeOf(ctx), err)
						return
					}
					onRes = true
				}
			}
			if !onRes {
				doneNE()
				atomic.StoreInt32(&m.resBusy, 0)
			}
		} else if g.err != nil {
			return
		}
		if onRes {
			residentVLDecode(ctx, m, out, g, ids, spans, logits, maxTokens, sp, nil)
			return
		}

		// Ordinary path: the tower runs outside any claim, then a full CPU prefill, then a fresh re-claim for upload and decode.
		feats, err := features()
		var deep [][]float32
		if err == nil && causal {
			feats, deep, err = vlprep.SplitPackedDeepstack(feats, imageSpansTotal(spans), m.w.Arch.HiddenDim, m.w.Arch.NumLayers)
		}
		if err != nil {
			g.err = err
			return
		}

		// Resident image-prefill fast path; declines (incl. DeepStack sets) fall through to CPU-prefill + UploadKV.
		var resPrefill func() ([]float32, int, error)
		if causal && len(deep) == 0 && canStep(m.resident, stepBatch{Pass: passRows, Emb: stepProbe}) && m.knobs.get(knobBatchedPrefill) != "0" {
			resPrefill = func() ([]float32, int, error) {
				return m.residentCausalImagePrefill(ctx, m.resident, ids, feats, spans)
			}
		} else if !causal && canStep(m.resident, stepBatch{Pass: passRows, In: inImage, Emb: stepProbe, Spans: stepProbeSpan}) {
			resPrefill = func() ([]float32, int, error) { return m.residentImagePrefill(ctx, m.resident, ids, feats, spans) }
		}
		if resPrefill != nil {
			if m.claimResidentSoon(ctx) {
				_, doneNE, aerr := m.resHost().AcquireVL(ids, nil, kvScopeOf(ctx))
				if aerr != nil {
					atomic.StoreInt32(&m.resBusy, 0)
					g.err = aerr
					return
				}
				logits, _, ferr := resPrefill()
				if ferr == nil {
					g.ImgPrefillResident = true
					residentVLDecode(ctx, m, out, g, ids, spans, logits, maxTokens, sp, nil)
					return
				}
				doneNE()
				g.ImgPrefillDecline = ferr.Error()
				atomic.StoreInt32(&m.resBusy, 0)
				if m.resHost().PrefillPoolErr(kvScopeOf(ctx), ferr) == ErrKVNoEvictDeclined {
					g.err = ErrKVNoEvictDeclined
					return
				}
			} else {
				g.ImgPrefillDecline = "another generation held the resident"
			}
		}

		cache := m.NewCache(kvReserveRows(len(ids), maxTokens, m.kvRowCeiling()))
		if len(deep) > 0 {
			cache.c.Deepstack = &deepstackRows{Spans: spans, Rows: deep}
		}
		logits, err = m.prefillLogitsVLSpans(ctx, ids, spans, feats, cache, causal)
		cache.c.Deepstack = nil
		if err != nil {
			g.err = err
			return
		}

		useGPU, gpuPos, committed := false, 0, false
		if _, doneNE, ok := claimVL(m, ctx, ids, nil, g); ok {
			defer func() {
				if !committed {
					m.resHost().ForgetIDsIn(kvScopeOf(ctx))
				}
				doneNE()
				atomic.StoreInt32(&m.resBusy, 0)
			}()
			if uerr := m.residentUploadPrefill(cache); uerr == nil {
				useGPU, g.DecodeResident = true, true
				gpuPos = len(ids)
				if c, clamped := m.clampToResidentCap(gpuPos, maxTokens); clamped {
					maxTokens, g.BudgetClamped = c, true
				}
			} else if m.resHost().PrefillPoolErr(kvScopeOf(ctx), uerr) == ErrKVNoEvictDeclined {
				g.err = ErrKVNoEvictDeclined
				return
			}
		} else if g.err != nil {
			return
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

// GenerateQwenVL streams a continuation for a single-image Qwen-VL m-RoPE prompt; see GenerateQwenVLDeepstackSpans.
func (m *Model) GenerateQwenVL(ctx context.Context, ids []int, imgPos, imgLen int, imgHash uint64, features func() ([]float32, error), gridTHW [][3]int, merge, imageToken, maxTokens int, sp SamplingParams) (<-chan int, *Generation) {
	return m.GenerateQwenVLDeepstack(ctx, ids, imgPos, imgLen, imgHash, func() ([]float32, [][]float32, error) {
		f, err := features()
		return f, nil, err
	}, gridTHW, merge, imageToken, maxTokens, sp)
}

// GenerateQwenVLDeepstack is GenerateQwenVL with optional DeepStack sets (Qwen3-VL) injected after early decoder layers
// during prefill; nil sets match GenerateQwenVL.
func (m *Model) GenerateQwenVLDeepstack(ctx context.Context, ids []int, imgPos, imgLen int, imgHash uint64, features func() ([]float32, [][]float32, error), gridTHW [][3]int, merge, imageToken, maxTokens int, sp SamplingParams) (<-chan int, *Generation) {
	return m.GenerateQwenVLDeepstackSpans(ctx, ids, []ImageSpan{{Pos: imgPos, Len: imgLen, Hash: imgHash}}, features, gridTHW, merge, imageToken, maxTokens, sp)
}

// GenerateQwenVLDeepstackSpans is GenerateQwenVLDeepstack for several images: spans in prompt order, one (t, h, w) grid
// per image (docs/multimodal.md, "Do not pair images"), and features concatenated in span order along with any
// per-layer DeepStack sets.
func (m *Model) GenerateQwenVLDeepstackSpans(ctx context.Context, ids []int, spans []ImageSpan, features func() ([]float32, [][]float32, error), gridTHW [][3]int, merge, imageToken, maxTokens int, sp SamplingParams) (<-chan int, *Generation) {
	out := make(chan int)
	g := &Generation{}
	m.runGen(ctx, out, g, nil, func(ctx context.Context) {
		if len(spans) == 0 || len(gridTHW) != len(spans) {
			g.err = fmt.Errorf("decoder: %d image spans and %d grids; each image needs its own grid", len(spans), len(gridTHW))
			return
		}
		if g.err = m.checkPromptIDs("decoder.GenerateQwenVL", ids, nil); g.err != nil { // every path embeds every id
			return
		}
		lastEnd := spans[len(spans)-1].Pos + spans[len(spans)-1].Len
		mropePos, err := vlprep.MRoPEPositions(ids, spans, gridTHW, merge, imageToken)
		if err != nil {
			g.err = err
			return
		}
		// rope.MRoPEDelta only depends on the placeholder run and the image grid's own dimensions —
		// never the tower's output — so it's available up front, before any reuse decision.
		mropeDelta := rope.MRoPEDelta(mropePos, len(ids))

		// Recurrent families use m-RoPE resident prefill (not positional reuse or UploadKV); see docs/multimodal.md.
		recurrent := m.hasRecurrentState()
		tower := vlprep.OnceFeatures(features)
		var logits []float32
		onRes := false
		if canStep(m.resident, stepBatch{Pass: passToken, In: inMRoPE, Emb: stepProbe}) && !recurrent {
			claim := residentImageClaimsOf(spans)
			if acq, doneNE, ok := claimVL(m, ctx, ids, claim, g); ok {
				reuseFrom := acq.Reuse
				if !kvScopeOf(ctx).NoEvict {
					reuseFrom = m.resHost().ReuseLenIn(ids, claim, 0, kvScopeOf(ctx))
				}
				if reuseFrom >= lastEnd && (m.ResidentContextCap() <= 0 || len(ids) <= m.ResidentContextCap()) {
					g.PrefillReused = reuseFrom
					m.resHost().ForgetIDsIn(kvScopeOf(ctx))
					if logits, err = m.residentPrefillSeedMRoPE(ctx, ids, reuseFrom, mropeDelta); err != nil {
						doneNE()
						atomic.StoreInt32(&m.resBusy, 0)
						g.err = m.resHost().PrefillPoolErr(kvScopeOf(ctx), err)
						return
					}
					onRes = true
				}
				if !onRes {
					doneNE()
					atomic.StoreInt32(&m.resBusy, 0)
				}
			} else if g.err != nil {
				return
			}
		}

		resumed := false
		if !onRes && recurrent && m.resHost().RecurrentCheckpointer() != nil && (m.ResidentContextCap() <= 0 || len(ids) <= m.ResidentContextCap()) &&
			canStep(m.resident, stepBatch{Pass: passRows, In: inMRoPE, Emb: stepProbe, Recurrent: true}) &&
			canStep(m.resident, stepBatch{Pass: passToken, In: inMRoPE, Emb: stepProbe}) && m.tryClaimResident() {
			claims, scope := residentImageClaimsOf(spans), m.resHost().ScopeWithCheckpoint(kvScopeOf(ctx), true)
			if err := m.resHost().CheckNoEvictVL(ids, claims, scope); err != nil {
				atomic.StoreInt32(&m.resBusy, 0)
				g.err = err
				return
			}
			peek := m.resHost().ReuseLenOf(m.resHost().KVSlots().Bound(), ids, claims, 0, scope.Namespace, true)
			atomic.StoreInt32(&m.resBusy, 0)
			feats, ok, terr := vlprep.TowerAhead(spans, peek, len(ids), m.w.Arch.HiddenDim, tower)
			if terr != nil {
				g.err = terr
				return
			}
			if ok && m.tryClaimResident() {
				acq := m.resHost().AcquireIn(ids, claims, 0, nil, scope)
				if g.err = m.resHost().DeclineErr(acq); g.err != nil {
					atomic.StoreInt32(&m.resBusy, 0)
					return
				}
				doneNE := m.resHost().BeginTurn(acq)
				rows, ferr := vlprep.ResumeRows(m.embedN, ids, spans, acq.Reuse, m.w.Arch.HiddenDim, feats)
				if ferr == nil {
					resumed = true
					logits, ferr = vlprep.PrefillCut(rows, acq.Reuse, m.resHost().CheckpointCut(ids, acq.Reuse, scope, claims), func(r [][]float32, pos int) ([]float32, error) {
						sr, err := stepOn(m.resident, stepBatch{Pass: passRows, Ctx: ctx, In: inMRoPE, Emb: r, Pos: pos, MRoPE: mropePos[:pos+len(r)], Recurrent: true})
						return sr.Logits, err
					}, func(q int) { g.CheckpointSave, g.CheckpointSaved = m.resHost().CheckpointSave(ids[:q], scope, nil) })
				}
				if ferr == nil {
					onRes = true
					g.ImgPrefillResident, g.PrefillReused, g.CheckpointRestored, g.CheckpointDeclined, g.PrefillSlot, g.PrefillMatch = true, acq.Reuse, acq.CkptRestored, acq.CkptDeclined, acq.SlotLen, acq.Match
				} else {
					doneNE()
					g.ImgPrefillDecline = ferr.Error()
					m.resHost().ForgetIDsIn(kvScopeOf(ctx))
					atomic.StoreInt32(&m.resBusy, 0)
					if m.resHost().PrefillPoolErr(kvScopeOf(ctx), ferr) == ErrKVNoEvictDeclined {
						g.err = ErrKVNoEvictDeclined
						return
					}
				}
			}
		}

		feats, deep := []float32(nil), [][]float32(nil)
		if !onRes {
			if feats, deep, err = tower(); err == nil {
				err = vlprep.CheckDeepstack(m.w.Arch.NumLayers, m.w.Arch.HiddenDim, deep, imageSpansTotal(spans))
			}
			if err != nil {
				g.err = err
				return
			}
			mropeOK := canStep(m.resident, stepBatch{Pass: passRows, In: inMRoPE, Emb: stepProbe, Recurrent: recurrent})
			deepOK := canStep(m.resident, stepBatch{Pass: passRows, In: inMRoPEDeepstack, Emb: stepProbe, Spans: stepProbeSpan, Recurrent: recurrent})
			if !resumed && mropeOK && (deep == nil || deepOK) && canStep(m.resident, stepBatch{Pass: passToken, In: inMRoPE, Emb: stepProbe}) {
				if _, doneNE, ok := claimVL(m, ctx, ids, nil, g); ok {
					if recurrent {
						m.resHost().ForgetIDsIn(kvScopeOf(ctx))
					}
					var ferr error
					if logits, _, ferr = m.residentMRoPEPrefillDeep(ctx, m.resident, ids, feats, spans, mropePos, deep); ferr == nil {
						g.ImgPrefillResident, g.ImgPrefillDecline, onRes = true, "", true
						if recurrent {
							g.CheckpointSave, g.CheckpointSaved = m.resHost().CheckpointSave(ids, kvScopeOf(ctx), nil)
						}
					} else {
						doneNE()
						g.ImgPrefillDecline = ferr.Error()
						atomic.StoreInt32(&m.resBusy, 0)
						if m.resHost().PrefillPoolErr(kvScopeOf(ctx), ferr) == ErrKVNoEvictDeclined {
							g.err = ErrKVNoEvictDeclined
							return
						}
					}
				} else if g.err != nil {
					return
				}
			}
		}
		if onRes {
			residentVLDecode(ctx, m, out, g, ids, spans, logits, maxTokens, sp, &mropeDelta)
			return
		}

		cache := m.NewCache(kvReserveRows(len(ids), maxTokens, m.kvRowCeiling()))
		if deep != nil {
			cache.c.Deepstack = &deepstackRows{Spans: spans, Rows: deep}
		}
		logits, err = m.prefillLogitsQwenVLSpans(ctx, ids, spans, feats, mropePos, cache)
		cache.c.Deepstack = nil // the prefill's alone; nothing after it may see the sets
		if err != nil {
			g.err = err
			return
		}

		useGPU, gpuPos, committed := false, 0, false
		if canStep(m.resident, stepBatch{Pass: passToken, In: inMRoPE, Emb: stepProbe}) && !recurrent {
			if _, doneNE, ok := claimVL(m, ctx, ids, nil, g); ok {
				defer func() {
					if !committed {
						m.resHost().ForgetIDsIn(kvScopeOf(ctx))
					}
					doneNE()
					atomic.StoreInt32(&m.resBusy, 0)
				}()
				if uerr := m.residentUploadPrefill(cache); uerr == nil {
					useGPU, g.DecodeResident = true, true
					gpuPos = len(ids)
					if c, clamped := m.clampToResidentCap(gpuPos, maxTokens); clamped {
						maxTokens, g.BudgetClamped = c, true
					}
				} else if m.resHost().PrefillPoolErr(kvScopeOf(ctx), uerr) == ErrKVNoEvictDeclined {
					g.err = ErrKVNoEvictDeclined
					return
				}
			} else if g.err != nil {
				return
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
