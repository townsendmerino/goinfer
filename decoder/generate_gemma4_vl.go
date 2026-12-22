package decoder

import (
	"context"
	"errors"
	"fmt"
	"sync/atomic"

	"github.com/townsendmerino/goinfer/internal/runtime/vlprep"
)

func (m *Model) prefillLogitsGemma4VL(ctx context.Context, ids []int, imageEmbeds []float32, imgPos, imgLen int, cache *KVCache) ([]float32, error) {
	return m.prefillLogitsGemma4VLSpans(ctx, ids, imageEmbeds, []ImageSpan{{Pos: imgPos, Len: imgLen}}, cache)
}

func (m *Model) prefillLogitsGemma4VLSpans(ctx context.Context, ids []int, imageEmbeds []float32, spans []ImageSpan, cache *KVCache) ([]float32, error) {
	e := m.cpuEngine()
	return vlprep.PrefillGemma4VLSpans(ctx, &e, ids, imageEmbeds, spans, m.cpuCache(cache))
}

func (m *Model) prefillLogitsGemma4VLBidirectional(ctx context.Context, ids []int, imageEmbeds []float32, imgPos, imgLen int, cache *KVCache) ([]float32, error) {
	return m.prefillLogitsGemma4VLBidirectionalSpans(ctx, ids, imageEmbeds, []ImageSpan{{Pos: imgPos, Len: imgLen}}, cache)
}

func (m *Model) prefillLogitsGemma4VLBidirectionalSpans(ctx context.Context, ids []int, imageEmbeds []float32, spans []ImageSpan, cache *KVCache) ([]float32, error) {
	e := m.cpuEngine()
	return vlprep.PrefillGemma4VLBidirectionalSpans(ctx, &e, ids, imageEmbeds, spans, m.cpuCache(cache))
}

// GenerateGemma4VL streams a continuation for a single-image Gemma 4 multimodal prompt; see GenerateGemma4VLSpans.
func (m *Model) GenerateGemma4VL(ctx context.Context, ids []int, imgPos, imgLen int, imgHash uint64, features func() ([]float32, error), maxTokens int, sp SamplingParams) (<-chan int, *Generation) {
	return m.GenerateGemma4VLSpans(ctx, ids, []ImageSpan{{Pos: imgPos, Len: imgLen, Hash: imgHash}}, features, maxTokens, sp)
}

// GenerateGemma4VLSpans is GenerateGemma4VL for several images: spans in prompt order, features every span's rows
// concatenated in span order. A bidirectional checkpoint gives each span its own block; an E-model is causal, so its
// resident prefill takes several images unchanged.
func (m *Model) GenerateGemma4VLSpans(ctx context.Context, ids []int, spans []ImageSpan, features func() ([]float32, error), maxTokens int, sp SamplingParams) (<-chan int, *Generation) {
	out := make(chan int)
	g := &Generation{}
	m.runGen(ctx, out, g, nil, func(ctx context.Context) {
		if len(spans) == 0 {
			g.err = fmt.Errorf("decoder: GenerateGemma4VLSpans needs at least one image span")
			return
		}
		bidirectional := m.w.Cfg.UseBidirectionalAttention != ""
		unread := spans // the causal paths never look a media position's id up; the bidirectional ones embed every id
		if bidirectional {
			unread = nil
		}
		if g.err = m.checkPromptIDs("decoder.GenerateGemma4VL", ids, unread); g.err != nil {
			return
		}
		eModel := gemma4IsEModel(m.w.Arch)
		if m.resident != nil && (eModel != bidirectional || gemma4ImageDecodeResident(bidirectional, eModel)) && kvScopeOf(ctx).NoEvict && m.tryClaimResident() {
			err := m.resHost().CheckNoEvictVL(ids, residentImageClaimsOf(spans), kvScopeOf(ctx))
			atomic.StoreInt32(&m.resBusy, 0)
			if err != nil {
				g.err = err
				return
			}
		}
		feats, err := features()
		if err != nil {
			g.err = err
			return
		}
		// An E-model's or a bidirectional checkpoint's image turn prefills on the resident when the backend takes it; a decline falls through to CPU prefill + upload.
		if eModel != bidirectional {
			if done := m.gemma4VLResidentPrefill(ctx, out, g, ids, feats, spans, maxTokens, sp); done {
				return
			}
		}
		cache := m.NewCache(kvReserveRows(len(ids), maxTokens, m.kvRowCeiling()))
		var logits []float32
		if bidirectional {
			logits, err = m.prefillLogitsGemma4VLBidirectionalSpans(ctx, ids, feats, spans, cache)
		} else {
			logits, err = m.prefillLogitsGemma4VLSpans(ctx, ids, feats, spans, cache)
		}
		if err != nil {
			g.err = err
			return
		}

		useGPU, gpuPos, committed := false, 0, false
		if gemma4ImageDecodeResident(bidirectional, eModel) {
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
		generated := m.vlDecodeLoop(ctx, out, g, sampler, maxTokens, sp, logits, func(next int) ([]float32, error) {
			if useGPU {
				l, err := m.resident.Forward(m.embedResident(next), gpuPos)
				gpuPos++
				return l, err
			}
			// Decode reuses the plain per-token path unmodified: m.forward already
			// runs the Gemma 4 program walk, so no
			// gemma4-specific decode step is needed once the image is prefilled.
			return m.forward(next, cache)
		})
		if useGPU && g.err == nil {
			// Commit the image block the way GenerateVL and GenerateQwenVL do, so residentReuseLen's prefix scan has something to
			// key a later turn's reuse check on, instead of a plain id comparison that Gemma 4's content-independent soft-token ids
			// can satisfy by coincidence.
			m.resHost().CommitIDs(ids, generated, residentImageBlocksOf(spans), 0)
			committed = true
		}
	})
	return out, g
}

// gemma4VLResidentPrefill is GenerateGemma4VL's resident image prefill, then resident decode. An E-model (causal) runs
// the whole prompt through the backend's Prefiller; a bidirectional non-E checkpoint through its SpanPrefillAvailable,
// with each span its own block. It reports whether it ran the turn (true: the generation is done, g holds its result);
// false means the backend has no such prefill, the resident is busy, or the prefill declined, and the caller runs the
// CPU path. A cancelled prefill is not a decline: it ends the turn.
func (m *Model) gemma4VLResidentPrefill(ctx context.Context, out chan<- int, g *Generation, ids []int, feats []float32, spans []ImageSpan, maxTokens int, sp SamplingParams) bool {
	if m.knobs.get(knobBatchedPrefill) == "0" {
		return false
	}
	var prefill func(rows [][]float32) ([]float32, error)
	build := func(ids []int, feats []float32, spans []ImageSpan) ([][]float32, error) {
		e := m.cpuEngine()
		return vlprep.Gemma4EModelImageRows(m.w.Arch, m.BackendView().EmbedLen(), e.Gemma4PLEInputs, m.embedResident, ids, feats, spans, m.seams.vlRowsDefect)
	}
	if m.w.Cfg.UseBidirectionalAttention != "" {
		if !canStep(m.resident, stepBatch{Pass: passRows, In: inSpans, Emb: stepProbe}) || gemma4IsEModel(m.w.Arch) {
			return false
		}
		blocks := imageSpanBlocks(spans)
		prefill = func(rows [][]float32) ([]float32, error) {
			sr, err := m.step(stepBatch{Pass: passRows, Ctx: ctx, In: inSpans, Emb: rows, Spans: blocks})
			return sr.Logits, err
		}
		build = func(ids []int, feats []float32, spans []ImageSpan) ([][]float32, error) {
			return vlprep.Gemma4BidirImageRows(m.w.Arch, m.program().Embed.Scale, m.embedN, ids, feats, spans, m.seams.vlRowsDefect)
		}
	} else {
		if !canStep(m.resident, stepBatch{Pass: passRows, Emb: stepProbe}) {
			return false
		}
		prefill = func(rows [][]float32) ([]float32, error) {
			sr, err := m.step(stepBatch{Pass: passRows, Ctx: ctx, Emb: rows})
			return sr.Logits, err
		}
	}
	_, doneNE, ok := claimVL(m, ctx, ids, nil, g)
	if !ok {
		return g.err != nil
	}
	defer func() {
		doneNE()
		atomic.StoreInt32(&m.resBusy, 0)
	}()
	rows, err := build(ids, feats, spans)
	if err != nil {
		return false
	}
	m.resHost().ForgetIDsIn(kvScopeOf(ctx))
	m.resHost().WritesFromZero()
	logits, err := prefill(rows)
	if err != nil {
		if err = m.resHost().PrefillPoolErr(kvScopeOf(ctx), err); errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || errors.Is(err, ErrKVNoEvictDeclined) {
			g.err = err
			return true
		}
		return false
	}
	g.ImgPrefillResident, g.DecodeResident = true, true
	gpuPos := len(ids)
	if c, clamped := m.clampToResidentCap(gpuPos, maxTokens); clamped {
		maxTokens, g.BudgetClamped = c, true
	}
	g.Budget = maxTokens
	sampler := NewSampler(sp)
	sampler.Observe(ids...)
	generated := m.vlDecodeLoop(ctx, out, g, sampler, maxTokens, sp, logits, func(next int) ([]float32, error) {
		l, err := m.resident.Forward(m.embedResident(next), gpuPos)
		gpuPos++
		return l, err
	})
	if g.err == nil {
		m.resHost().CommitIDs(ids, generated, residentImageBlocksOf(spans), 0)
	} else {
		m.resHost().ForgetIDsIn(kvScopeOf(ctx))
	}
	return true
}
