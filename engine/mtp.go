package engine

import (
	"context"
	"slices"
	"sync"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/normact"
)

const defaultMTPDraftK = 2

type mtpCacheSnap struct {
	pos int
	rec any
}

type mtpDecoderTarget struct {
	m        *decoder.Model
	cache    *decoder.KVCache
	lastL    int
	ws       linalg.Workspace
	logits   []float32
	normAdd1 bool
	normEps  float64
}

func newMTPDecoderTarget(m *decoder.Model, cache *decoder.KVCache) *mtpDecoderTarget {
	a := m.Weights().Arch
	return &mtpDecoderTarget{
		m:        m,
		cache:    cache,
		lastL:    a.NumLayers - 1,
		logits:   make([]float32, a.VocabSize),
		normAdd1: a.RMSAddOne,
		normEps:  a.NormEps,
	}
}

func (t *mtpDecoderTarget) ForwardToken(id int) ([]float32, []float32, error) {
	logits, hids, err := t.m.ForwardCapture(id, t.cache, []int{t.lastL})
	if err != nil {
		return nil, nil, err
	}
	h := hids[0]
	if fn := t.m.Weights().FinalNorm; len(fn) > 0 {
		normact.RMS(h, fn, 1, len(h), t.normEps, t.normAdd1)
	}
	return logits, h, nil
}

func (t *mtpDecoderTarget) EmbedRow(id int, dst []float32) {
	t.m.Weights().Embed.Row(id, dst)
}

func (t *mtpDecoderTarget) LMHead(normed []float32) []float32 {
	t.m.Weights().LMHead.MatmulBTInto(&t.ws, normed, t.logits, 1)
	return t.logits
}

func (t *mtpDecoderTarget) Snapshot() any {
	return mtpCacheSnap{pos: t.cache.Pos(), rec: t.cache.SaveRecurrent()}
}

func (t *mtpDecoderTarget) Restore(snap any) {
	s := snap.(mtpCacheSnap)
	t.cache.TruncateTo(s.pos)
	if s.rec != nil {
		_ = t.cache.RestoreRecurrent(s.rec)
	}
}

func (d Local) startMTP(ctx context.Context, req Request) *Stream {
	k := d.MTPDraftK
	if k < 1 {
		k = defaultMTPDraftK
	}
	maxTok := req.MaxTokens
	cache := d.Model.NewCache(len(req.PromptIDs) + maxTok + k + 8)
	tgt := newMTPDecoderTarget(d.Model, cache)
	eos := d.Model.Weights().Cfg.EOSIDs()
	stopIDs := req.Sampling.StopIDs
	isStop := func(tok int) bool {
		return slices.Contains(eos, tok) || slices.Contains(stopIDs, tok)
	}

	ch := make(chan int, 16)
	var mu sync.Mutex
	var rep Report
	go func() {
		defer close(ch)
		stats, err := d.MTP.RunSpecLoop(ctx, tgt, req.PromptIDs, maxTok, k, isStop, func(tok int) bool {
			select {
			case ch <- tok:
				return true
			case <-ctx.Done():
				return false
			}
		})
		mu.Lock()
		rep.SpecDrafted = stats.Drafted
		rep.SpecAccepted = stats.Accepted
		rep.Err = err
		mu.Unlock()
	}()
	return NewStream(ch, func() *Report {
		mu.Lock()
		defer mu.Unlock()
		r := rep
		return &r
	}, nil)
}
