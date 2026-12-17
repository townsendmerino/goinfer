package decoder

import (
	"context"
	"fmt"
	"slices"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
	"github.com/townsendmerino/goinfer/internal/runtime/rope"
	"github.com/townsendmerino/goinfer/internal/runtime/vlprep"
)

// sessionImages is what a Session holds of the image turns its cache ran: the image spans among its tokens (an image's rows
// are its features, not its placeholder ids, so a match on ids alone would take another image's rows), and the recurrent
// checkpoint the last image turn saved. kvmgr scores both through cpuSequenceState, as it does a resident slot's.
type sessionImages struct {
	spans []kvmgr.ImageSpan // absolute, in order; each lies whole inside the session's tokens
	ckpt  *cpuCheckpoint    // nil: none held
}

// cpuCheckpoint is a copy of a recurrent cache's Gated DeltaNet states taken after row n of the session's tokens. A turn that
// parts from the tokens at n, or repeats them through n, truncates the attention KV to n and copies these states back; the
// copy is never run forward, so one checkpoint serves any number of restores. seed is row n-1's logits when the copy was
// taken at its prompt's end, so an exact repeat of that prompt has no row to prefill; nil otherwise.
type cpuCheckpoint struct {
	n     int
	delta []*cpuengine.DeltaState
	seed  []float32
}

// bytes is the host memory the checkpoint holds: every layer's matrix state and conv window, and the seed logits.
func (c *cpuCheckpoint) bytes() int64 {
	var n int64
	for _, st := range c.delta {
		if st == nil {
			continue
		}
		n += int64(len(st.S)) * 4
		for _, row := range st.ConvWin {
			n += int64(len(row)) * 4
		}
	}
	return n + int64(len(c.seed))*4
}

// clip keeps what stays true once the session's tokens are cut back to their first n: the spans that end by n, and the
// checkpoint when it lies at or before n.
func (v *sessionImages) clip(n int) {
	i := 0
	for i < len(v.spans) && v.spans[i].Start+v.spans[i].Len <= n {
		i++
	}
	v.spans = v.spans[:i]
	if v.ckpt != nil && v.ckpt.n > n {
		v.ckpt = nil
	}
}

// firstImage is the start of the session's first image span, or n when it holds none before n.
func (v *sessionImages) firstImage(n int) int {
	if len(v.spans) > 0 {
		return min(n, v.spans[0].Start)
	}
	return n
}

// deltaCheckpointable reports whether c's recurrent state is only Gated DeltaNet states, the one kind copyDeltaStates copies.
func (c *KVCache) deltaCheckpointable() bool {
	r := &c.c.CacheRecurrent
	return r.Delta != nil && r.Conv == nil && r.Mamba == nil && r.KDA == nil && r.Ink == nil && r.Qwen4 == nil && r.MLALatent == nil
}

// saveCheckpoint copies the cache's recurrent state, which has just processed row n-1 of the session's prompt, as the
// session's checkpoint; seed, when non-nil, is that row's logits and is copied too.
func (s *Session) saveCheckpoint(n int, seed []float32) (time.Duration, bool) {
	s.vl.ckpt = nil
	if !s.cache.deltaCheckpointable() {
		return 0, false
	}
	t0 := time.Now()
	src := s.cache.c.Delta
	cp := &cpuCheckpoint{n: n, delta: make([]*cpuengine.DeltaState, len(src)), seed: slices.Clone(seed)}
	for l, st := range src {
		if st != nil {
			cp.delta[l] = &cpuengine.DeltaState{}
		}
	}
	if err := copyDeltaStates(cp.delta, src); err != nil {
		return 0, false
	}
	s.vl.ckpt = cp
	return time.Since(t0), true
}

// restoreCheckpoint cuts the cache back to the checkpoint's row and copies its recurrent state in. The attention KV is
// positional, so the cut is exact for it; TruncateTo reports the recurrent part inexact, which the copy then makes true.
func (s *Session) restoreCheckpoint() bool {
	cp := s.vl.ckpt
	if cp == nil || cp.n <= 0 || cp.n > s.cache.Pos() || !s.cache.deltaCheckpointable() {
		return false
	}
	s.cache.TruncateTo(cp.n)
	return copyDeltaStates(s.cache.c.Delta, cp.delta) == nil
}

// rewindImages rewinds the cache for an image turn over ids with image claims, and returns how many leading rows the turn
// reuses and, when a recurrent checkpoint was restored for it, that row (0: none). The image turn re-derives the multimodal
// state the cache-state grid calls inexact under a rewind (m-RoPE positions and image blocks) from its own prompt, whose
// rows before the reused point are the same tokens and images, so that state is cleared here first and is not a reason
// to go cold.
func (s *Session) rewindImages(ids []int, claims []kvmgr.ImageSpan) (reuse, restored int) {
	clean := s.cleanCache && len(s.tokens) == 0 && s.cache.Pos() == 0
	s.cleanCache = false
	defer func() {
		s.vl.clip(reuse)
		s.classes = kvmgr.ClipClassRuns(s.classes, s.vl.firstImage(reuse))
	}()
	if clean {
		return 0, 0
	}
	c := &s.cache.c
	c.MRopePos, c.MRopeDelta, c.ImgBlocks = nil, 0, nil
	seq := s.SequenceState()
	n := kvmgr.ScoreSequence(seq, kvmgr.Request{Root: s.sequenceRoot(s.cache.lora), Tokens: ids, Images: claims, Checkpoint: seq.Recurrent()})
	for _, cl := range claims { // a cut is never inside an image: its rows are taken whole or not at all
		if cl.Start < n && n < cl.Start+cl.Len {
			n = cl.Start
		}
	}
	switch {
	case n <= 0:
	case !seq.Recurrent():
		if s.cache.TruncateTo(n) {
			return n, 0
		}
	case n == len(s.tokens) && n == s.cache.Pos(): // a strict extension continues the live state
		return n, 0
	case s.vl.ckpt != nil && n == s.vl.ckpt.n && s.restoreCheckpoint():
		return n, n
	}
	s.cache.TruncateTo(0)
	return 0, 0
}

// GenerateQwenVLDeepstackSpans is Model.GenerateQwenVLDeepstackSpans on the session's CPU cache, with prefix reuse that
// knows images: the turn reuses the rows the session holds of the same tokens and the same images (each claimed again at
// the same place with the same content hash), runs the tower only for an image past them (vlprep.TowerAhead), and prefills
// the rest. A Gated-DeltaNet hybrid's state cannot be rewound, so the session reuses its live state on a strict extension
// of its tokens and otherwise restores the checkpoint its last image turn saved: at the scope's Keep (vlprep.CheckpointRow,
// the prefill running in two segments around it), or at the prompt's end with that row's logits, so a byte-identical
// resend has nothing to prefill. A turn whose tower returns DeepStack sets with an image past the reused rows prefills its
// whole prompt, the sets being injected over it.
//
// The session's adapter is not applied to image rows, so an adapter-bound session refuses the turn. Streaming, sampling, stop
// handling and the *Generation result are Model.GenerateQwenVLDeepstackSpans's on its CPU path.
func (s *Session) GenerateQwenVLDeepstackSpans(ctx context.Context, ids []int, spans []ImageSpan, features func() ([]float32, [][]float32, error), gridTHW [][3]int, merge, imageToken, maxTokens int, sp SamplingParams) (<-chan int, *Generation) {
	out := make(chan int)
	g := &Generation{}
	m := s.m
	m.runGen(ctx, out, g, nil, func(ctx context.Context) {
		if len(spans) == 0 || len(gridTHW) != len(spans) {
			g.err = fmt.Errorf("decoder: %d image spans and %d grids; each image needs its own grid", len(spans), len(gridTHW))
			return
		}
		if s.cache.lora != nil {
			g.err = fmt.Errorf("decoder: an image turn on an adapter-bound session (the adapter is not applied to image rows)")
			return
		}
		if g.err = m.checkPromptIDs("decoder.GenerateQwenVL", ids, nil); g.err != nil {
			return
		}
		mropePos, err := rope.MRoPEPositions(ids, imageToken, gridTHW, merge)
		if err != nil {
			g.err = err
			return
		}
		hidden := m.w.Arch.HiddenDim
		claims := make([]kvmgr.ImageSpan, len(spans))
		for i, sp := range spans {
			claims[i] = kvmgr.ImageSpan{Start: sp.Pos, Len: sp.Len, Hash: sp.Hash}
		}

		// From here the cache is the turn's: reconcile records what it holds however the turn ends.
		seq := slices.Clone(ids)
		defer func() {
			s.reconcile(seq)
			if len(s.tokens) >= len(ids) {
				s.vl.spans = claims
			}
			s.vl.clip(len(s.tokens))
			s.classes = nil // image rows are not the class a text prefill writes; SharedHit offers none of them
		}()
		g.PrefillSlot, g.PrefillMatch = len(s.tokens), kvmgr.CommonPrefixLen(s.tokens, ids)
		t0 := time.Now()
		from, restored := s.rewindImages(ids, claims)
		if restored > 0 {
			g.CheckpointRestored, g.CheckpointRestore = restored, time.Since(t0)
		}

		tower := vlprep.OnceFeatures(features)
		feats, ok, err := vlprep.TowerAhead(spans, from, len(ids), hidden, tower)
		if err != nil {
			g.err = err
			return
		}
		var deep [][]float32
		if !ok { // DeepStack sets with an image past the reused rows: they are injected over the whole prompt
			s.cache.TruncateTo(0)
			from, g.CheckpointRestored = 0, 0
			s.vl.ckpt = nil
			if feats, deep, err = tower(); err == nil {
				err = vlprep.CheckDeepstack(m.w.Arch.NumLayers, hidden, deep, imageSpansTotal(spans))
			}
			if err != nil {
				g.err = err
				return
			}
		}
		g.PrefillReused = from

		c := &s.cache.c
		c.MRopePos, c.MRopeDelta = mropePos, rope.MRoPEDelta(mropePos, len(ids))
		var logits []float32
		if from == len(ids) { // an exact repeat restored with its prompt's last logits
			logits = slices.Clone(s.vl.ckpt.seed)
		} else {
			tail, tailFeats, err := vlprep.ResumeSpans(spans, from, hidden, feats)
			if err != nil {
				g.err = err
				return
			}
			eng := m.cpuEngine()
			fill := vlprep.QwenFill(&eng, ids, tail, tailFeats)
			segment := func(a, b int) ([]float32, error) {
				return vlprep.PrefillQwenVLAt(ctx, &eng, qwen35VLPerToken, b-a, func(dst []float32, lo, hi int) { fill(dst, a+lo, a+hi) }, m.cpuCache(s.cache))
			}
			saving := s.cache.c.HasRecurrentState() && !kvScopeOf(ctx).ReadOnly
			q := len(ids)
			if saving && deep == nil {
				q = vlprep.CheckpointRow(kvScopeOf(ctx).Keep, from, len(ids), spans)
			}
			if deep != nil {
				c.Deepstack = &deepstackRows{Spans: spans, Rows: deep}
			}
			if q < len(ids) {
				if _, err = segment(from, q); err == nil {
					if saving {
						g.CheckpointSave, g.CheckpointSaved = s.saveCheckpoint(q, nil)
					}
					logits, err = segment(q, len(ids))
				}
			} else if logits, err = segment(from, len(ids)); err == nil && saving {
				g.CheckpointSave, g.CheckpointSaved = s.saveCheckpoint(len(ids), logits)
			}
			c.Deepstack = nil // the prefill's alone; nothing after it may see the sets
			if err != nil {
				g.err = err
				return
			}
		}

		g.Budget = maxTokens
		sampler := NewSampler(sp)
		sampler.Observe(ids...)
		generated := m.vlDecodeLoop(ctx, out, g, sampler, maxTokens, sp, logits, func(next int) ([]float32, error) {
			return m.forward(next, s.cache) // decode m-RoPE via the cache's MRopeDelta
		})
		seq = append(seq, generated...)
	})
	return out, g
}
