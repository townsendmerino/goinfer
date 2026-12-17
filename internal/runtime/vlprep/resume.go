package vlprep

import (
	"context"
	"fmt"
	"sync"

	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
)

// OnceFeatures wraps a lazy feature closure so that it runs at most once: every call after the first returns the first's result,
// so whichever path asks for the tower's rows first pays for them and the others reuse them.
func OnceFeatures(features func() ([]float32, [][]float32, error)) func() ([]float32, [][]float32, error) {
	var (
		once  sync.Once
		feats []float32
		deep  [][]float32
		err   error
	)
	return func() ([]float32, [][]float32, error) {
		once.Do(func() { feats, deep, err = features() })
		return feats, deep, err
	}
}

// TowerAhead runs the tower ahead of a resume that would start at row from, before the resident is claimed or the slot changes,
// when an image span lies past from; with none past it the tower does not run and feats is nil. ok false means the resume is not
// taken: the tower returned DeepStack sets, whose injection is over the whole prompt. An error is the caller's (the tower failed, or
// its rows do not fit the spans) and ends the turn, as it would on any path.
func TowerAhead(spans []ImageSpan, from, n, hidden int, tower func() ([]float32, [][]float32, error)) (feats []float32, ok bool, err error) {
	past := false
	for _, s := range spans {
		past = past || s.Pos+s.Len > from
	}
	if !past {
		return nil, true, nil
	}
	feats, deep, err := tower()
	switch {
	case err != nil:
		return nil, false, err
	case deep != nil:
		return nil, false, nil
	}
	if err := CheckSpans(spans, n, feats, hidden); err != nil {
		return nil, false, err
	}
	return feats, true, nil
}

// ResumeRows builds the embedding rows of ids[from:] for a prefill that resumes at row from, the rows before it being held already.
// The image spans that end by from are held; one that starts at or after it is spliced in from feats, every span's rows in order
// (the held spans' rows are skipped), which TowerAhead returned. A span across from, or one past it with no feats to splice (the
// slot settled below the rows TowerAhead was run for), is an error, returned before anything is prefilled.
func ResumeRows(embedN func([]int) []float32, ids []int, spans []ImageSpan, from, hidden int, feats []float32) ([][]float32, error) {
	if from < 0 || from >= len(ids) {
		return nil, fmt.Errorf("decoder: resume from row %d of a %d-row prompt", from, len(ids))
	}
	tail, tailFeats, err := ResumeSpans(spans, from, hidden, feats)
	if err != nil {
		return nil, err
	}
	sub := ids[from:]
	if len(tail) == 0 {
		h := embedN(sub)
		rows := make([][]float32, len(sub))
		for i := range rows {
			rows[i] = h[i*hidden : (i+1)*hidden : (i+1)*hidden]
		}
		return rows, nil
	}
	for i := range tail {
		tail[i].Pos -= from
	}
	return SplicedRows(embedN, sub, tail, tailFeats, hidden)
}

// ResumeSpans splits spans at row from for a prefill that resumes there: tail is the spans at or after from (absolute
// positions, in order) and tailFeats their rows, feats being every span's rows in order. A span across from, or a tail span
// with no feats, is an error (ResumeRows).
func ResumeSpans(spans []ImageSpan, from, hidden int, feats []float32) (tail []ImageSpan, tailFeats []float32, err error) {
	held := 0
	for _, s := range spans {
		switch {
		case s.Pos+s.Len <= from:
			held += s.Len
		case s.Pos < from:
			return nil, nil, fmt.Errorf("decoder: the reused rows end inside image block [%d,%d)", s.Pos, s.Pos+s.Len)
		default:
			tail = append(tail, s)
		}
	}
	if len(tail) == 0 {
		return nil, nil, nil
	}
	if feats == nil {
		return nil, nil, fmt.Errorf("decoder: the resume at row %d needs image rows the tower was not run for", from)
	}
	if held*hidden > len(feats) {
		return nil, nil, fmt.Errorf("decoder: %d image feature values for %d held image rows", len(feats), held)
	}
	return tail, feats[held*hidden:], nil
}

// CheckpointRow is the row at which a recurrent model's CPU prefill of an n-row prompt from row from saves its checkpoint, so that
// the next turn finds it: keep, where the next turn parts from this prompt (residency.KVScope.Keep), moved to an image's start
// when it falls inside one (a cut there would hold half the image). With no such row after from and before n, it is n.
func CheckpointRow(keep, from, n int, spans []ImageSpan) int {
	q := keep
	for _, s := range spans {
		if s.Pos < q && q < s.Pos+s.Len {
			q = s.Pos
		}
	}
	if q <= from || q >= n {
		return n
	}
	return q
}

// PrefillCut prefills rows, the prompt's rows from row from on, through step, and calls save with q on the state at row q: between
// two segments when from < q < the prompt's end, else after the one. It returns the last segment's logits.
func PrefillCut(rows [][]float32, from, q int, step func(rows [][]float32, pos int) ([]float32, error), save func(q int)) ([]float32, error) {
	if q > from && q < from+len(rows) {
		if _, err := step(rows[:q-from], from); err != nil {
			return nil, err
		}
		save(q)
		return step(rows[q-from:], q)
	}
	logits, err := step(rows, from)
	if err == nil {
		save(from + len(rows))
	}
	return logits, err
}

// PrefillQwenVLCut prefills ids[from:] of a Qwen VL prompt at the cache's position, from, the image spans past from taking
// their rows of feats (ResumeSpans), and returns the last row's logits. With from < q < len(ids) it runs two segments around
// row q, so the rows after q are computed as a resume from q computes them; save, when non-nil, sees the state after row q-1,
// with that row's logits when q is the prompt's end and nil otherwise. cache.MRopePos must hold the whole prompt's positions.
func PrefillQwenVLCut(ctx context.Context, eng *cpuengine.Engine, forcePerToken bool, ids []int, spans []ImageSpan, feats []float32, from, q int, cache *cpuengine.Cache, save func(q int, logits []float32)) ([]float32, error) {
	tail, tailFeats, err := ResumeSpans(spans, from, eng.W.Arch.HiddenDim, feats)
	if err != nil {
		return nil, err
	}
	fill := QwenFill(eng, ids, tail, tailFeats)
	segment := func(a, b int) ([]float32, error) {
		return PrefillQwenVLAt(ctx, eng, forcePerToken, b-a, func(dst []float32, lo, hi int) { fill(dst, a+lo, a+hi) }, cache)
	}
	if save == nil {
		save = func(int, []float32) {}
	}
	if q > from && q < len(ids) {
		if _, err := segment(from, q); err != nil {
			return nil, err
		}
		save(q, nil)
		return segment(q, len(ids))
	}
	logits, err := segment(from, len(ids))
	if err == nil {
		save(len(ids), logits)
	}
	return logits, err
}
