package vlprep

import (
	"fmt"
	"sync"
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

// ResumeRows builds the embedding rows of ids[from:] for a prefill that resumes at row from, the rows before it being held already.
// The image spans that end by from are held; one that starts at or after it is spliced in from tower's rows, which are every
// span's in order (the held spans' rows are skipped). The tower runs only when a span lies past from. A span across from, and a
// tower that returns DeepStack sets (whose injection is over the whole prompt), are errors.
func ResumeRows(embedN func([]int) []float32, ids []int, spans []ImageSpan, from, hidden int, tower func() ([]float32, [][]float32, error)) ([][]float32, error) {
	if from < 0 || from >= len(ids) {
		return nil, fmt.Errorf("decoder: resume from row %d of a %d-row prompt", from, len(ids))
	}
	var tail []ImageSpan
	held := 0
	for _, s := range spans {
		switch {
		case s.Pos+s.Len <= from:
			held += s.Len
		case s.Pos < from:
			return nil, fmt.Errorf("decoder: the reused rows end inside image block [%d,%d)", s.Pos, s.Pos+s.Len)
		default:
			tail = append(tail, ImageSpan{Pos: s.Pos - from, Len: s.Len, Hash: s.Hash})
		}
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
	feats, deep, err := tower()
	switch {
	case err != nil:
		return nil, err
	case deep != nil:
		return nil, fmt.Errorf("decoder: an image turn with DeepStack sets prefills whole")
	case held*hidden > len(feats):
		return nil, fmt.Errorf("decoder: %d image feature values for %d held image rows", len(feats), held)
	}
	return SplicedRows(embedN, sub, tail, feats[held*hidden:], hidden)
}
