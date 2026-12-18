package whisper

import "sort"

// Span is a stretch of a clip in samples, [Start, End).
type Span struct{ Start, End int }

// speechMap maps a time in the joined speech (the spans of a clip, with any silence put between them) back to the clip's time.
type speechMap struct {
	spans        []Span
	starts, ends []int // where each span starts and ends in the joined audio, ascending
}

// joinSpeech lays the spans of samples in order, each clamped to the clip and an empty one dropped, with gap samples of
// silence between two, or as many as the clip had there if that is fewer. It returns the joined audio with its map back to
// the clip. Spans must be in order and not overlap.
func joinSpeech(samples []float32, spans []Span, gap int) ([]float32, *speechMap) {
	m := &speechMap{}
	var out []float32
	for _, s := range spans {
		s.Start, s.End = max(s.Start, 0), min(s.End, len(samples))
		if s.End <= s.Start {
			continue
		}
		if n := len(m.spans); n > 0 {
			out = append(out, make([]float32, max(min(gap, s.Start-m.spans[n-1].End), 0))...)
		}
		m.starts = append(m.starts, len(out))
		out = append(out, samples[s.Start:s.End]...)
		m.spans, m.ends = append(m.spans, s), append(m.ends, len(out))
	}
	return out, m
}

// at is the clip's time of t, a time in the joined audio in seconds. A time between two spans, or on their boundary, is the
// end of the earlier one when end is set (a segment's or word's end), else the start of the later one.
func (m *speechMap) at(t float64, end bool) float64 {
	s := t * SampleRate
	last := len(m.spans) - 1
	var i int
	if end {
		i = max(sort.Search(len(m.starts), func(i int) bool { return float64(m.starts[i]) >= s })-1, 0)
		if i < last {
			s = min(s, float64(m.ends[i]))
		}
	} else {
		i = min(sort.Search(len(m.ends), func(i int) bool { return float64(m.ends[i]) > s }), last)
		s = max(s, float64(m.starts[i]))
	}
	return (float64(m.spans[i].Start) + s - float64(m.starts[i])) / SampleRate
}

// mapped puts segs' times, and their words', back on the clip's time; a nil map leaves them.
func (m *speechMap) mapped(segs []Segment) []Segment {
	if m == nil {
		return segs
	}
	for i := range segs {
		s := &segs[i]
		s.Start, s.End = m.at(s.Start, false), m.at(s.End, true)
		for j := range s.Words {
			w := &s.Words[j]
			w.Start, w.End = m.at(w.Start, false), m.at(w.End, true)
		}
	}
	return segs
}
