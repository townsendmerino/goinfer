package whisper

import "sort"

// Span is a stretch of a clip in samples, [Start, End).
type Span struct{ Start, End int }

// speechMap maps a time in the joined speech (the spans of a clip laid end to end) back to the clip's time.
type speechMap struct {
	spans []Span
	ends  []int // each span's end in the joined audio, ascending
}

// joinSpeech lays the spans of samples end to end, each clamped to the clip and an empty one dropped, and returns the
// joined audio with its map back to the clip. Spans must be in order and not overlap.
func joinSpeech(samples []float32, spans []Span) ([]float32, *speechMap) {
	m := &speechMap{}
	var out []float32
	for _, s := range spans {
		s.Start, s.End = max(s.Start, 0), min(s.End, len(samples))
		if s.End <= s.Start {
			continue
		}
		out = append(out, samples[s.Start:s.End]...)
		m.spans, m.ends = append(m.spans, s), append(m.ends, len(out))
	}
	return out, m
}

// at is the clip's time of t, a time in the joined audio in seconds. A time on the boundary of two spans is the end of the
// earlier one when end is set (a segment's or word's end), else the start of the later one.
func (m *speechMap) at(t float64, end bool) float64 {
	s := t * SampleRate
	i := sort.Search(len(m.ends), func(i int) bool {
		if end {
			return float64(m.ends[i]) >= s
		}
		return float64(m.ends[i]) > s
	})
	i = min(i, len(m.ends)-1)
	from := 0
	if i > 0 {
		from = m.ends[i-1]
	}
	return (float64(m.spans[i].Start) + s - float64(from)) / SampleRate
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
