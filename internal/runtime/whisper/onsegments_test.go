package whisper

import (
	"maps"
	"slices"
	"testing"
)

// OnSegments receives each kept window's segments as the window finishes, in order: together they are the result's
// segments, one call per window that kept any, and none for a skipped window.
func TestTranscribe_onSegmentsIsTheResult(t *testing.T) {
	tr, _ := tinyTS(t)
	g := loadPolicy(t)
	for _, cname := range slices.Sorted(maps.Keys(g.Cases)) {
		c := g.Cases[cname]
		for _, oname := range slices.Sorted(maps.Keys(polConfigs)) {
			opts := polConfigs[oname]
			var got []Segment
			calls := 0
			opts.OnSegments = func(segs []Segment) {
				calls++
				if len(segs) == 0 {
					t.Errorf("%s/%s: a call with no segments", cname, oname)
				}
				got = append(got, segs...)
			}
			r, err := tr.TranscribeWith(tsClip(c.Samples, c.A, c.B), opts)
			if err != nil {
				t.Fatal(err)
			}
			kept := 0
			for _, w := range r.Windows {
				if !w.Skipped {
					kept++
				}
			}
			if len(got) != len(r.Segments) || calls > kept || len(r.Segments) > 0 && calls == 0 {
				t.Errorf("%s/%s: %d calls carried %d segments; the result has %d in %d kept windows", cname, oname, calls, len(got), len(r.Segments), kept)
				continue
			}
			for i := range got {
				if !slices.Equal(got[i].Tokens, r.Segments[i].Tokens) || got[i].Start != r.Segments[i].Start || got[i].End != r.Segments[i].End {
					t.Errorf("%s/%s: segment %d delivered %+v, the result has %+v", cname, oname, i, got[i], r.Segments[i])
				}
			}
		}
	}
}
