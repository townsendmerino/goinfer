package whisper

import (
	"slices"
	"testing"
)

func TestSpeechMap_backToTheClip(t *testing.T) {
	x := make([]float32, 10*SampleRate)
	for i := range x {
		x[i] = float32(i)
	}
	// 1 s to 2 s and 5 s to 7 s; a span past the end is clamped, an empty one dropped
	j, m := joinSpeech(x, []Span{{SampleRate, 2 * SampleRate}, {3 * SampleRate, 3 * SampleRate}, {5 * SampleRate, 7 * SampleRate}})
	if len(j) != 3*SampleRate || j[0] != SampleRate || j[SampleRate] != 5*SampleRate {
		t.Fatalf("joined %d samples, first %v, at 1 s %v", len(j), j[0], j[SampleRate])
	}
	for _, c := range []struct {
		t    float64
		end  bool
		want float64
	}{{0, false, 1}, {0.5, false, 1.5}, {1, false, 5}, {1, true, 2}, {2.5, true, 6.5}, {3, true, 7}} {
		if got := m.at(c.t, c.end); got != c.want {
			t.Errorf("at(%v, end %v) = %v, want %v", c.t, c.end, got, c.want)
		}
	}
	segs := m.mapped([]Segment{{Start: 0.5, End: 1, Words: []Word{{" a", 0.5, 1}, {" b", 1, 1.5}}}, {Start: 1, End: 1.5}})
	if segs[0].Start != 1.5 || segs[0].End != 2 || segs[1].Start != 5 || segs[1].End != 5.5 || !slices.Equal(segs[0].Words, []Word{{" a", 1.5, 2}, {" b", 5, 5.5}}) {
		t.Errorf("mapped %+v", segs[0])
	}
	if s := (*speechMap)(nil).mapped([]Segment{{Start: 1}}); s[0].Start != 1 {
		t.Error("a nil map moved a segment")
	}
}

func TestTranscribe_emptySpeechIsNoText(t *testing.T) {
	// no decoder is touched: an empty, non-nil Speech returns before any work
	r, err := (&Transcriber{}).TranscribeWith(make([]float32, SampleRate), TranscribeOptions{Speech: []Span{}})
	if err != nil || len(r.Segments) != 0 {
		t.Fatalf("%v, %v", r, err)
	}
}
