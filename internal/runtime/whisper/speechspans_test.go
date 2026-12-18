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
	j, m := joinSpeech(x, []Span{{SampleRate, 2 * SampleRate}, {3 * SampleRate, 3 * SampleRate}, {5 * SampleRate, 7 * SampleRate}}, 0)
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

// A gap is zeros between two spans, no longer than what the clip had there; a time inside it is the near edge of the span it
// belongs to.
func TestSpeechMap_gap(t *testing.T) {
	const sec = SampleRate
	x := make([]float32, 10*sec)
	for i := range x {
		x[i] = 1
	}
	// 1-2 s, 3 s cut (the gap is 1 s), 5-6 s, touching 6-7 s (none), 0.5 s cut (0.5 s), 7.5-8 s
	j, m := joinSpeech(x, []Span{{sec, 2 * sec}, {5 * sec, 6 * sec}, {6 * sec, 7 * sec}, {7*sec + sec/2, 8 * sec}}, sec)
	if len(j) != 5*sec {
		t.Fatalf("joined %d samples, want %d", len(j), 5*sec)
	}
	for i, v := range j {
		quiet := i >= sec && i < 2*sec || i >= 4*sec && i < 4*sec+sec/2
		if (v == 0) != quiet {
			t.Fatalf("sample %d is %v, in a gap: %v", i, v, quiet)
		}
	}
	for _, c := range []struct {
		t    float64
		end  bool
		want float64
	}{{0.5, false, 1.5}, {1, true, 2}, {1.5, true, 2}, {2, true, 2}, {1, false, 5}, {1.5, false, 5}, {2.5, true, 5.5}, {3, true, 6}, {3, false, 6},
		{4.25, true, 7}, {4.25, false, 7.5}, {5, true, 8}} {
		if got := m.at(c.t, c.end); got != c.want {
			t.Errorf("at(%v, end %v) = %v, want %v", c.t, c.end, got, c.want)
		}
	}
}

// SpeechGap reaches the decoder: two spans with a gap give the tokens of the same audio joined by hand.
func TestTranscribe_speechGap(t *testing.T) {
	const sec = SampleRate
	tr, _ := tinyTS(t)
	x := noise(40*sec, -20, 1)
	a, b := x[2*sec:12*sec], x[20*sec:38*sec]
	run := func(x []float32, o TranscribeOptions) *LongResult {
		r, err := tr.TranscribeWith(x, o)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	want := run(slices.Concat(a, make([]float32, 3*sec), b), TranscribeOptions{})
	spans := []Span{{2 * sec, 12 * sec}, {20 * sec, 38 * sec}}
	if got := run(x, TranscribeOptions{Speech: spans, SpeechGap: 3 * sec}); !slices.Equal(got.Tokens, want.Tokens) || len(got.Windows) != len(want.Windows) {
		t.Errorf("tokens %v in %d windows, want %v in %d", got.Tokens, len(got.Windows), want.Tokens, len(want.Windows))
	}
	if _, err := tr.TranscribeWith(x, TranscribeOptions{Speech: spans, SpeechGap: -1}); err == nil {
		t.Error("a negative SpeechGap was accepted")
	}
}

func TestTranscribe_emptySpeechIsNoText(t *testing.T) {
	// no decoder is touched: an empty, non-nil Speech returns before any work
	r, err := (&Transcriber{}).TranscribeWith(make([]float32, SampleRate), TranscribeOptions{Speech: []Span{}})
	if err != nil || len(r.Segments) != 0 {
		t.Fatalf("%v, %v", r, err)
	}
}
