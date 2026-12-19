package whisper

import (
	"math"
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

func TestSplitSpeech(t *testing.T) {
	const sec = SampleRate
	x := make([]float32, 30*sec)
	spans := []Span{{sec, 2 * sec}, {4*sec - 1, 5 * sec}, {7 * sec, 8 * sec}, {20 * sec, 21 * sec}, {40 * sec, 41 * sec}}
	starts := func(split int) (got [][]Span) {
		for _, p := range splitSpeech(x, spans, sec, split) {
			got = append(got, p.speech.spans)
		}
		return got
	}
	// a pause one sample short of the split joins, one of exactly the split does not; the span past the clip's end leaves no part
	want := [][]Span{spans[:2], spans[2:3], spans[3:4]}
	if got := starts(2 * sec); !slices.EqualFunc(got, want, slices.Equal) {
		t.Errorf("split at 2 s: %v, want %v", got, want)
	}
	if got := starts(0); len(got) != 1 || !slices.Equal(got[0], spans[:4]) {
		t.Errorf("split 0: %v, want one part", got)
	}
}

// Through TranscribeWith: speech on each side of a long cut pause is decoded in windows of its own, so its tokens are those
// of the two parts transcribed apart, timed on the clip; a pause under SpeechSplit joins as without it.
func TestTranscribe_speechSplit(t *testing.T) {
	const sec = SampleRate
	tr, _ := tinyTS(t)
	x := noise(40*sec, -20, 1)
	run := func(x []float32, o TranscribeOptions) *LongResult {
		t.Helper()
		r, err := tr.TranscribeWith(x, o)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	a, b := Span{2 * sec, 6 * sec}, Span{20 * sec, 25 * sec}
	first := run(x[a.Start:a.End], TranscribeOptions{SkipSilence: true})
	second := run(x[b.Start:b.End], TranscribeOptions{SkipSilence: true, Language: first.Language}) // detected once, on the first part
	joined := run(x, TranscribeOptions{SkipSilence: true, Speech: []Span{a, b}, SpeechGap: sec})

	var streamed []Segment
	o := TranscribeOptions{SkipSilence: true, Speech: []Span{a, b}, SpeechGap: sec, SpeechSplit: 14 * sec,
		OnSegments: func(s []Segment) { streamed = append(streamed, s...) }}
	got := run(x, o)
	if want := slices.Concat(first.Tokens, second.Tokens); !slices.Equal(got.Tokens, want) || slices.Equal(got.Tokens, joined.Tokens) {
		t.Fatalf("tokens %v, want the two parts' %v, not the joined %v", got.Tokens, want, joined.Tokens)
	}
	if got.Language != first.Language || len(got.Segments) != len(first.Segments)+len(second.Segments) || len(streamed) != len(got.Segments) {
		t.Fatalf("language %q, %d segments, %d streamed", got.Language, len(got.Segments), len(streamed))
	}
	for i, s := range got.Segments {
		want, span := first.Segments, a
		k := i
		if i >= len(first.Segments) {
			want, span, k = second.Segments, b, i-len(first.Segments)
		}
		at := float64(span.Start) / sec
		if math.Abs(s.Start-want[k].Start-at) > 1e-9 || math.Abs(s.End-want[k].End-at) > 1e-9 || s.Seek != want[k].Seek+span.Start/hop {
			t.Errorf("segment %d is %v to %v, seek %d; want %v to %v and %d, %v s on", i, s.Start, s.End, s.Seek, want[k].Start, want[k].End, want[k].Seek, at)
		}
		if !slices.Equal(streamed[i].Tokens, s.Tokens) || streamed[i].Start != s.Start {
			t.Errorf("segment %d streamed as %+v", i, streamed[i])
		}
	}
	o.SpeechSplit = 14*sec + 1
	if got := run(x, o); !slices.Equal(got.Tokens, joined.Tokens) {
		t.Errorf("a pause under the split: tokens %v, want the joined %v", got.Tokens, joined.Tokens)
	}
	if _, err := tr.TranscribeWith(x, TranscribeOptions{SpeechSplit: -1}); err == nil {
		t.Error("a negative SpeechSplit was accepted")
	}
}

// The text before a long cut pause conditions the window after it, as it does any later window, and so does the caller's prompt.
func TestTranscribe_speechSplitKeepsTheEarlierText(t *testing.T) {
	const sec = SampleRate
	tr, _ := tinyTS(t)
	x := noise(40*sec, -20, 1)
	o := TranscribeOptions{SkipSilence: true, Speech: []Span{{2 * sec, 6 * sec}, {20 * sec, 25 * sec}}, SpeechSplit: sec, Prompt: []int{5, 6, 7}}
	prompts := func(cond bool) (first, last int) {
		o.ConditionOnPrev = cond
		r, err := tr.TranscribeWith(x, o)
		if err != nil {
			t.Fatal(err)
		}
		at := slices.IndexFunc(r.Windows, func(w WindowInfo) bool { return w.Seek >= 2000 && !w.Skipped })
		if at <= 0 {
			t.Fatalf("no decoded window after the pause: %+v", r.Windows)
		}
		return r.Windows[0].PromptLen, r.Windows[at].PromptLen
	}
	if first, last := prompts(true); last <= first {
		t.Errorf("conditioned: %d prompt tokens after the pause, %d before it", last, first)
	}
	if first, last := prompts(false); last != first {
		t.Errorf("not conditioned: %d prompt tokens after the pause, want the caller's prompt alone, %d", last, first)
	}
}

// A part is judged against the whole clip's loud frames: breath-level noise after a long cut pause is skipped, as it is when joined.
func TestMapSound_loudIsTheClips(t *testing.T) {
	const sec = SampleRate
	x := slices.Concat(noise(5*sec, -20, 1), make([]float32, 5*sec), noise(5*sec, -50, 2))
	parts := splitSpeech(x, []Span{{0, 5 * sec}, {10 * sec, 15 * sec}}, 0, sec)
	mapSound(parts)
	if len(parts) != 2 || parts[0].sound.loud != parts[1].sound.loud || !parts[1].sound.window(0, 500).apart {
		t.Errorf("%d parts; the quiet one is not judged against the loud one", len(parts))
	}
}

func TestSpeechMap_resume(t *testing.T) {
	const sec = SampleRate
	// joined: 0-4 s of speech, 1 s of gap, 5-12 s of speech
	_, m := joinSpeech(make([]float32, 40*sec), []Span{{0, 4 * sec}, {20 * sec, 27 * sec}}, sec)
	for _, c := range []struct {
		name            string
		seek, num, end  int
		left, wantFrame int
	}{
		{"8 s of speech left", 0, 3000, 300, 3 * sec, 300},
		{"as much as may be left", 0, 3000, 900, 3 * sec, 3000},
		{"a sample more", 0, 3000, 900, 3*sec - 1, 900},
		{"the gap is not speech", 0, 3000, 400, 7 * sec, 3000},
		{"speech past the window is the next one's", 0, 700, 400, 2 * sec, 700},
		{"a later window", 500, 3000, 300, 3 * sec, 300},
		{"too little of an advance", 0, 3000, resumeMin - 1, 3 * sec, 3000},
	} {
		if got := m.resume(c.seek, c.num, c.end, c.left); got != c.wantFrame {
			t.Errorf("%s: advances %d frames, want %d", c.name, got, c.wantFrame)
		}
	}
	if got := (*speechMap)(nil).resume(0, 3000, 300, sec); got != 3000 {
		t.Errorf("no spans: advances %d, want the whole window", got)
	}
}

// Through TranscribeWith: a text cut by MaxLength to "timestamp, word, timestamp" ends the window on a single timestamp with
// most of its speech undecoded. Without SpeechResume the rest is passed over; with it the next window starts at the timestamp.
func TestTranscribe_speechResume(t *testing.T) {
	const sec = SampleRate
	tr, _ := tinyTS(t)
	x := noise(20*sec, -20, 1)
	run := func(o TranscribeOptions) *LongResult {
		t.Helper()
		r, err := tr.TranscribeWith(x, o)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	o := TranscribeOptions{SkipSilence: true, Speech: []Span{{0, len(x)}}}
	tr.Gen.MaxLength = 3 // the tokens a window may generate past its prompt
	passed := run(o)
	if n := len(passed.Tokens); n != 3 || len(passed.Windows) != 1 || passed.Tokens[2] <= tr.Gen.NoTimestamps || passed.Segments[0].End > 10 {
		t.Fatalf("the window does not stop early: %+v in %d windows", passed.Segments, len(passed.Windows))
	}
	end := passed.Segments[0].End
	o.SpeechResume = 3 * sec
	got := run(o)
	if len(got.Windows) < 2 || got.Windows[1].Seek != int(math.Round(end*100)) || !slices.Equal(got.Tokens[:3], passed.Tokens) || len(got.Segments) < 2 || got.Segments[1].Start < end {
		t.Errorf("after a stop at %v s: segments %+v, windows %+v", end, got.Segments, got.Windows)
	}
	o.Speech = nil
	if whole := run(o); len(whole.Windows) != 1 {
		t.Errorf("without spans SpeechResume made %d windows", len(whole.Windows))
	}
	if _, err := tr.TranscribeWith(x, TranscribeOptions{SpeechResume: -1}); err == nil {
		t.Error("a negative SpeechResume was accepted")
	}
}

// Through TranscribeWith, with thresholds every window falls under: Whisper's no-speech rule drops them all. SpeechKeep keeps
// those that hold more of the spans' speech than it and sends them to the next temperature; without spans it changes nothing.
func TestTranscribe_speechKeep(t *testing.T) {
	const sec = SampleRate
	tr, _ := tinyTS(t)
	x := noise(20*sec, -20, 1)
	logprob, noSpeech := 0.0, -1.0 // every average is under the first, every probability over the second
	o := TranscribeOptions{SkipSilence: true, Speech: []Span{{0, 2 * sec}, {10 * sec, 14 * sec}}, SpeechSplit: sec,
		Temperatures: []float64{0, 0.2}, LogprobThreshold: &logprob, NoSpeechThreshold: &noSpeech}
	run := func(o TranscribeOptions) *LongResult {
		t.Helper()
		r, err := tr.TranscribeWith(x, o)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	if r := run(o); len(r.Segments) != 0 {
		t.Fatalf("the no-speech rule kept %+v", r.Segments)
	}
	o.SpeechKeep = 3 * sec
	r := run(o)
	if len(r.Segments) == 0 || r.Segments[0].Start < 10 {
		t.Errorf("only the second part holds over 3 s of speech; kept %+v", r.Segments)
	}
	for _, w := range r.Windows {
		if kept := w.Seek == 1000; len(w.Attempts) > 0 && w.Seek <= 1000 && (w.Skipped == kept || (len(w.Attempts) == 2) != kept) {
			t.Errorf("window at %d: skipped %v after attempts at %v", w.Seek, w.Skipped, w.Attempts)
		}
	}
	o.SpeechKeep = 4 * sec
	if r := run(o); len(r.Segments) != 0 {
		t.Errorf("a part with exactly SpeechKeep of speech was kept: %+v", r.Segments)
	}
	o.Speech, o.SpeechKeep = nil, sec
	if r := run(o); len(r.Segments) != 0 {
		t.Errorf("without spans SpeechKeep kept %+v", r.Segments)
	}
	if _, err := tr.TranscribeWith(x, TranscribeOptions{SpeechKeep: -1}); err == nil {
		t.Error("a negative SpeechKeep was accepted")
	}
}

// Through TranscribeWith: with no language given, spans are decoded in the language of the uncut clip, detected once on the window
// the loop starts with when it has no spans, or, when that holds no speech, on the uncut clip from the speech on.
func TestTranscribe_speechLanguage(t *testing.T) {
	const sec = SampleRate
	tr, _ := tinyTS(t)
	tr.Gen.LangToID = map[string]int{}
	for i := range 40 {
		tr.Gen.LangToID[LanguageToken(string([]rune{'a' + rune(i/26), 'a' + rune(i%26)}))] = 150 + i
	}
	run := func(x []float32, o TranscribeOptions) *LongResult {
		t.Helper()
		r, err := tr.TranscribeWith(x, o)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	x := noise(70*sec, -20, 3)
	feats, T, err := tr.clipFeatures(x)
	if err != nil {
		t.Fatal(err)
	}
	enc, err := tr.Enc.Forward(Window(feats, tr.Mels, T, 4000, WindowFrames))
	if err != nil {
		t.Fatal(err)
	}
	late, _, err := tr.Dec.Detect(enc, tr.Gen)
	if err != nil {
		t.Fatal(err)
	}
	quiet := slices.Concat(make([]float32, 35*sec), x[:20*sec])
	for _, c := range []struct {
		name  string
		x     []float32
		spans []Span
		want  string
	}{
		{"speech in the first window", x, []Span{{20 * sec, 22 * sec}, {45 * sec, 50 * sec}}, run(x, TranscribeOptions{SkipSilence: true}).Language},
		{"silence first", quiet, []Span{{36 * sec, 37 * sec}, {50 * sec, 52 * sec}}, run(quiet, TranscribeOptions{SkipSilence: true}).Language},
		{"no speech in the first window", x, []Span{{40 * sec, 42 * sec}}, late},
	} {
		o := TranscribeOptions{SkipSilence: true, Speech: c.spans, SpeechSplit: 2 * sec}
		got := run(c.x, o)
		joined := run(c.x[c.spans[0].Start:c.spans[0].End], TranscribeOptions{SkipSilence: true}).Language
		if joined == c.want {
			t.Errorf("%s: the cut speech is detected as %s too: the case shows nothing", c.name, joined)
		}
		if got.Language != c.want {
			t.Errorf("%s: language %s, want the uncut clip's, %s", c.name, got.Language, c.want)
		}
		o.Language = c.want[2 : len(c.want)-2]
		if named := run(c.x, o); !slices.Equal(got.Tokens, named.Tokens) {
			t.Errorf("%s: tokens %v, want those with the language named, %v", c.name, got.Tokens, named.Tokens)
		}
	}
}
