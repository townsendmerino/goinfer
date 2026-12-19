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

// SpeechSplitPause is the TranscribeOptions.SpeechSplit for a VAD's spans: 2 s of cut pause. Pauses inside an utterance are
// shorter, so a sentence keeps its window (docs/code-notes/whisper.md, "A new window after a long cut pause").
const SpeechSplitPause = 2 * SampleRate

// SpeechResumeLeft is the TranscribeOptions.SpeechResume for a VAD's spans, 3 s: a complete text's last timestamp can be a second
// or two early (docs/code-notes/whisper.md, "Going on after an early stop").
const SpeechResumeLeft = 3 * SampleRate

// SpeechKeepOver is the TranscribeOptions.SpeechKeep for a VAD's spans, 1 s: more than the shortest sound the VAD keeps with 300 ms of
// padding on each side (docs/code-notes/whisper.md, "Keeping speech the no-speech rule would drop").
const SpeechKeepOver = SampleRate

// languageMin is how much of the spans' speech a window needs for the language to be detected from it.
const languageMin = SampleRate

// resumeMin is the least a resumed window advances, in feature frames: it bounds the windows a clip can take.
const resumeMin = 100

// speechPart is audio the long-form loop decodes in windows of its own: a whole clip (speech nil), or some of its spans joined.
// sound is nil unless the silence guard is on.
type speechPart struct {
	samples []float32
	speech  *speechMap
	sound   *soundMap
}

// splitSpeech is joinSpeech over each run of spans with no cut pause of split samples or more between two; split 0 makes one
// run. A run with no audio is left out.
func splitSpeech(samples []float32, spans []Span, gap, split int) []speechPart {
	var parts []speechPart
	for len(spans) > 0 {
		n := 1
		for n < len(spans) && (split == 0 || spans[n].Start-spans[n-1].End < split) {
			n++
		}
		if x, m := joinSpeech(samples, spans[:n], gap); len(x) > 0 {
			parts = append(parts, speechPart{samples: x, speech: m})
		}
		spans = spans[n:]
	}
	return parts
}

// languageWindow encodes the window of the whole clip that o.Speech's language is detected from. It is the one the loop would decode
// first without spans, so cutting the clip does not change the language, unless that holds too little speech: then the first that
// starts at a span and holds enough, if any does.
func (t *Transcriber) languageWindow(samples []float32, o TranscribeOptions) ([]float32, error) {
	feats, T, err := t.clipFeatures(samples)
	if err != nil {
		return nil, err
	}
	var sound *soundMap
	if o.SkipSilence {
		sound = newSoundMap(samples)
	}
	first := 0
	for first < T {
		skip := sound.window(first, min(T-first, WindowFrames)).skip
		if skip == 0 {
			break
		}
		first += skip
	}
	if first >= T {
		first = 0
	}
	clip := &speechMap{}
	starts := []int{first}
	for _, s := range o.Speech {
		clip.starts, clip.ends = append(clip.starts, max(s.Start, 0)), append(clip.ends, min(s.End, len(samples)))
		starts = append(starts, min(max(s.Start, 0)/hop, T-1))
	}
	at := first
	for _, s := range starts {
		if clip.within(s, min(s+WindowFrames, T)) >= languageMin {
			at = s
			break
		}
	}
	return t.Enc.Forward(Window(feats, t.Mels, T, at, min(T-at, WindowFrames)))
}

// frame is the clip's feature frame of seek, one in the joined audio; a nil map leaves it.
func (m *speechMap) frame(seek int) int {
	if m == nil {
		return seek
	}
	return int(m.at(float64(seek)*timePrecisionFeatures, false)/timePrecisionFeatures + 0.5)
}

// resume is how far the window of num feature frames at seek advances when its text ends end frames in: to there when the
// window holds more than left samples of speech after it, else all of it. A nil map holds none.
func (m *speechMap) resume(seek, num, end, left int) int {
	if m == nil || end < resumeMin {
		return num
	}
	if m.within(seek+end, seek+num) <= left {
		return num
	}
	return end
}

// within is the speech between two feature frames of the joined audio, in samples; none in a nil map.
func (m *speechMap) within(from, to int) (speech int) {
	if m == nil {
		return 0
	}
	for i := range m.starts {
		speech += max(0, min(m.ends[i], to*hop)-max(m.starts[i], from*hop))
	}
	return speech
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
