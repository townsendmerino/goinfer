package whisper

import (
	"math"
	"slices"
)

// The silence guard (TranscribeOptions.SkipSilence). Whisper writes text for audio that holds none: large-v3-turbo gives 30 s of zeros
// " Thank you." at an average log-probability of -0.25 and a no-speech probability of 1e-10, so neither of the reference's thresholds
// skips it, and transformers and openai-whisper both return that text. The guard reads the waveform instead. It is not part
// of transformers' generate, so it is off unless asked for.
//
// A frame is sound when it is over the floor: under the clip's loud frames by a margin, so a room's hum between sentences is not sound,
// but no higher than a margin over the window's own background, so a quiet voice in a clip with a loud one is.
const (
	soundFrame   = SampleRate * 30 / 1000 // the stretch one level is measured over, 30 ms
	soundRun     = 3                      // frames in a row over the floor that count as sound: a click is shorter, a syllable is not
	soundBelowDB = 35                     // the floor, this far under the clip's loud frames (their 95th percentile)
	soundOverDB  = 10                     // or this far over the window's background (its 10th percentile), if that is lower
	soundMinDB   = -60                    // and never under this level (0 dB is full scale)
	soundNoneDB  = -90                    // a frame under this is digital silence, which says nothing of the background

	soundApartDB    = 20  // a window with no sound this near the clip's loud frames is decoded without the earlier text
	soundMinSeconds = 0.5 // a quiet window with less sound than this is passed over
	soundMinTokens  = 1   // and one with less text than this a second of its sound is dropped: speech has three or more
)

// soundMap says which parts of a clip hold sound.
type soundMap struct {
	level   []float64 // each frame's, in dB
	loud    float64   // the clip's loud frames
	samples int
}

// newSoundMap measures samples' levels, each frame's about its own mean, so a constant offset is silence.
func newSoundMap(samples []float32) *soundMap {
	m := &soundMap{samples: len(samples), level: make([]float64, 0, len(samples)/soundFrame+1)}
	for f := range slices.Chunk(samples, soundFrame) {
		var sum, sq float64
		for _, v := range f {
			sum += float64(v)
			sq += float64(v) * float64(v)
		}
		n := float64(len(f))
		m.level = append(m.level, 10*math.Log10(max(sq/n-(sum/n)*(sum/n), 1e-20)))
	}
	m.loud = loudFrames(m.level)
	return m
}

// loudFrames is the 95th percentile of levels, 0 for none.
func loudFrames(levels []float64) float64 {
	if len(levels) == 0 {
		return 0
	}
	return slices.Sorted(slices.Values(levels))[len(levels)*95/100]
}

// mapSound gives each part its sound map. The loud frames are all the parts' together, so a quiet part beside a loud one is
// still judged against the clip.
func mapSound(parts []speechPart) {
	var all []float64
	for i := range parts {
		parts[i].sound = newSoundMap(parts[i].samples)
		all = append(all, parts[i].sound.level...)
	}
	for i := range parts {
		parts[i].sound.loud = loudFrames(all)
	}
}

// windowSound is what the guard finds in one window.
type windowSound struct {
	skip    int     // the feature frames to pass over because the window holds no sound to speak of; 0 when it holds some
	apart   bool    // it is far quieter than the clip's loud frames: decoded without the earlier text, which the model repeats when it hears little
	quiet   bool    // all its sound is under the clip's own floor: a quiet voice beside a loud one, or only breathing or a fan
	seconds float64 // how much of it is sound
}

// tooFewWords reports whether a quiet window's text (n tokens) is too little to be what its sound says.
func (w windowSound) tooFewWords(n int) bool { return w.quiet && float64(n) < soundMinTokens*w.seconds }

// window measures the num feature frames at seek. Only frames wholly in the window count, so the last few milliseconds of speech before a
// pause do not make the pause sound; sound that starts too near the window's end to count is left for the next window. A nil map (the guard
// off) finds nothing to act on.
func (m *soundMap) window(seek, num int) windowSound {
	if m == nil {
		return windowSound{}
	}
	first := min((seek*hop+soundFrame-1)/soundFrame, len(m.level))
	w := m.level[first:max(first, min((seek+num)*hop/soundFrame, len(m.level)))]
	clip := max(m.loud-soundBelowDB, soundMinDB)
	floor := clip
	background := slices.DeleteFunc(slices.Sorted(slices.Values(w)), func(v float64) bool { return v < soundNoneDB })
	if len(background) > 0 {
		floor = max(min(floor, background[len(background)/10]+soundOverDB), soundMinDB)
	}
	frames, last := soundFrames(w, floor)
	inClip, _ := soundFrames(w, clip)
	quiet := inClip == 0
	seconds := float64(frames) * soundFrame / SampleRate
	if quiet && seconds < soundMinSeconds {
		if at := (first+last)*soundFrame/hop - seek; last >= 0 && at > 0 {
			return windowSound{skip: at}
		}
		return windowSound{skip: num}
	}
	apart, _ := soundFrames(w, m.loud-soundApartDB)
	return windowSound{apart: apart == 0, quiet: quiet, seconds: seconds}
}

// soundFrames counts w's frames over floor in runs of soundRun or more, and says where the last such run starts, or the shorter one w ends on
// (-1: neither).
func soundFrames(w []float64, floor float64) (n, last int) {
	last = -1
	run := 0
	for i, v := range w {
		if v <= floor {
			run = 0
			continue
		}
		if run++; run == soundRun {
			n, last = n+soundRun, i+1-run
		} else if run > soundRun {
			n++
		}
	}
	if run > 0 {
		last = len(w) - run
	}
	return n, last
}

// within drops the segments that start at or after the clip's end and ends the others there at the latest. A nil map changes nothing.
func (m *soundMap) within(segs []Segment) []Segment {
	if m == nil {
		return segs
	}
	end := float64(m.samples) / SampleRate
	segs = slices.DeleteFunc(segs, func(s Segment) bool { return s.Start >= end })
	for i := range segs {
		segs[i].End = min(segs[i].End, end)
	}
	return segs
}
