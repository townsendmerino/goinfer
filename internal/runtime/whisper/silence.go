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
	if len(m.level) > 0 {
		m.loud = slices.Sorted(slices.Values(m.level))[len(m.level)*95/100]
	}
	return m
}

// silent returns how many of the num feature frames at seek to pass over because the window holds no sound, 0 when it holds some. Only
// frames wholly in the window count, so the last few milliseconds of speech before a pause do not make the pause sound; sound that
// starts too near the window's end to count is left for the next window. A nil map (the guard off) calls nothing silent.
func (m *soundMap) silent(seek, num int) int {
	if m == nil {
		return 0
	}
	first := min((seek*hop+soundFrame-1)/soundFrame, len(m.level))
	w := m.level[first:max(first, min((seek+num)*hop/soundFrame, len(m.level)))]
	floor := m.loud - soundBelowDB
	background := slices.DeleteFunc(slices.Sorted(slices.Values(w)), func(v float64) bool { return v < soundNoneDB })
	if len(background) > 0 {
		floor = min(floor, background[len(background)/10]+soundOverDB)
	}
	floor = max(floor, soundMinDB)
	run := 0
	for _, v := range w {
		if v <= floor {
			run = 0
		} else if run++; run == soundRun {
			return 0
		}
	}
	if at := (first+len(w)-run)*soundFrame/hop - seek; run > 0 && at > 0 {
		return at
	}
	return num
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
