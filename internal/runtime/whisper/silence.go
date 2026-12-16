package whisper

import (
	"math"
	"slices"
)

// The silence guard (TranscribeOptions.SkipSilence). Whisper writes text for audio that holds none: large-v3-turbo gives 30 s of zeros
// " Thank you." at an average log-probability of -0.25 and a no-speech probability of 1e-10, so neither of the reference's thresholds
// skips it, and transformers and openai-whisper both return that text. The guard reads the waveform instead. It is not part
// of transformers' generate, so it is off unless asked for.
const (
	soundFrame   = SampleRate * 30 / 1000 // the stretch one level is measured over, 30 ms
	soundRun     = 3                      // frames in a row over the floor that count as sound: a click is shorter, a syllable is not
	soundBelowDB = 35                     // the floor, this far under the clip's loud frames (its 95th percentile)
	soundMinDB   = -60                    // and never under this level (0 dB is full scale)
)

// soundMap says which parts of a clip hold sound.
type soundMap struct {
	runs    [][2]int // sample ranges [start, end) of the runs over the floor, in order
	samples int
}

// newSoundMap measures samples' levels, each frame's about its own mean, so a constant offset is silence.
func newSoundMap(samples []float32) *soundMap {
	level := make([]float64, 0, len(samples)/soundFrame+1)
	for f := range slices.Chunk(samples, soundFrame) {
		var sum, sq float64
		for _, v := range f {
			sum += float64(v)
			sq += float64(v) * float64(v)
		}
		n := float64(len(f))
		level = append(level, 10*math.Log10(max(sq/n-(sum/n)*(sum/n), 1e-20)))
	}
	m := &soundMap{samples: len(samples)}
	if len(level) == 0 {
		return m
	}
	sorted := slices.Sorted(slices.Values(level))
	floor := max(sorted[len(sorted)*95/100]-soundBelowDB, soundMinDB)
	for i := 0; i < len(level); i++ {
		start := i
		for i < len(level) && level[i] > floor {
			i++
		}
		if i-start >= soundRun {
			m.runs = append(m.runs, [2]int{start * soundFrame, min(i*soundFrame, len(samples))})
		}
	}
	return m
}

// silent reports whether the window of num feature frames at seek holds no sound: no run lies in it for as long as a run must be, so the
// last few milliseconds of speech before a pause do not make the pause sound. A nil map (the guard off) calls nothing silent.
func (m *soundMap) silent(seek, num int) bool {
	if m == nil {
		return false
	}
	start, end := seek*hop, (seek+num)*hop
	return !slices.ContainsFunc(m.runs, func(r [2]int) bool { return min(r[1], end)-max(r[0], start) >= soundRun*soundFrame })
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
