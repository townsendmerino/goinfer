package vad

import "math"

// Params are get_speech_timestamps' thresholds. The zero value of a field reads as the project's default, except
// NegThreshold, whose zero reads as Threshold - 0.15, and MaxSpeech, whose zero reads as no limit.
type Params struct {
	Threshold    float64 // a frame at or above it is speech; default 0.5
	NegThreshold float64 // a frame below it is silence; default Threshold - 0.15
	MinSpeechMs  int     // a segment no longer than this is dropped; default 250
	MinSilenceMs int     // a silence shorter than this does not end a segment; default 100
	SpeechPadMs  int     // each segment is widened by this on both sides; default 30
	MaxSpeechS   float64 // a segment longer than this is split; default none
}

// Defaults are get_speech_timestamps' defaults.
var Defaults = Params{Threshold: 0.5, MinSpeechMs: 250, MinSilenceMs: 100, SpeechPadMs: 30}

func (p Params) resolved() Params {
	if p.Threshold == 0 {
		p.Threshold = Defaults.Threshold
	}
	if p.NegThreshold == 0 {
		p.NegThreshold = p.Threshold - 0.15
	}
	if p.MinSpeechMs == 0 {
		p.MinSpeechMs = Defaults.MinSpeechMs
	}
	if p.MinSilenceMs == 0 {
		p.MinSilenceMs = Defaults.MinSilenceMs
	}
	if p.SpeechPadMs == 0 {
		p.SpeechPadMs = Defaults.SpeechPadMs
	}
	if p.MaxSpeechS == 0 {
		p.MaxSpeechS = math.Inf(1)
	}
	return p
}

// Span is a stretch of audio in samples, [Start, End).
type Span struct{ Start, End int }

// Segments is get_speech_timestamps over probs (Probs of a clip of n samples): the speech spans, padded, in samples.
func Segments(probs []float32, n int, p Params) []Span {
	p = p.resolved()
	const sr, w = SampleRate, frame
	minSpeech := float64(sr * p.MinSpeechMs / 1000)
	pad := float64(sr * p.SpeechPadMs / 1000)
	maxSpeech := sr*p.MaxSpeechS - w - 2*pad
	minSilence := float64(sr * p.MinSilenceMs / 1000)
	minSilenceAtMax := float64(sr * 98 / 1000)

	var speeches []Span
	triggered := false
	cur, have := Span{}, false
	tempEnd, prevEnd, nextStart := 0, 0, 0
	for i, p32 := range probs {
		prob, at := float64(p32), w*i
		if prob >= p.Threshold && tempEnd != 0 {
			tempEnd = 0
			if nextStart < prevEnd {
				nextStart = at
			}
		}
		if prob >= p.Threshold && !triggered {
			triggered = true
			cur, have = Span{Start: at}, true
			continue
		}
		if triggered && float64(at-cur.Start) > maxSpeech {
			if prevEnd != 0 {
				cur.End = prevEnd
				speeches = append(speeches, cur)
				cur, have = Span{}, false
				if nextStart < prevEnd {
					triggered = false
				} else {
					cur, have = Span{Start: nextStart}, true
				}
				prevEnd, nextStart, tempEnd = 0, 0, 0
			} else {
				cur.End = at
				speeches = append(speeches, cur)
				cur, have = Span{}, false
				prevEnd, nextStart, tempEnd = 0, 0, 0
				triggered = false
				continue
			}
		}
		if prob < p.NegThreshold && triggered {
			if tempEnd == 0 {
				tempEnd = at
			}
			if float64(at-tempEnd) > minSilenceAtMax {
				prevEnd = tempEnd
			}
			if float64(at-tempEnd) < minSilence {
				continue
			}
			cur.End = tempEnd
			if float64(cur.End-cur.Start) > minSpeech {
				speeches = append(speeches, cur)
			}
			cur, have = Span{}, false
			prevEnd, nextStart, tempEnd = 0, 0, 0
			triggered = false
			continue
		}
	}
	if have && float64(n-cur.Start) > minSpeech {
		cur.End = n
		speeches = append(speeches, cur)
	}
	ipad := int(pad)
	for i := range speeches {
		s := &speeches[i]
		if i == 0 {
			s.Start = max(0, s.Start-ipad)
		}
		if i != len(speeches)-1 {
			gap := speeches[i+1].Start - s.End
			if gap < 2*ipad {
				half := floorDiv(gap, 2)
				s.End += half
				speeches[i+1].Start = max(0, speeches[i+1].Start-half)
			} else {
				s.End = min(n, s.End+ipad)
				speeches[i+1].Start = max(0, speeches[i+1].Start-ipad)
			}
		} else {
			s.End = min(n, s.End+ipad)
		}
	}
	return speeches
}

// floorDiv is Python's //.
func floorDiv(a, b int) int {
	q := a / b
	if (a%b != 0) && ((a < 0) != (b < 0)) {
		q--
	}
	return q
}
