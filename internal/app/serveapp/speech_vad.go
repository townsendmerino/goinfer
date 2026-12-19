package serveapp

import (
	"encoding/json"
	"fmt"
	"math"

	"github.com/townsendmerino/goinfer/internal/runtime/vad"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
)

// speechChunking is how a request's clip is cut to its speech: the VAD's parameters, and the silence kept between two
// stretches of speech (whisper.TranscribeOptions.SpeechGap).
type speechChunking struct {
	vad vad.Params
	gap int
}

// autoChunking is chunking_strategy "auto": the settings docs/measurements/is-c1-vad-final-2026-12/RESULTS.md checked.
var autoChunking = speechChunking{vad: vad.Params{Threshold: 0.5, MinSpeechMs: 250, MinSilenceMs: 100, SpeechPadMs: 300}, gap: whisper.SampleRate}

// parseChunking reads OpenAI's chunking_strategy form field: empty is none (the whole clip is transcribed), "auto" is
// autoChunking, and a JSON object {"type": "server_vad", "threshold", "prefix_padding_ms",
// "silence_duration_ms"} sets the threshold, the padding kept before and after speech, and the silence that ends it,
// each absent field taking OpenAI's documented default (0.5, 300 ms, 200 ms), with no silence kept between stretches.
func parseChunking(v string) (*speechChunking, error) {
	switch v {
	case "":
		return nil, nil
	case "auto":
		c := autoChunking
		return &c, nil
	}
	var c struct {
		Type              string   `json:"type"`
		Threshold         *float64 `json:"threshold"`
		PrefixPaddingMs   *int     `json:"prefix_padding_ms"`
		SilenceDurationMs *int     `json:"silence_duration_ms"`
	}
	if err := json.Unmarshal([]byte(v), &c); err != nil {
		return nil, fmt.Errorf("chunking_strategy %q must be \"auto\" or a server_vad object", v)
	}
	if c.Type != "server_vad" {
		return nil, fmt.Errorf("chunking_strategy type %q is not supported: \"server_vad\"", c.Type)
	}
	p := vad.Params{Threshold: 0.5, SpeechPadMs: 300, MinSilenceMs: 200, MinSpeechMs: vad.Defaults.MinSpeechMs}
	if c.Threshold != nil {
		if t := *c.Threshold; math.IsNaN(t) || t <= 0 || t >= 1 {
			return nil, fmt.Errorf("chunking_strategy threshold %v must be between 0 and 1", t)
		}
		p.Threshold = *c.Threshold
	}
	for _, f := range []struct {
		name string
		v    *int
		dst  *int
	}{{"prefix_padding_ms", c.PrefixPaddingMs, &p.SpeechPadMs}, {"silence_duration_ms", c.SilenceDurationMs, &p.MinSilenceMs}} {
		if f.v != nil {
			if *f.v < 1 || *f.v > 10000 {
				return nil, fmt.Errorf("chunking_strategy %s %d must be from 1 to 10000", f.name, *f.v)
			}
			*f.dst = *f.v
		}
	}
	return &speechChunking{vad: p}, nil
}

// speechSpans runs Silero VAD over samples (16 kHz) and returns the speech it finds as Whisper's spans; an empty, non-nil
// slice when it finds none.
func speechSpans(samples []float32, p vad.Params) ([]whisper.Span, error) {
	m, err := vad.Load()
	if err != nil {
		return nil, err
	}
	out := []whisper.Span{}
	for _, s := range vad.Segments(m.Probs(samples), len(samples), p) {
		out = append(out, whisper.Span{Start: s.Start, End: s.End})
	}
	return out, nil
}
