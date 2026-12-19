package serveapp

import (
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/vad"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
)

func TestParseChunking(t *testing.T) {
	for in, want := range map[string]*speechChunking{
		"":                      {},
		"auto":                  {vad.Params{Threshold: 0.5, SpeechPadMs: 300, MinSilenceMs: 100, MinSpeechMs: 250}, 16000},
		`{"type":"server_vad"}`: {vad.Params{Threshold: 0.5, SpeechPadMs: 300, MinSilenceMs: 200, MinSpeechMs: 250}, 0},
		`{"type":"server_vad","threshold":0.7,"prefix_padding_ms":100,"silence_duration_ms":500}`: {vad.Params{Threshold: 0.7, SpeechPadMs: 100, MinSilenceMs: 500, MinSpeechMs: 250}, 0},
	} {
		got, err := parseChunking(in)
		if err != nil {
			t.Fatalf("%q: %v", in, err)
		}
		if in == "" {
			if got != nil {
				t.Errorf("empty: %+v, want none", got)
			}
			continue
		}
		if *got != *want {
			t.Errorf("%q: %+v, want %+v", in, *got, *want)
		}
	}
	for _, in := range []string{"manual", `{"type":"semantic_vad"}`, `{"type":"server_vad","threshold":1.5}`, `{"type":"server_vad","prefix_padding_ms":-1}`, `{`} {
		if _, err := parseChunking(in); err == nil || !strings.Contains(err.Error(), "chunking_strategy") {
			t.Errorf("%q: %v, want a refusal naming chunking_strategy", in, err)
		}
	}
}

// TestTranscriptions_chunking: chunking_strategy reaches the engine as speech spans (none found in a silent clip: empty,
// not nil) with the pause that starts a new window and the speech that resumes one, its absence leaves the whole clip, a bad value is a 400, and the translations route
// takes the field too. Only auto keeps silence between stretches.
func TestTranscriptions_chunking(t *testing.T) {
	s, st := speechServer(t)
	wav := wavBytes(16000, 16000)
	if rec := post(t, s, map[string]string{}, nil, wav); rec.Code != 200 || st.got.Speech != nil || st.got.SpeechSplit != 0 || st.got.SpeechResume != 0 || st.got.SpeechKeep != 0 || st.got.SpeechGap != 0 {
		t.Fatalf("no chunking_strategy: %d, speech %v, split %d, resume %d", rec.Code, st.got.Speech, st.got.SpeechSplit, st.got.SpeechResume)
	}
	if rec := post(t, s, map[string]string{"chunking_strategy": "auto"}, nil, wav); rec.Code != 200 || st.got.Speech == nil || len(st.got.Speech) != 0 {
		t.Fatalf("auto on silence: %d, speech %v (want empty, not nil)", rec.Code, st.got.Speech)
	}
	for v, gap := range map[string]int{"auto": 16000, `{"type":"server_vad"}`: 0} {
		if rec := post(t, s, map[string]string{"chunking_strategy": v}, nil, wav); rec.Code != 200 || st.got.SpeechSplit != whisper.SpeechSplitPause || st.got.SpeechResume != whisper.SpeechResumeLeft || st.got.SpeechKeep != whisper.SpeechKeepOver {
			t.Errorf("%s: %d, split %d, resume %d, keep %d; want %d, %d and %d", v, rec.Code, st.got.SpeechSplit, st.got.SpeechResume, st.got.SpeechKeep, whisper.SpeechSplitPause, whisper.SpeechResumeLeft, whisper.SpeechKeepOver)
		}
		if st.got.SpeechGap != gap {
			t.Errorf("%s: gap %d, want %d", v, st.got.SpeechGap, gap)
		}
	}
	if rec := post(t, s, map[string]string{"chunking_strategy": "nope"}, nil, wav); rec.Code != 400 || !strings.Contains(rec.Body.String(), "chunking_strategy") {
		t.Errorf("bad chunking_strategy: %d %q", rec.Code, rec.Body.String())
	}
	if rec := postTranslation(t, s, map[string]string{"chunking_strategy": "auto"}, wav); rec.Code != 200 || st.got.Task != "translate" || st.got.Speech == nil || st.got.SpeechGap != 16000 || st.got.SpeechSplit != whisper.SpeechSplitPause {
		t.Errorf("translations with chunking_strategy: %d %q, %+v", rec.Code, rec.Body.String(), st.got)
	}
}
