package serveapp

import (
	"encoding/json"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
)

// TestTranscriptions_words: timestamp_granularities[]=word with verbose_json asks the engine for words and returns OpenAI's
// words array ({word, start, end}, the word without its leading space); word alone leaves segments out, word and segment
// return both; word with another format is refused.
func TestTranscriptions_words(t *testing.T) {
	s, st := speechServer(t)
	st.segs[0].Words = []whisper.Word{{Text: " Hello", Start: 0.5, End: 1.2}, {Text: " world.", Start: 1.2, End: 3.21}}
	st.segs[1].Words = []whisper.Word{{Text: " again", Start: 3661.5, End: 3662}}
	wav := wavBytes(16000, 16000)
	type word struct {
		Word       string
		Start, End float64
	}
	for _, c := range []struct {
		grans    []string
		segments bool
	}{{[]string{"word"}, false}, {[]string{"word", "segment"}, true}} {
		rec := post(t, s, map[string]string{"response_format": "verbose_json"}, map[string][]string{"timestamp_granularities[]": c.grans}, wav)
		if rec.Code != 200 {
			t.Fatalf("%v: %d %s", c.grans, rec.Code, rec.Body.String())
		}
		if !st.got.Words {
			t.Errorf("%v: the engine was not asked for words", c.grans)
		}
		var v struct {
			Words    []word
			Segments []map[string]any
		}
		var raw map[string]json.RawMessage
		if err := json.Unmarshal(rec.Body.Bytes(), &v); err != nil || json.Unmarshal(rec.Body.Bytes(), &raw) != nil {
			t.Fatal(err)
		}
		if want := []word{{"Hello", 0.5, 1.2}, {"world.", 1.2, 3.21}, {"again", 3661.5, 3662}}; !slices.Equal(v.Words, want) {
			t.Errorf("%v: words %+v, want %+v", c.grans, v.Words, want)
		}
		if _, has := raw["segments"]; has != c.segments {
			t.Errorf("%v: segments present %v, want %v", c.grans, has, c.segments)
		}
	}
	// segment alone, or nothing asked: no words key, and the engine is not asked to time words
	rec := post(t, s, map[string]string{"response_format": "verbose_json"}, map[string][]string{"timestamp_granularities[]": {"segment"}}, wav)
	if strings.Contains(rec.Body.String(), `"words"`) || st.got.Words {
		t.Errorf("segment only: words in %s (engine asked: %v)", rec.Body.String(), st.got.Words)
	}
	for _, f := range []string{"json", "text", "srt", "vtt"} {
		rec := post(t, s, map[string]string{"response_format": f}, map[string][]string{"timestamp_granularities[]": {"word"}}, wav)
		if rec.Code != 400 || !strings.Contains(rec.Body.String(), "verbose_json") {
			t.Errorf("word with %s: %d %q, want 400 naming verbose_json", f, rec.Code, rec.Body.String())
		}
	}
}

// noWordsSpeech is a checkpoint without alignment heads: the engine refuses to time words.
type noWordsSpeech struct{ stubSpeech }

func (s *noWordsSpeech) TranscribeWith(x []float32, o whisper.TranscribeOptions) (*whisper.LongResult, error) {
	if o.Words {
		return nil, whisper.ErrNoAlignmentHeads
	}
	return s.stubSpeech.TranscribeWith(x, o)
}

func TestTranscriptions_wordsRefusedWithoutAlignmentHeads(t *testing.T) {
	s, _ := speechServer(t)
	s.speech["whisper-small"].eng = &noWordsSpeech{}
	rec := post(t, s, map[string]string{"response_format": "verbose_json"}, map[string][]string{"timestamp_granularities[]": {"word"}}, wavBytes(16000, 16000))
	if rec.Code != 400 || !strings.Contains(rec.Body.String(), "alignment_heads") {
		t.Errorf("%d %q, want 400 naming alignment_heads", rec.Code, rec.Body.String())
	}
}
