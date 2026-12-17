//go:build realckpt

package serveapp

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/app/loadflags"
)

// TestTranscriptions_realStream: on whisper-small, stream=true's deltas, joined, are the done event's text and the non-stream
// response's, greedy.
//
//	go test -tags realckpt ./internal/app/serveapp/ -run TestTranscriptions_realStream -v
func TestTranscriptions_realStream(t *testing.T) {
	dir := whisperSmallDir(t)
	sm, err := loadSpeech(modelSpec{name: "w", path: dir}, config{visionDevice: "cpu", load: loadflags.Flags{Backend: "cpu"}})
	if err != nil {
		t.Fatal(err)
	}
	s := &server{modelRegistry: modelRegistry{models: map[string]*loadedModel{}, speech: map[string]*speechModel{"w": sm}}}
	wav, err := os.ReadFile("../../../testdata/speech/librispeech-1272-128104-0000.wav")
	if err != nil {
		t.Fatal(err)
	}
	var plain struct{ Text string }
	if rec := post(t, s, map[string]string{"temperature": "0"}, nil, wav); rec.Code != 200 || json.Unmarshal(rec.Body.Bytes(), &plain) != nil {
		t.Fatalf("non-stream: %d %q", rec.Code, rec.Body.String())
	}
	rec := post(t, s, map[string]string{"temperature": "0", "stream": "true"}, nil, wav)
	evs := readTranscriptSSE(t, rec.Body.String())
	var joined strings.Builder
	for _, e := range evs[:len(evs)-1] {
		joined.WriteString(e.Delta)
	}
	if done := evs[len(evs)-1]; len(evs) < 2 || done.Type != "transcript.text.done" || done.Text != plain.Text || joined.String() != plain.Text {
		t.Errorf("stream %q, non-stream %q", rec.Body.String(), plain.Text)
	}
	t.Logf("%d events: %q", len(evs), plain.Text)
}
