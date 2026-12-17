package serveapp

import (
	"bufio"
	"context"
	"encoding/json"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
)

type transcriptEvent struct {
	Type, Delta, Text string
}

// readTranscriptSSE parses a recorded text/event-stream body into its data events, failing on a line that is neither data nor blank.
func readTranscriptSSE(t *testing.T, body string) []transcriptEvent {
	t.Helper()
	var out []transcriptEvent
	sc := bufio.NewScanner(strings.NewReader(body))
	for sc.Scan() {
		line := sc.Text()
		if line == "" {
			continue
		}
		data, ok := strings.CutPrefix(line, "data: ")
		if !ok {
			t.Fatalf("not a data line: %q", line)
		}
		var e transcriptEvent
		if err := json.Unmarshal([]byte(data), &e); err != nil {
			t.Fatalf("data %q: %v", data, err)
		}
		out = append(out, e)
	}
	return out
}

// stream=true answers OpenAI's event stream: one transcript.text.delta per decoded segment as it is decoded, then one
// transcript.text.done whose text is the deltas joined and the non-stream response's text, for json and text alike.
func TestTranscriptions_stream(t *testing.T) {
	s, st := speechServer(t)
	wav := wavBytes(16000, 16000)
	rec := post(t, s, map[string]string{}, nil, wav)
	var plain struct{ Text string }
	if err := json.Unmarshal(rec.Body.Bytes(), &plain); err != nil {
		t.Fatal(err)
	}
	for _, f := range []string{"json", "text", ""} {
		rec := post(t, s, map[string]string{"stream": "true", "response_format": f}, nil, wav)
		if rec.Code != 200 || rec.Header().Get("Content-Type") != "text/event-stream" {
			t.Fatalf("%q: %d %q %q", f, rec.Code, rec.Header().Get("Content-Type"), rec.Body.String())
		}
		evs := readTranscriptSSE(t, rec.Body.String())
		if len(evs) != len(st.segs)+1 {
			t.Fatalf("%q: %d events, want %d deltas and a done: %q", f, len(evs), len(st.segs), rec.Body.String())
		}
		var joined strings.Builder
		for _, e := range evs[:len(evs)-1] {
			if e.Type != "transcript.text.delta" || e.Delta == "" {
				t.Errorf("%q: delta event %+v", f, e)
			}
			joined.WriteString(e.Delta)
		}
		done := evs[len(evs)-1]
		if done.Type != "transcript.text.done" || done.Text != joined.String() || done.Text != plain.Text {
			t.Errorf("%q: done %+v, deltas joined %q, non-stream text %q", f, done, joined.String(), plain.Text)
		}
	}
	if rec := post(t, s, map[string]string{"stream": "false"}, nil, wav); rec.Code != 200 || !strings.HasPrefix(rec.Header().Get("Content-Type"), "application/json") {
		t.Errorf("stream=false: %d %q", rec.Code, rec.Header().Get("Content-Type"))
	}
}

// OpenAI documents no stream on the translations route: it is refused there.
func TestTranslations_streamRefused(t *testing.T) {
	s, _ := speechServer(t)
	if rec := postTranslation(t, s, map[string]string{"stream": "true"}, wavBytes(16000, 16000)); rec.Code != 400 || !strings.Contains(rec.Body.String(), "stream") {
		t.Errorf("stream on translations: %d %q", rec.Code, rec.Body.String())
	}
}

// trickleSpeech delivers one segment, then waits for its context to end, as a long clip does between windows.
type trickleSpeech struct {
	stubSpeech
	stopped atomic.Bool
	sent    chan struct{}
}

func (e *trickleSpeech) TranscribeWithContext(ctx context.Context, x []float32, o whisper.TranscribeOptions) (*whisper.LongResult, error) {
	o.OnSegments([]whisper.Segment{{Tokens: []int{1}}})
	close(e.sent)
	<-ctx.Done()
	e.stopped.Store(true)
	return nil, ctx.Err()
}

// A streaming client that leaves stops the decode: its context reaches the engine, which returns, and the handler with it.
func TestTranscriptions_streamClientLeavesStopsDecoding(t *testing.T) {
	eng := &trickleSpeech{sent: make(chan struct{})}
	sm := &speechModel{name: "w", eng: eng}
	s := &server{modelRegistry: modelRegistry{models: map[string]*loadedModel{}, speech: map[string]*speechModel{"w": sm}}}
	ctx, cancel := context.WithCancel(context.Background())
	done := serveAsync(s, speechStreamReq(ctx))
	select {
	case <-eng.sent:
	case <-time.After(10 * time.Second):
		t.Fatal("the engine never started")
	}
	cancel()
	select {
	case rec := <-done:
		if !eng.stopped.Load() {
			t.Error("the handler returned before the engine stopped")
		}
		if evs := readTranscriptSSE(t, rec.Body.String()); len(evs) < 1 || evs[0].Type != "transcript.text.delta" {
			t.Errorf("events before the client left: %q", rec.Body.String())
		}
	case <-time.After(10 * time.Second):
		t.Fatal("the handler did not return after the client left")
	}
	if sm.slots.admitted() != 0 {
		t.Errorf("%d requests still admitted", sm.slots.admitted())
	}
}

// A delta never carries text the final response trims or rewrites: trailing space, and the replacement character of a
// character whose bytes end in the next segment, wait for the next delta.
func TestTranscriptStream_holdsBackTrailingSpaceAndSplitCharacters(t *testing.T) {
	texts := map[int]string{1: " caf\uFFFD", 2: " café ", 3: " café au lait"}
	rec := httptest.NewRecorder()
	ts := &transcriptStream{w: rec, ss: newSSEWriter(rec, rec), text: func(ids []int) string { return texts[len(ids)] }}
	for i := range 3 {
		ts.segments([]whisper.Segment{{Tokens: []int{i}}})
	}
	ts.done("café au lait")
	var deltas []string
	for _, e := range readTranscriptSSE(t, rec.Body.String()) {
		if e.Type == "transcript.text.delta" {
			deltas = append(deltas, e.Delta)
		}
	}
	if strings.Join(deltas, "|") != "caf|é| au lait" {
		t.Errorf("deltas %q", deltas)
	}
}
