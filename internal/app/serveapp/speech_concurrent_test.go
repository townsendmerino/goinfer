package serveapp

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
)

// barrierSpeech is an engine whose transcriptions each wait until `width` of them are running at once, then answer with a
// text naming their clip's length: two requests can only both finish if they ran together.
type barrierSpeech struct {
	stubSpeech
	width   int
	mu      sync.Mutex
	running int
	all     chan struct{}
}

func (b *barrierSpeech) TranscribeWithContext(ctx context.Context, x []float32, o whisper.TranscribeOptions) (*whisper.LongResult, error) {
	b.mu.Lock()
	if b.running++; b.running == b.width {
		close(b.all)
	}
	b.mu.Unlock()
	select {
	case <-b.all:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	return &whisper.LongResult{Tokens: []int{len(x)}}, nil
}
func (b *barrierSpeech) Text(ids []int) string { return fmt.Sprint(ids) }

func speechReqOf(seconds int) *http.Request {
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	fw, _ := mw.CreateFormFile("file", "a.wav")
	fw.Write(wavBytes(seconds*16000, 16000))
	mw.Close()
	req := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", &body)
	req.Header.Set("Content-Type", mw.FormDataContentType())
	return req
}

// With two slots, two transcriptions run at once and each answers its own clip's text.
func TestTranscriptions_twoRunConcurrently(t *testing.T) {
	eng := &barrierSpeech{width: 2, all: make(chan struct{})}
	sm := &speechModel{name: "w", eng: eng, slots: speechSlots{n: 2}}
	s := &server{modelRegistry: modelRegistry{models: map[string]*loadedModel{}, speech: map[string]*speechModel{"w": sm}}}
	a, b := serveAsync(s, speechReqOf(1)), serveAsync(s, speechReqOf(2))
	for want, ch := range map[string]<-chan *httptest.ResponseRecorder{"[16000]": a, "[32000]": b} {
		select {
		case rec := <-ch:
			var j struct{ Text string }
			if rec.Code != 200 || json.Unmarshal(rec.Body.Bytes(), &j) != nil || j.Text != want {
				t.Errorf("%d %q, want text %s", rec.Code, rec.Body.String(), want)
			}
		case <-time.After(10 * time.Second):
			t.Fatal("two requests on two slots did not run together")
		}
	}
}

// With n slots, n run, speechMaxWaiting wait, and the next is refused with 429.
func TestTranscriptions_slotsBoundRunningAndWaiting(t *testing.T) {
	eng := newBlockSpeech()
	sm := &speechModel{name: "w", eng: eng, slots: speechSlots{n: 3}}
	s := &server{modelRegistry: modelRegistry{models: map[string]*loadedModel{}, speech: map[string]*speechModel{"w": sm}}}
	var queued []<-chan *httptest.ResponseRecorder
	for range 3 {
		queued = append(queued, serveAsync(s, speechReq(context.Background())))
	}
	for range 3 {
		select {
		case <-eng.started:
		case <-time.After(10 * time.Second):
			t.Fatal("three slots did not start three transcriptions")
		}
	}
	for range speechMaxWaiting {
		queued = append(queued, serveAsync(s, speechReq(context.Background())))
	}
	waitAdmitted(t, sm, 3+speechMaxWaiting)
	if n := eng.calls.Load(); n != 3 {
		t.Errorf("%d transcriptions running, want 3", n)
	}
	if rec := <-serveAsync(s, speechReq(context.Background())); rec.Code != http.StatusTooManyRequests {
		t.Errorf("past the bound: %d", rec.Code)
	}
	close(eng.release)
	for _, q := range queued {
		if rec := <-q; rec.Code != 200 {
			t.Errorf("queued request: %d %q", rec.Code, rec.Body.String())
		}
	}
}

// --speech-concurrent holds on the CPU and is one on a device, saying so; zero and negative values mean one.
func TestSpeechConcurrency(t *testing.T) {
	var warn bytes.Buffer
	for _, c := range []struct {
		asked    int
		onDevice bool
		want     int
		warns    bool
	}{{0, false, 1, false}, {-3, false, 1, false}, {1, true, 1, false}, {3, false, 3, false}, {3, true, 1, true}} {
		warn.Reset()
		if got := speechConcurrency(c.asked, c.onDevice, &warn); got != c.want || (warn.Len() > 0) != c.warns {
			t.Errorf("asked %d on device %v: %d (warned %q), want %d", c.asked, c.onDevice, got, warn.String(), c.want)
		}
	}
}
