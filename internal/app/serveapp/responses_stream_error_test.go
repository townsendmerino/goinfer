package serveapp

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/engine"
)

// failingEngine streams ids, then reports a generation error, as a real engine does when a generation fails midway.
type failingEngine struct{ ids []int }

func (e failingEngine) Start(context.Context, engine.Request) *engine.Stream {
	ch := make(chan int, len(e.ids))
	for _, id := range e.ids {
		ch <- id
	}
	close(ch)
	rep := &engine.Report{Err: errors.New("device lost")}
	return engine.NewStream(ch, func() *engine.Report { return rep }, nil)
}

// TestResponses_streamFailureIsAResponsesErrorEvent: a generation that fails mid-stream on /v1/responses is reported as
// a Responses `error` event (`event: error`, a payload with "type":"error"), with tools declared or not, never as the
// Chat Completions error frame, which a client reading the Responses stream by event type does not recognise.
func TestResponses_streamFailureIsAResponsesErrorEvent(t *testing.T) {
	tk := scriptTokenizer(t)
	ids, err := tk.Encode("It returns", false)
	if err != nil {
		t.Fatal(err)
	}
	s := &server{}
	lm := &loadedModel{modelIdentity: modelIdentity{tk: tk, name: "m"}}
	lm.fakeEngine = failingEngine{ids}
	lm.tmpl = s.cfg.tuneTemplate(mellum21Template(t))
	s.models = map[string]*loadedModel{"m": lm}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/responses", s.handleResponses)
	ts := httptest.NewServer(mux)
	t.Cleanup(ts.Close)
	for _, tools := range []bool{false, true} {
		body := requestFor("/v1/responses", tools, true)
		body["reasoning"] = map[string]any{"effort": "none"}
		b, _ := json.Marshal(body)
		resp, err := http.Post(ts.URL+"/v1/responses", "application/json", strings.NewReader(string(b)))
		if err != nil {
			t.Fatal(err)
		}
		raw, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("tools=%v: status %d: %s", tools, resp.StatusCode, raw)
		}
		out := string(raw)
		if !strings.Contains(out, "event: error\ndata: {") || !strings.Contains(out, `"type":"error"`) || !strings.Contains(out, "device lost") {
			t.Errorf("tools=%v: the mid-stream failure is not a Responses error event; stream tail:\n%s", tools, out[max(0, len(out)-300):])
		}
	}
}
