package serveapp

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/app/serveapp/stores"
)

// chatWireServer is scriptedServer with a generation registry, and optionally an admin cancel of every running
// generation at the moment the engine starts (the cancel-by-id path an operator uses).
func chatWireServer(t *testing.T, reply string, cancelAtStart bool) *httptest.Server {
	t.Helper()
	tk := scriptTokenizer(t)
	ids, err := tk.Encode(reply, false)
	if err != nil {
		t.Fatal(err)
	}
	s := &server{serverStores: serverStores{gens: stores.NewGenerationRegistry()}}
	lm := &loadedModel{modelIdentity: modelIdentity{tk: tk, name: "m"}, modelScriptedSeam: modelScriptedSeam{scripted: append([]int{}, ids...)}}
	lm.fakeEngine = scriptedEngine{lm}
	lm.tmpl = s.cfg.tuneTemplate(mellum21Template(t))
	if cancelAtStart {
		lm.onScripted = func([]int) { s.gens.CancelAll("operator") }
	}
	s.models = map[string]*loadedModel{"m": lm}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", s.handleChat)
	ts := httptest.NewServer(mux)
	t.Cleanup(ts.Close)
	return ts
}

func postStatus(t *testing.T, url string, body map[string]any) (int, string) {
	t.Helper()
	b, _ := json.Marshal(body)
	resp, err := http.Post(url, "application/json", strings.NewReader(string(b)))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, string(raw)
}

// TestChatTools_logprobsAsOnTheTextRoute: logprobs:true puts a "logprobs" field on the choice and is refused with
// stream:true, with tools declared or not.
func TestChatTools_logprobsAsOnTheTextRoute(t *testing.T) {
	ts := chatWireServer(t, "<think>\nok\n</think>\n\nIt returns 5.", false)
	for _, tools := range []bool{false, true} {
		body := requestFor("/v1/chat/completions", tools, false)
		body["logprobs"] = true
		objs := postScripted(t, ts.URL+"/v1/chat/completions", body)
		ch := objs[0]["choices"].([]any)[0].(map[string]any)
		if _, ok := ch["logprobs"]; !ok {
			t.Errorf("tools=%v: logprobs:true was accepted but the choice carries no logprobs field", tools)
		}
		body["stream"] = true
		if code, _ := postStatus(t, ts.URL+"/v1/chat/completions", body); code != http.StatusBadRequest {
			t.Errorf("tools=%v: logprobs:true with stream:true answered %d; the text route refuses it with 400", tools, code)
		}
	}
}

// TestChatTools_cancelledStreamEndsWithAFinishReason: an admin-cancelled streamed chat turn ends with exactly one
// choice carrying a finish_reason, with tools declared or not.
func TestChatTools_cancelledStreamEndsWithAFinishReason(t *testing.T) {
	ts := chatWireServer(t, "<think>\nok\n</think>\n\nIt returns 5.", true)
	for _, tools := range []bool{false, true} {
		objs := postScripted(t, ts.URL+"/v1/chat/completions", requestFor("/v1/chat/completions", tools, true))
		var finishes []string
		cancelled := false
		for _, o := range objs {
			if _, ok := o["goinfer_cancelled"]; ok {
				cancelled = true
			}
			chs, _ := o["choices"].([]any)
			for _, c := range chs {
				if f, ok := c.(map[string]any)["finish_reason"].(string); ok {
					finishes = append(finishes, f)
				}
			}
		}
		if !cancelled {
			t.Fatalf("tools=%v: the cancel did not land (no goinfer_cancelled event); the repro is not exercising the path", tools)
		}
		// The scripted seam keeps no engine report, so drive leaves the finish as streamTokens set it ("length")
		// rather than "cancelled"; a real engine's report turns it into "cancelled". Either way exactly one is due.
		if len(finishes) != 1 {
			t.Errorf("tools=%v: finish_reason values on the stream = %q; want exactly one", tools, finishes)
		}
	}
}

// TestChat_stopOfWrongShapeIs400: OpenAI's stop is a string or an array of strings. Any other shape (a number, an
// object, an array holding a non-string or a null) is refused with 400, not run without the stop the client asked for.
func TestChat_stopOfWrongShapeIs400(t *testing.T) {
	ts := chatWireServer(t, "<think>\nok\n</think>\n\nIt returns 5.", false)
	for _, stop := range []any{42, map[string]any{"x": "returns"}, []any{"returns", 5}, []any{nil}, []any{"returns", nil}} {
		body := requestFor("/v1/chat/completions", false, false)
		body["stop"] = stop
		code, raw := postStatus(t, ts.URL+"/v1/chat/completions", body)
		if code != http.StatusBadRequest {
			t.Errorf("stop=%v: status %d, want 400 naming the field; body %.200s", stop, code, raw)
		}
	}
}
