package serveapp

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// responsesStoreServer is scriptedServer with a response store (so previous_response_id works) and a hook that
// records the decoded text of every prompt the engine is started with.
func responsesStoreServer(t *testing.T, reply string) (*httptest.Server, *server, *[]string) {
	t.Helper()
	tk := scriptTokenizer(t)
	ids, err := tk.Encode(reply, false)
	if err != nil {
		t.Fatal(err)
	}
	s := &server{serverStores: serverStores{responses: newResponseStore(8)}}
	lm := &loadedModel{modelIdentity: modelIdentity{tk: tk, name: "m"}, modelScriptedSeam: modelScriptedSeam{scripted: append([]int{}, ids...)}}
	lm.fakeEngine = scriptedEngine{lm}
	lm.tmpl = s.cfg.tuneTemplate(mellum21Template(t))
	var prompts []string
	lm.onScripted = func(p []int) {
		txt, _ := tk.Decode(p)
		prompts = append(prompts, txt)
	}
	s.models = map[string]*loadedModel{"m": lm}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/responses", s.handleResponses)
	ts := httptest.NewServer(mux)
	t.Cleanup(ts.Close)
	return ts, s, &prompts
}

// TestRespondTools_storesTheProseReply: a /v1/responses turn with tools declared whose reply is prose (no call) stores
// that prose as the assistant turn, the text the client received, so a previous_response_id continuation shows it.
func TestRespondTools_storesTheProseReply(t *testing.T) {
	const answer = "It returns 5."
	for _, stream := range []bool{false, true} {
		ts, s, _ := responsesStoreServer(t, "<think>\nAdd returns 5.\n</think>\n\n"+answer)
		objs := postScripted(t, ts.URL+"/v1/responses", requestFor("/v1/responses", true, stream))
		resp := objs[len(objs)-1]
		if stream {
			resp, _ = resp["response"].(map[string]any)
		}
		id, _ := resp["id"].(string)
		if !strings.Contains(outputText(resp["output"]), answer) {
			t.Fatalf("stream=%v: the response output does not carry the prose answer: %v", stream, resp["output"])
		}
		e := s.responses.Get(id)
		if e == nil {
			t.Fatalf("stream=%v: response %q was not stored", stream, id)
		}
		last := e.Messages[len(e.Messages)-1]
		if last.Role != "assistant" || last.Text() != answer {
			t.Errorf("stream=%v: stored assistant turn = role %q content %q; want the prose the client received, %q "+
				"(a previous_response_id continuation would show the model an empty reply)", stream, last.Role, last.Text(), answer)
		}
	}
}

// TestResponses_continuationAppliesOnlyItsOwnInstructions: OpenAI's previous_response_id contract. The continuation's
// own instructions apply, and the previous response's instructions are not carried over.
func TestResponses_continuationAppliesOnlyItsOwnInstructions(t *testing.T) {
	ts, _, prompts := responsesStoreServer(t, "<think>\nok\n</think>\n\nok")
	first := postScripted(t, ts.URL+"/v1/responses", map[string]any{"model": "m", "input": "hi", "instructions": "ALPHA-INSTRUCTIONS"})
	id, _ := first[0]["id"].(string)
	postScripted(t, ts.URL+"/v1/responses", map[string]any{"model": "m", "input": "again", "instructions": "BRAVO-INSTRUCTIONS", "previous_response_id": id})
	postScripted(t, ts.URL+"/v1/responses", map[string]any{"model": "m", "input": "once more", "previous_response_id": id})
	if len(*prompts) != 3 {
		t.Fatalf("recorded %d prompts, want 3", len(*prompts))
	}
	second, third := (*prompts)[1], (*prompts)[2]
	if !strings.Contains(second, "BRAVO-INSTRUCTIONS") {
		t.Errorf("the second request's instructions are missing from its prompt")
	}
	if strings.Contains(second, "ALPHA-INSTRUCTIONS") {
		t.Errorf("the first response's instructions were carried into the continuation's prompt")
	}
	if strings.Contains(third, "ALPHA-INSTRUCTIONS") {
		t.Errorf("a continuation sending no instructions was prompted with the first response's")
	}
}

// outputText joins every string value in v, for a containment check on a response object.
func outputText(v any) string {
	var b strings.Builder
	var walk func(any)
	walk = func(v any) {
		switch x := v.(type) {
		case string:
			b.WriteString(x)
			b.WriteByte(' ')
		case []any:
			for _, e := range x {
				walk(e)
			}
		case map[string]any:
			for _, e := range x {
				walk(e)
			}
		}
	}
	walk(v)
	return b.String()
}
