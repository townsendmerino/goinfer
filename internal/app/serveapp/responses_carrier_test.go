package serveapp

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// TestResponses_carrierOnlyItemWhenNoReasoning: with include ["reasoning.encrypted_content"] and a reply with no
// reasoning, the non-streamed /v1/responses reply leads with a carrier-only reasoning item holding a v2 blob of the
// reply's ids. A streamed text turn has none: its message opens at the first token, before the ids are complete, and
// the carrier is only ever first (docs/server.md, "Carried token ids").
func TestResponses_carrierOnlyItemWhenNoReasoning(t *testing.T) {
	tk := scriptTokenizer(t)
	ids, err := tk.Encode("It returns 5.", false)
	if err != nil {
		t.Fatal(err)
	}
	s := &server{carriedIDState: carriedIDState{idsKey: newIDsKey([]byte("0123456789abcdef0123456789abcdef"))}}
	lm := &loadedModel{modelIdentity: modelIdentity{tk: tk, name: "m"}, modelScriptedSeam: modelScriptedSeam{scripted: ids}}
	lm.fakeEngine = scriptedEngine{lm}
	lm.tmpl = s.cfg.tuneTemplate(mellum21Template(t))
	s.models = map[string]*loadedModel{"m": lm}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/responses", s.handleResponses)
	ts := httptest.NewServer(mux)
	t.Cleanup(ts.Close)

	firstType := func(resp map[string]any) (string, string) {
		out, _ := resp["output"].([]any)
		if len(out) == 0 {
			return "", ""
		}
		it, _ := out[0].(map[string]any)
		typ, _ := it["type"].(string)
		enc, _ := it["encrypted_content"].(string)
		return typ, enc
	}
	for _, stream := range []bool{false, true} {
		body := map[string]any{"model": "m", "input": "What is Add(2,3)?", "stream": stream,
			"reasoning": map[string]any{"effort": "none"}, "include": []string{"reasoning.encrypted_content"}}
		objs := postScripted(t, ts.URL+"/v1/responses", body)
		resp := objs[len(objs)-1]
		if stream {
			for _, o := range objs {
				if o["type"] == "response.completed" {
					resp, _ = o["response"].(map[string]any)
				}
			}
		}
		typ, enc := firstType(resp)
		if stream {
			if typ != "message" {
				t.Errorf("stream=true: output[0] is %q; the documented streamed form has no carrier and leads with the message", typ)
			}
			continue
		}
		if typ != "reasoning" || !strings.HasPrefix(enc, reasoningBlobV2Prefix) {
			t.Errorf("stream=false: output[0] is %q (encrypted_content %.30q); want the carrier-only reasoning item with a v2 blob", typ, enc)
		}
	}
}
