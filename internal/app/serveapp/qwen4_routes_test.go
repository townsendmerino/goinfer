package serveapp

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestQwen4Routes_refuseWhatTheReferenceRaises drives the chat-completions text and tool routes with a Qwen 4 template:
// reasoning_effort "medium" (Qwen 4 takes xhigh, high, low, off) and replayed tool-call arguments that are not a JSON
// object each answer 400 before generation, where encoding_qwen4.py raises.
func TestQwen4Routes_refuseWhatTheReferenceRaises(t *testing.T) {
	tk, err := tokenizer.Load(filepath.Join("..", "..", "..", "chat", "testdata", "qwen4_tokenizer_subset"))
	if err != nil {
		t.Fatal(err)
	}
	tm := chat.Qwen4()
	tm.PrepareTokenizer(tk)
	lm := &loadedModel{modelIdentity: modelIdentity{tmpl: tm, vocab: tk.Size(), tk: tk}}
	const tools = `"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{}}}}],`
	const badCall = `{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"city=Paris"}}]},{"role":"tool","tool_call_id":"c1","content":"ok"}`
	for _, c := range []struct {
		name, body, want string
		tools            bool
	}{
		{"effort_medium", `{"model":"m","reasoning_effort":"medium","messages":[{"role":"user","content":"hi"}]}`, "takes xhigh, high, low or off", false},
		{"effort_medium_tools", `{"model":"m",` + tools + `"reasoning_effort":"medium","messages":[{"role":"user","content":"hi"}]}`, "takes xhigh, high, low or off", true},
		{"invalid_arguments", `{"model":"m","messages":[{"role":"user","content":"q"},` + badCall + `]}`, "not valid JSON", false},
		{"invalid_arguments_tools", `{"model":"m",` + tools + `"messages":[{"role":"user","content":"q"},` + badCall + `]}`, "not valid JSON", true},
	} {
		t.Run(c.name, func(t *testing.T) {
			var req chatReq
			if err := json.Unmarshal([]byte(c.body), &req); err != nil {
				t.Fatal(err)
			}
			rec := httptest.NewRecorder()
			r := httptest.NewRequest("POST", "/v1/chat/completions", nil)
			s := &server{}
			if c.tools {
				s.serveChatToolsWith(rec, r, req, lm)
			} else {
				s.serveChatText(rec, r, req, lm)
			}
			if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), c.want) {
				t.Errorf("(%d, %s), want 400 naming %q", rec.Code, rec.Body.String(), c.want)
			}
		})
	}
	// Every other family keeps ignoring an effort it does not take.
	chatml := &loadedModel{modelIdentity: modelIdentity{tmpl: chat.ChatML()}}
	if _, err := (&server{}).resolveThinkFor(chatml, thinkRequest{ReasoningEffort: "medium"}); err != nil {
		t.Errorf("ChatML refused reasoning_effort medium: %v", err)
	}
}

// TestInkling2_xhighRequestGetsEffort099 pins a side effect of passing xhigh through resolveThink: Inkling 2 maps it to
// effort 0.99, where before the request was dropped and the prompt kept the template's default 0.9.
func TestInkling2_xhighRequestGetsEffort099(t *testing.T) {
	lm := &loadedModel{modelIdentity: modelIdentity{tmpl: chat.Inkling2()}}
	render := func(effort string) string {
		ts, err := (&server{}).resolveThinkFor(lm, thinkRequest{ReasoningEffort: effort})
		if err != nil {
			t.Fatal(err)
		}
		return lm.templateFor(ts).Render("", []chat.Turn{{Role: "user", Content: "hi"}})
	}
	if got := render("xhigh"); !strings.Contains(got, "Thinking effort level: 0.99") {
		t.Errorf("xhigh prompt does not carry effort 0.99:\n%q", got)
	}
	if got := render(""); !strings.Contains(got, "Thinking effort level: 0.9") || strings.Contains(got, "0.99") {
		t.Errorf("default prompt does not carry effort 0.9:\n%q", got)
	}
}
