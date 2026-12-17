package servecheck

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// A checker that cannot go red is not a checker. These drive the client against servers that are deliberately wrong in
// one specific way each, and assert it NOTICES, the same break-it-first discipline this project applies to its own lints
// and gates. They need no model, so they run in CI, where the routes a harness uses otherwise have little cover.

func newFake(t *testing.T, h http.HandlerFunc) *Client {
	t.Helper()
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	return &Client{BaseURL: srv.URL}
}

func sseFrames(w http.ResponseWriter, frames ...string) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.WriteHeader(http.StatusOK)
	f, _ := w.(http.Flusher)
	for _, fr := range frames {
		fmt.Fprintf(w, "data: %s\n\n", fr)
		if f != nil {
			f.Flush()
		}
	}
}

func delta(s string) string {
	b, _ := json.Marshal(map[string]any{"choices": []map[string]any{{"delta": map[string]string{"content": s}}}})
	return string(b)
}

// A stream that never sends a usage block must FAIL: several harnesses require usage for
// accounting, and a stream can omit it silently.
func TestChat_missingUsageFails(t *testing.T) {
	c := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		sseFrames(w, delta("hi"), delta(" there"), "[DONE]")
	})
	res := c.Chat(context.Background(), "m", "hi", 8, "chat")
	if res.OK {
		t.Error("a stream with no usage block must fail")
	}
	if !strings.Contains(res.Detail, "NO usage") {
		t.Errorf("the reason must name the missing usage, got %q", res.Detail)
	}
}

func TestChat_okWithUsage(t *testing.T) {
	c := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		u, _ := json.Marshal(map[string]any{"usage": map[string]int{"completion_tokens": 2}})
		sseFrames(w, delta("hi"), delta(" there"), string(u), "[DONE]")
	})
	res := c.Chat(context.Background(), "m", "hi", 8, "chat")
	if !res.OK {
		t.Errorf("a well-formed stream must pass, got %q", res.Detail)
	}
	if !strings.Contains(res.Detail, "TTFT") {
		t.Errorf("the row must carry a number, got %q", res.Detail)
	}
}

// A reasoning model spends a small max_tokens on its thinking, so a stream of reasoning deltas only is a working stream: the
// long-prompt row asks for 8 tokens, and counting content alone read every thinking model as "no tokens". Both spellings serve
// emits are counted, and the row says the tokens were reasoning.
func TestChat_reasoningOnlyStreamPasses(t *testing.T) {
	for _, field := range []string{"reasoning_content", "reasoning"} {
		c := newFake(t, func(w http.ResponseWriter, r *http.Request) {
			think := func(s string) string {
				b, _ := json.Marshal(map[string]any{"choices": []map[string]any{{"delta": map[string]string{field: s}}}})
				return string(b)
			}
			u, _ := json.Marshal(map[string]any{"usage": map[string]int{"completion_tokens": 3}})
			sseFrames(w, think("Let"), think(" me"), think(" think"), string(u), "[DONE]")
		})
		res := c.Chat(context.Background(), "m", "hi", 8, "long prompt")
		if !res.OK {
			t.Errorf("%s: a stream of reasoning tokens with usage must pass, got %q", field, res.Detail)
		}
		if !strings.Contains(res.Detail, "TTFT") || !strings.Contains(res.Detail, "reasoning") {
			t.Errorf("%s: the row must carry TTFT and say the tokens were reasoning, got %q", field, res.Detail)
		}
	}
}

// A stream with neither content nor reasoning still fails.
func TestChat_emptyStreamFails(t *testing.T) {
	c := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		u, _ := json.Marshal(map[string]any{"usage": map[string]int{"completion_tokens": 0}})
		sseFrames(w, string(u), "[DONE]")
	})
	if res := c.Chat(context.Background(), "m", "hi", 8, "chat"); res.OK || !strings.Contains(res.Detail, "no tokens") {
		t.Errorf("a stream with no tokens must fail and say so, got OK=%v %q", res.OK, res.Detail)
	}
}

// count_tokens disagreeing with billed usage must FAIL: a harness budgets its context with
// the first number and is charged the second.
func TestCountTokens_mismatchFails(t *testing.T) {
	c := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if strings.HasSuffix(r.URL.Path, "/count_tokens") {
			_, _ = w.Write([]byte(`{"input_tokens": 17}`))
			return
		}
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"x"}}],"usage":{"prompt_tokens":23}}`))
	})
	res := c.CountTokens(context.Background(), "m")
	if res.OK {
		t.Error("a count_tokens/usage mismatch must fail")
	}
	for _, want := range []string{"17", "23"} {
		if !strings.Contains(res.Detail, want) {
			t.Errorf("the reason must name BOTH numbers, got %q", res.Detail)
		}
	}
}

func TestCountTokens_matchPasses(t *testing.T) {
	c := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if strings.HasSuffix(r.URL.Path, "/count_tokens") {
			_, _ = w.Write([]byte(`{"input_tokens": 23}`))
			return
		}
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"x"}}],"usage":{"prompt_tokens":23}}`))
	})
	if res := c.CountTokens(context.Background(), "m"); !res.OK {
		t.Errorf("matching counts must pass, got %q", res.Detail)
	}
}

// A leaked stop string must FAIL — the harness-visible symptom is corrupted text, not an error.
func TestStop_leakFails(t *testing.T) {
	c := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"1, 2, 3, 4, 5"},"finish_reason":"stop"}]}`))
	})
	res := c.Stop(context.Background(), "m")
	if res.OK {
		t.Error("a leaked stop string must fail")
	}
	if !strings.Contains(res.Detail, "leaked") {
		t.Errorf("the reason must say what happened, got %q", res.Detail)
	}
}

// Structured output that does not parse as the requested schema must FAIL — this is the
// README's headline promise, and M-27's shape (a top-level integer) is the one that broke.
func TestStructured_nonConformingFails(t *testing.T) {
	c := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"the answer is 366"}}]}`))
	})
	res := c.Structured(context.Background(), "m")
	if res.OK {
		t.Error("prose where an integer was demanded must fail")
	}
}

func TestStructured_conformingPasses(t *testing.T) {
	c := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"366"}}]}`))
	})
	if res := c.Structured(context.Background(), "m"); !res.OK {
		t.Errorf("a conforming integer must pass, got %q", res.Detail)
	}
}

// TestStructured_truncatedDigitFails pins V-17: the prompt asks for "366" specifically because that is M-27's shape
// (StopWhenComplete stopping at the first complete document and returning a single truncated digit). A check that only
// confirmed the output parsed as SOME json.Number would report OK on a truncated "3", which parses as cleanly as "366".
func TestStructured_truncatedDigitFails(t *testing.T) {
	c := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"3"}}]}`)) // M-27's truncation shape
	})
	res := c.Structured(context.Background(), "m")
	if res.OK {
		t.Error("a truncated single digit (M-27's exact shape) passed the structured-output check (V-17)")
	}
	if !strings.Contains(res.Detail, "366") {
		t.Errorf("the reason must name the expected value, got %q", res.Detail)
	}
}

// An HTTP error must be reported with its body, not swallowed into a bare "failed".
func TestErrorsCarryTheServersReason(t *testing.T) {
	c := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"unsupported response_format type"}}`))
	})
	res := c.Structured(context.Background(), "m")
	if res.OK || !strings.Contains(res.Detail, "unsupported response_format") {
		t.Errorf("the server's own reason must survive into the row, got %q", res.Detail)
	}
}

// No models is a fact to report, not a crash.
func TestModels_emptyIsReportedNotFailed(t *testing.T) {
	c := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"object":"list","data":[]}`))
	})
	res, ids := c.Models(context.Background())
	if !res.OK || len(ids) != 0 {
		t.Errorf("an empty model list is a valid server state, got ok=%v detail=%q", res.OK, res.Detail)
	}
}

// A checker that cannot go red is not a checker (see the header). These drive Tools against
// servers that are wrong in one specific way each — the ways that actually break a harness on
// turn two rather than turn one.

// toolServer answers turn one with a tool call built from `call`, and turn two with plain text.
// nil `call` means "answer without calling the tool".
func toolServer(t *testing.T, call map[string]any) *Client {
	t.Helper()
	return newFake(t, func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []map[string]any `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		turnTwo := false
		for _, m := range req.Messages {
			if m["role"] == "tool" {
				turnTwo = true
			}
		}
		msg := map[string]any{"content": "It is raining in Paris, 14C."}
		if !turnTwo {
			if call == nil {
				msg = map[string]any{"content": "I do not know.", "role": "assistant"}
				_ = json.NewEncoder(w).Encode(map[string]any{
					"choices": []map[string]any{{"message": msg, "finish_reason": "stop"}}})
				return
			}
			msg = map[string]any{"content": nil, "tool_calls": []any{call}}
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"choices": []map[string]any{{"message": msg}}})
	})
}

func goodCall() map[string]any {
	return map[string]any{"id": "call_1", "type": "function",
		"function": map[string]any{"name": "get_weather", "arguments": `{"city":"Paris"}`}}
}

func TestTools_roundTripOK(t *testing.T) {
	res := toolServer(t, goodCall()).Tools(context.Background(), "m")
	if !res.OK {
		t.Fatalf("a correct two-turn tool round-trip must pass: %+v", res)
	}
	if !strings.Contains(res.Detail, "2 turns") {
		t.Errorf("detail should say the round-trip completed, got %q", res.Detail)
	}
}

// The id is what pairs a result with its call. Without it a harness has nothing to send back,
// and the turn-one response still looks well-formed.
func TestTools_missingIDFails(t *testing.T) {
	call := goodCall()
	delete(call, "id")
	res := toolServer(t, call).Tools(context.Background(), "m")
	if res.OK || res.Skip {
		t.Fatalf("a tool_call with no id must FAIL, got %+v", res)
	}
	if !strings.Contains(res.Detail, "id") {
		t.Errorf("the reason must name the missing id, got %q", res.Detail)
	}
}

// OpenAI's arguments field is a JSON *string*. A server that emits an object there breaks every
// client that unmarshals the field, and the response is otherwise perfectly shaped.
func TestTools_argumentsAsObjectFails(t *testing.T) {
	call := goodCall()
	call["function"] = map[string]any{"name": "get_weather", "arguments": map[string]any{"city": "Paris"}}
	res := toolServer(t, call).Tools(context.Background(), "m")
	if res.OK || res.Skip {
		t.Fatalf("arguments as an object must FAIL, got %+v", res)
	}
}

// The half that fails separately: turn one is fine and the server then rejects the tool result.
// This is the failure a harness sees as a conversation that dies after the first tool.
func TestTools_rejectedToolResultFails(t *testing.T) {
	c := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []map[string]any `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		for _, m := range req.Messages {
			if m["role"] == "tool" {
				w.WriteHeader(http.StatusBadRequest)
				_, _ = w.Write([]byte(`{"error":{"message":"unsupported role: tool"}}`))
				return
			}
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"choices": []map[string]any{
			{"message": map[string]any{"content": nil, "tool_calls": []any{goodCall()}}}}})
	})
	res := c.Tools(context.Background(), "m")
	if res.OK || res.Skip {
		t.Fatalf("a server that rejects the tool result must FAIL, got %+v", res)
	}
	if !strings.Contains(res.Detail, "tool result rejected") {
		t.Errorf("the reason must say the tool RESULT was rejected, got %q", res.Detail)
	}
}

// A model that answers without calling the tool is a fact about the checkpoint, not a broken
// route. Reporting it red trains an operator to ignore the row.
func TestTools_noCallIsSkipNotFail(t *testing.T) {
	res := toolServer(t, nil).Tools(context.Background(), "m")
	if res.OK {
		t.Fatal("a turn with no tool call must not report OK")
	}
	if !res.Skip {
		t.Fatalf("a model declining to call the tool must SKIP, not fail: %+v", res)
	}
}

// A server with no vision tower loaded 400s every image request the same way regardless of
// model (vision_serve.go's serveVisionChatWith) — that is a fact about how `serve` was started,
// not a broken route, so it must SKIP rather than FAIL (same rule as TestTools_noCallIsSkipNotFail).
func TestVision_noVisionTowerIsSkipNotFail(t *testing.T) {
	c := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte("this model has no vision tower (start with --vision <dir> to enable image input)"))
	})
	res := c.Vision(context.Background(), "m")
	if res.OK {
		t.Fatal("a 400 for 'no vision tower' must not report OK")
	}
	if !res.Skip {
		t.Fatalf("no vision tower loaded must SKIP, not fail: %+v", res)
	}
}

// A loaded vision tower that correctly names the fixed test image's color must pass.
func TestVision_correctAnswerPasses(t *testing.T) {
	c := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []struct {
				Content []struct {
					Type     string                `json:"type"`
					ImageURL *struct{ URL string } `json:"image_url"`
				} `json:"content"`
			} `json:"messages"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		if len(req.Messages) != 1 || len(req.Messages[0].Content) != 2 ||
			req.Messages[0].Content[1].ImageURL == nil ||
			!strings.HasPrefix(req.Messages[0].Content[1].ImageURL.URL, "data:image/png;base64,") {
			t.Errorf("request did not carry a data: PNG image_url part: %+v", req)
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"choices": []map[string]any{
			{"message": map[string]any{"content": "Red."}}}})
	})
	res := c.Vision(context.Background(), "m")
	if !res.OK {
		t.Fatalf("a correct color answer must pass: %+v", res)
	}
}

// A wrong answer from a model that DOES have a vision tower (the request succeeded) must FAIL,
// not SKIP — SKIP is reserved for "no tower loaded," not for a checkpoint that sees the image
// and gets the question wrong.
func TestVision_wrongAnswerFails(t *testing.T) {
	c := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{"choices": []map[string]any{
			{"message": map[string]any{"content": "Blue."}}}})
	})
	res := c.Vision(context.Background(), "m")
	if res.OK || res.Skip {
		t.Fatalf("a wrong color answer must FAIL (not SKIP), got %+v", res)
	}
}

// R11 (docs/measurements/cold-user-2026-09-06-nobara-pc.md): Tools' minimal one-function schema
// cannot expose "does this model still call the right tool once the schema looks like a real
// agent's" — a real harness (opencode) broke on exactly that with a server Tools itself passes.
// ToolsHarness's fake server is schema-agnostic (toolServer only inspects turn number), so these
// two mirror TestTools_roundTripOK / TestTools_noCallIsSkipNotFail exactly: same server
// behaviors, the row under test is the only thing that differs.
func TestToolsHarness_roundTripOK(t *testing.T) {
	res := toolServer(t, goodCall()).ToolsHarness(context.Background(), "m")
	if !res.OK {
		t.Fatalf("a correct two-turn tool round-trip under the harness-scale schema must pass: %+v", res)
	}
	if !strings.Contains(res.Detail, "among") {
		t.Errorf("detail should say how many tools it competed with, got %q", res.Detail)
	}
	if !strings.Contains(res.Detail, "short request that names the tool") {
		t.Errorf("detail must say the request was short and named the tool, so an ok is not read as an agent's, got %q", res.Detail)
	}
}

// The gate's central claim: a model that cannot find the tool under a dozen-tool schema is
// reported as a SKIP naming that fact, not a failure that would train an operator to ignore the
// row — same rule Tools already applies to its minimal schema, extended to this one.
func TestToolsHarness_noCallIsSkipWithReason(t *testing.T) {
	res := toolServer(t, nil).ToolsHarness(context.Background(), "m")
	if res.OK {
		t.Fatal("a turn with no tool call must not report OK")
	}
	if !res.Skip {
		t.Fatalf("a model declining to call the tool under a harness-scale schema must SKIP, not fail: %+v", res)
	}
	if !strings.Contains(res.Detail, "harness-scale") || !strings.Contains(res.Detail, "-tool) schema") {
		t.Errorf("the skip reason must name the harness-scale schema explicitly, got %q", res.Detail)
	}
}

// messagesToolServer answers /v1/messages with the given content blocks and stop reason, after recording the request's
// tools so a test can check their shape. Any other path is a 404, so a row that posts to the wrong route fails.
func messagesToolServer(t *testing.T, content []map[string]any, stop string, tools *[]map[string]any) *Client {
	t.Helper()
	return newFake(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/messages" {
			http.NotFound(w, r)
			return
		}
		var req struct {
			Tools []map[string]any `json:"tools"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		if tools != nil {
			*tools = req.Tools
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"type": "message", "role": "assistant", "content": content, "stop_reason": stop})
	})
}

func goodToolUse() map[string]any {
	return map[string]any{"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": map[string]any{"city": "Paris"}}
}

// TestToolsHarnessMessages_okAndTheToolsAreMessagesShaped: a tool_use block for get_weather with an id, an object input
// and stop_reason "tool_use" passes, after a text block as a model that thinks aloud sends. The request carried the dozen
// harness-scale tools in the Messages shape (input_schema at the top level, no "function" wrapper): sent in the OpenAI
// shape the row would be testing a request no Messages client makes.
func TestToolsHarnessMessages_okAndTheToolsAreMessagesShaped(t *testing.T) {
	var tools []map[string]any
	content := []map[string]any{{"type": "text", "text": "I will check."}, goodToolUse()}
	res := messagesToolServer(t, content, "tool_use", &tools).ToolsHarnessMessages(context.Background(), "m")
	if !res.OK || res.Skip {
		t.Fatalf("a usable tool_use block must pass: %+v", res)
	}
	if want := len(harnessScaleTools()); len(tools) != want || !strings.Contains(res.Detail, fmt.Sprintf("among %d tools", want)) {
		t.Errorf("sent %d tools, detail %q; want the %d harness-scale tools", len(tools), res.Detail, want)
	}
	if !strings.Contains(res.Detail, "short request that names the tool") {
		t.Errorf("detail must say the request was short and named the tool, got %q", res.Detail)
	}
	sawWeather := false
	for _, tl := range tools {
		schema, ok := tl["input_schema"].(map[string]any)
		if _, wrapped := tl["function"]; wrapped || !ok || schema["type"] != "object" || tl["name"] == nil {
			t.Fatalf("tool %v is not in the Messages shape (name, description, input_schema)", tl)
		}
		sawWeather = sawWeather || tl["name"] == "get_weather"
	}
	if !sawWeather {
		t.Error("get_weather is not among the tools sent")
	}
}

// A reply with no tool_use block is the model declining, a SKIP that names the route and the schema's size.
func TestToolsHarnessMessages_noCallIsSkipWithReason(t *testing.T) {
	content := []map[string]any{{"type": "text", "text": "I do not know."}}
	res := messagesToolServer(t, content, "end_turn", nil).ToolsHarnessMessages(context.Background(), "m")
	if res.OK || !res.Skip {
		t.Fatalf("no tool_use block must SKIP, not pass or fail: %+v", res)
	}
	for _, want := range []string{"/v1/messages", "-tool) schema", `stop_reason="end_turn"`} {
		if !strings.Contains(res.Detail, want) {
			t.Errorf("skip reason %q does not carry %q", res.Detail, want)
		}
	}
}

// Each way a tool_use block can be unusable to a Messages client is a FAIL with its own reason, and so is a server
// that refuses the request (its own message carried through) or answers on no such route.
func TestToolsHarnessMessages_unusableBlocksFail(t *testing.T) {
	with := func(k string, v any) []map[string]any {
		b := goodToolUse()
		if v == nil {
			delete(b, k)
		} else {
			b[k] = v
		}
		return []map[string]any{b}
	}
	for _, c := range []struct {
		name    string
		content []map[string]any
		stop    string
		want    string
	}{
		{"no id", with("id", nil), "tool_use", "no id"},
		{"another tool", with("name", "run_shell"), "tool_use", `called "run_shell"`},
		{"input as a JSON string", with("input", `{"city":"Paris"}`), "tool_use", "not a JSON object"},
		{"input missing", with("input", nil), "tool_use", "not a JSON object"},
		{"stop_reason end_turn", []map[string]any{goodToolUse()}, "end_turn", `stop_reason "end_turn"`},
	} {
		res := messagesToolServer(t, c.content, c.stop, nil).ToolsHarnessMessages(context.Background(), "m")
		if res.OK || res.Skip || !strings.Contains(res.Detail, c.want) {
			t.Errorf("%s: %+v; want a FAIL whose reason contains %q", c.name, res, c.want)
		}
	}
	refused := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"type":"error","error":{"type":"invalid_request_error","message":"tools: unsupported shape"}}`))
	})
	if res := refused.ToolsHarnessMessages(context.Background(), "m"); res.OK || res.Skip || !strings.Contains(res.Detail, "unsupported shape") {
		t.Errorf("a refused request: %+v; want a FAIL carrying the server's reason", res)
	}
	// toolServer speaks only the OpenAI shape: its reply has no content blocks, which is a broken route and not a model declining.
	if res := toolServer(t, goodCall()).ToolsHarnessMessages(context.Background(), "m"); res.OK || res.Skip || !strings.Contains(res.Detail, "not a Messages reply") {
		t.Errorf("an OpenAI-shaped reply on the Messages row: %+v; want a FAIL", res)
	}
}

// TestSharedPreamble is KV4's §5.16 serve check row: the second of two conversations sharing a preamble passes only when it reports
// shared tokens, so a reuse of the first's slot in place fails; a server that cannot share skips; one turned off by its operator fails;
// and a /v1/models failure fails rather than skips.
func TestSharedPreamble(t *testing.T) {
	type reuse = map[string]int
	for _, tc := range []struct {
		name         string
		models       int // /v1/models' status; 0: 200 with the row below
		id, path, kv string
		reused       int
		src          reuse
		wantOK, skip bool
	}{
		{name: "shared", id: "m", path: "cuda-resident (int4)", kv: "on", reused: 960, src: reuse{"shared_tokens": 960}, wantOK: true},
		{name: "the first's slot taken in place", id: "m", path: "cuda-resident (int4)", kv: "on", reused: 980, src: reuse{"own_tokens": 980}},
		{name: "a small share", id: "m", path: "cuda-resident (int4)", kv: "on", reused: 64, src: reuse{"shared_tokens": 64}},
		{name: "re-prefilled, sharing off", id: "m", path: "cuda-resident (int4)", kv: "off: --kv-share off"},
		{name: "one slot", id: "m", path: "cuda-resident (int4)", kv: "none: one KV slot", skip: true},
		{name: "not resident", id: "m", path: "cpu (int4)", kv: "none: not resident", skip: true},
		{name: "/v1/models fails", models: http.StatusInternalServerError},
		{name: "/v1/models does not list it", id: "other", path: "cuda-resident (int4)", kv: "on"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			c := newFake(t, func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/v1/models" {
					if tc.models != 0 {
						w.WriteHeader(tc.models)
						return
					}
					json.NewEncoder(w).Encode(map[string]any{"data": []map[string]any{{"id": tc.id, "decode_path": tc.path, "kv_share": tc.kv}}})
					return
				}
				calls++
				u := map[string]any{"prompt_tokens": 1900, "completion_tokens": 4, "total_tokens": 1904, "prefill_reused_tokens": 0}
				if calls == 2 && tc.reused > 0 {
					u["prefill_reused_tokens"], u["prefill_reuse"] = tc.reused, tc.src
				}
				json.NewEncoder(w).Encode(map[string]any{"choices": []map[string]any{{"message": map[string]string{"content": "x"}}}, "usage": u})
			})
			res := c.SharedPreamble(context.Background(), "m")
			if res.OK != tc.wantOK || res.Skip != tc.skip || res.Detail == "" {
				t.Errorf("got OK %v, skip %v, %q; want OK %v, skip %v", res.OK, res.Skip, res.Detail, tc.wantOK, tc.skip)
			}
			t.Logf("%s: %s", res.Name, res.Detail)
		})
	}
}

// TestSharedPreamble_eachRunHasItsOwnPreamble: the preamble carries a per-run nonce, so no slot an earlier run left already holds it. The
// two conversations of one run send the same preamble and different tails; two runs send different preambles.
func TestSharedPreamble_eachRunHasItsOwnPreamble(t *testing.T) {
	var systems, users []string
	c := newFake(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			json.NewEncoder(w).Encode(map[string]any{"data": []map[string]any{{"id": "m", "decode_path": "cuda-resident (int4)", "kv_share": "on"}}})
			return
		}
		var body struct {
			Messages []struct{ Role, Content string } `json:"messages"`
		}
		json.NewDecoder(r.Body).Decode(&body)
		systems, users = append(systems, body.Messages[0].Content), append(users, body.Messages[1].Content)
		json.NewEncoder(w).Encode(map[string]any{"usage": map[string]any{"prompt_tokens": 1900, "prefill_reused_tokens": 960, "prefill_reuse": map[string]int{"shared_tokens": 960}}})
	})
	for range 2 {
		c.SharedPreamble(context.Background(), "m")
		time.Sleep(time.Millisecond)
	}
	if len(systems) != 4 {
		t.Fatalf("%d requests, want 4", len(systems))
	}
	if systems[0] != systems[1] || systems[2] != systems[3] {
		t.Error("the two conversations of a run do not share their preamble")
	}
	if systems[0] == systems[2] {
		t.Error("two runs send the same preamble: a slot the first left would already hold the second's")
	}
	if users[0] == users[1] {
		t.Error("the two conversations of a run send the same tail")
	}
}
