package servecheck

import (
	"context"
	"encoding/json"
	"net/http"
	"slices"
	"strings"
	"testing"
	"time"
)

// agentFake answers the agent row's three requests: count_tokens with countTokens (or countErr as a 400), the short
// prefill probe with probeTokens read in probeMs, and the agent request (the one carrying tools) with reply. It records
// the agent request's body in *sent, and whether it came at all.
type agentFake struct {
	countTokens          int
	countErr             string
	probeTokens, probeMs int
	reply                map[string]any
	sent                 map[string]any
}

func (f *agentFake) client(t *testing.T) *Client {
	return newFake(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		var req map[string]any
		_ = json.NewDecoder(r.Body).Decode(&req)
		switch {
		case r.URL.Path == "/v1/messages/count_tokens":
			if f.countErr != "" {
				http.Error(w, f.countErr, http.StatusBadRequest)
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"input_tokens": f.countTokens})
		case req["tools"] == nil:
			_ = json.NewEncoder(w).Encode(map[string]any{
				"choices": []map[string]any{{"message": map[string]any{"content": "x"}}},
				"usage":   map[string]any{"prompt_tokens": f.probeTokens}, "timings": map[string]any{"prefill_ms": f.probeMs}})
		default:
			f.sent = req
			_ = json.NewEncoder(w).Encode(map[string]any{
				"choices": []map[string]any{{"message": f.reply, "finish_reason": "stop"}},
				"usage":   map[string]any{"prompt_tokens": 7000}})
		}
	})
}

func agentCall(name, args string) map[string]any {
	return map[string]any{"content": nil, "tool_calls": []any{map[string]any{"id": "call_1", "type": "function",
		"function": map[string]any{"name": name, "arguments": args}}}}
}

func fixture(t *testing.T) agentRequest {
	t.Helper()
	a, err := loadAgentRequest()
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// The cold-user failure: the model answers the agent's request with a fenced JSON block naming a tool the agent did not
// offer, and no tool call. The row fails and shows the reply, and does not skip.
func TestToolsAgent_noToolCallFails(t *testing.T) {
	f := &agentFake{reply: map[string]any{"content": "```json\n{\"name\": \"subprocess\", \"arguments\": {}}\n```"}}
	res := f.client(t).ToolsAgent(context.Background(), "m", 0)
	if res.OK || res.Skip {
		t.Fatalf("a reply with no tool call must fail, got %+v", res)
	}
	if !strings.Contains(res.Detail, "no tool call") || !strings.Contains(res.Detail, "subprocess") {
		t.Errorf("the reason must say no tool call came and show the reply, got %q", res.Detail)
	}
	if !strings.Contains(res.Detail, "built from opencode v2.5.1's source") {
		t.Errorf("the fail line must say the request was built from the agent's source, got %q", res.Detail)
	}
}

// A well-formed call to a tool that works on the task passes, and the request sent is the fixture's: its system prompt,
// all its tools, the served model, temperature 0 and no stream.
func TestToolsAgent_sensibleCallPasses(t *testing.T) {
	a := fixture(t)
	f := &agentFake{reply: agentCall(a.SensibleTools[0], `{"filePath":"add.go"}`)}
	res := f.client(t).ToolsAgent(context.Background(), "served", 0)
	if !res.OK {
		t.Fatalf("a well-formed call to %s must pass, got %+v", a.SensibleTools[0], res)
	}
	if !strings.Contains(res.Detail, "a request built from "+a.Agent+"'s source") || !strings.Contains(res.Detail, "names no tool") {
		t.Errorf("the ok line must say the request was built from the agent's source, not recorded, and that the task names no tool, got %q", res.Detail)
	}
	tools, _ := f.sent["tools"].([]any)
	if f.sent["model"] != "served" || f.sent["temperature"] != 0.0 || f.sent["stream"] != false || len(tools) != len(a.offeredTools()) {
		t.Errorf("sent model %v, temperature %v, stream %v, %d tools; want the served model, 0, false and the fixture's %d tools",
			f.sent["model"], f.sent["temperature"], f.sent["stream"], len(tools), len(a.offeredTools()))
	}
	msgs, _ := f.sent["messages"].([]any)
	if len(msgs) == 0 || msgs[0].(map[string]any)["role"] != "system" {
		t.Errorf("the agent's system prompt was not sent first: %v", msgs)
	}
}

// A call the agent could not run fails: a tool it did not offer, a tool that does nothing for the task, arguments that
// are not a JSON object, or no id.
func TestToolsAgent_unusableCallsFail(t *testing.T) {
	a := fixture(t)
	good := a.SensibleTools[0]
	cases := map[string]struct {
		reply map[string]any
		want  string
	}{
		"not offered":   {agentCall("python", `{"code":"x"}`), "does not offer"},
		"bad arguments": {agentCall(good, `not json`), "not a JSON object"},
		"no id": {map[string]any{"tool_calls": []any{map[string]any{"type": "function",
			"function": map[string]any{"name": good, "arguments": `{}`}}}}, "no id"},
	}
	for _, name := range a.offeredTools() {
		if !slices.Contains(a.SensibleTools, name) {
			cases["not sensible"] = struct {
				reply map[string]any
				want  string
			}{agentCall(name, `{}`), "not a tool that works on the task"}
			break
		}
	}
	for label, c := range cases {
		f := &agentFake{reply: c.reply}
		res := f.client(t).ToolsAgent(context.Background(), "m", 0)
		if res.OK || res.Skip || !strings.Contains(res.Detail, c.want) {
			t.Errorf("%s: want a failure naming %q, got %+v", label, c.want, res)
		}
	}
}

// Over budget, the row skips with the estimate and the agent request is never sent: 7,000 tokens at 100 tok/s is 70 s,
// over a 60 s budget.
func TestToolsAgent_overBudgetSkipsWithEstimate(t *testing.T) {
	f := &agentFake{countTokens: 7000, probeTokens: 300, probeMs: 3000, reply: agentCall("x", `{}`)}
	res := f.client(t).ToolsAgent(context.Background(), "m", time.Minute)
	if !res.Skip || res.OK {
		t.Fatalf("an estimate over budget must skip, got %+v", res)
	}
	for _, want := range []string{"built from opencode v2.5.1's source", "7000 tokens", "1m10s", "100 tok/s", "-agent-budget 0"} {
		if !strings.Contains(res.Detail, want) {
			t.Errorf("the skip must carry %q, got %q", want, res.Detail)
		}
	}
	if f.sent != nil {
		t.Error("the agent request was sent although the row skipped")
	}
}

// Under budget, the row sends the request and grades the reply.
func TestToolsAgent_underBudgetRuns(t *testing.T) {
	a := fixture(t)
	f := &agentFake{countTokens: 7000, probeTokens: 1000, probeMs: 1000, reply: agentCall(a.SensibleTools[0], `{"filePath":"add.go"}`)}
	if res := f.client(t).ToolsAgent(context.Background(), "m", time.Minute); !res.OK || f.sent == nil {
		t.Fatalf("an estimate of 7 s under a 60 s budget must run the request, got %+v", res)
	}
}

// A server whose context cannot hold the request refuses it naming -ctx: a skip that says so, not a failure.
func TestToolsAgent_contextRefusalSkips(t *testing.T) {
	f := &agentFake{countErr: "prompt of 7169 tokens exceeds the context; start the server with a larger -ctx"}
	res := f.client(t).ToolsAgent(context.Background(), "m", time.Minute)
	if !res.Skip || !strings.Contains(res.Detail, "-ctx") {
		t.Fatalf("a refusal naming -ctx must skip and pass the reason on, got %+v", res)
	}
}

// The fixture is what the row claims: an agent's request whose task names none of its tools, whose sensible tools are
// among those it offers, small enough to embed.
func TestAgentRequest_fixture(t *testing.T) {
	a := fixture(t)
	offered := a.offeredTools()
	if len(offered) < 5 {
		t.Fatalf("the fixture offers %d tools; an agent's request offers many", len(offered))
	}
	for _, s := range a.SensibleTools {
		if !slices.Contains(offered, s) {
			t.Errorf("sensible tool %q is not offered by the request", s)
		}
	}
	msgs, _ := a.Request["messages"].([]any)
	var task string
	for _, m := range msgs {
		if mm := m.(map[string]any); mm["role"] == "user" {
			task += messageText(mm["content"])
		}
	}
	if task == "" {
		t.Fatal("the fixture has no user message")
	}
	for _, name := range offered {
		if strings.Contains(strings.ToLower(task), strings.ToLower(name)) {
			t.Errorf("the task %q names the tool %q", task, name)
		}
	}
	if len(agentRequestJSON) > 1<<20 {
		t.Errorf("the fixture is %d bytes, over 1 MB", len(agentRequestJSON))
	}
}
