package servecheck

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"
)

// selectionServer answers the i'th chat request with reply(i, request), and lists model "m" with the given enforcement.
func selectionServer(t *testing.T, forced string, reply func(i int, req map[string]any) map[string]any) *Client {
	t.Helper()
	i := 0
	return newFake(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			_ = json.NewEncoder(w).Encode(map[string]any{"data": []map[string]any{{"id": "m", "forced_tool_call": forced}}})
			return
		}
		var req map[string]any
		_ = json.NewDecoder(r.Body).Decode(&req)
		msg := reply(i, req)
		i++
		if msg == nil {
			http.Error(w, "the model made no tool call", http.StatusInternalServerError)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"choices": []map[string]any{{"message": msg, "finish_reason": "stop"}}})
	})
}

func callMsg(name, args string) map[string]any {
	return map[string]any{"tool_calls": []map[string]any{{"id": "c1", "type": "function",
		"function": map[string]any{"name": name, "arguments": args}}}}
}

func textMsg(s string) map[string]any { return map[string]any{"content": s} }

// rightCalls answers selectionTasks in order.
var rightCalls = []map[string]any{
	callMsg("edit_file", `{"path":"calc/add.go","old_string":"return a - b","new_string":"return a + b"}`),
	callMsg("read_file", `{"path":"server/routes.go","offset":40,"limit":20}`),
	callMsg("grep", `{"pattern":"ErrTimeout","path":"internal"}`),
	callMsg("run_command", `{"command":"go test ./...","timeout_seconds":120}`),
}

func TestToolsSelection_rightCallsPass(t *testing.T) {
	c := selectionServer(t, "", func(i int, req map[string]any) map[string]any {
		if req["tool_choice"] != "auto" {
			t.Errorf("tool_choice %v, want auto", req["tool_choice"])
		}
		b, _ := json.Marshal(req["tools"])
		for _, name := range []string{"read_file", "edit_file", "grep", "run_command"} {
			if !strings.Contains(string(b), `"name":"`+name+`"`) {
				t.Errorf("%s is not offered", name)
			}
			user := req["messages"].([]any)[1].(map[string]any)["content"].(string)
			if strings.Contains(user, name) {
				t.Errorf("the task %q names the tool %s", user, name)
			}
		}
		return rightCalls[i]
	})
	if r := c.ToolsSelection(t.Context(), "m"); !r.OK || r.Skip || !strings.HasPrefix(r.Detail, "4 of 4") {
		t.Errorf("%+v", r)
	}
}

func TestToolsSelection_oneBadReplyFailsAndIsNamed(t *testing.T) {
	for _, c := range []struct {
		name  string
		first map[string]any
		want  string
	}{
		{"unoffered tool", callMsg("python", `{}`), `called "python", a tool it was not offered`},
		{"fenced call to an unoffered tool", textMsg("```json\n{\"name\": \"subprocess\", \"arguments\": {\"cmd\": \"sed\"}}\n```"),
			`wrote a call to "subprocess" as text in a markdown fence, a tool it was not offered`},
		{"fenced call to an offered tool", textMsg("Sure:\n```json\n{\"name\": \"edit_file\", \"arguments\": {}}\n```"),
			`wrote a call to "edit_file" as text in a markdown fence (serve's -lenient-tool-calls`},
		{"unfenced call", textMsg(`{"name": "edit_file", "arguments": {}}`), `wrote a call to "edit_file" as text;`},
		{"fenced code", textMsg("Change it:\n```go\nfunc Add(a, b int) int { return a + b }\n```"), "markdown-fenced block and no call"},
		{"wrong tool", rightCalls[1], "called read_file("},
		{"missing required argument", callMsg("edit_file", `{"path":"calc/add.go","old_string":"return a - b"}`), `"new_string" is required and missing`},
		{"undeclared argument", callMsg("edit_file", `{"path":"calc/add.go","old_string":"a - b","new_string":"a + b","mode":"x"}`), `"mode" is not one of its arguments`},
		{"wrong value", callMsg("edit_file", `{"path":"main.go","old_string":"a - b","new_string":"a + b"}`), `path is "main.go"`},
		{"prose", textMsg("I would change the minus sign."), "no call (finish_reason"},
	} {
		t.Run(c.name, func(t *testing.T) {
			s := selectionServer(t, "", func(i int, _ map[string]any) map[string]any {
				if i == 0 {
					return c.first
				}
				return rightCalls[i]
			})
			r := s.ToolsSelection(t.Context(), "m")
			if r.OK || r.Skip || !strings.HasPrefix(r.Detail, "3 of 4") || !strings.Contains(r.Detail+";", c.want) {
				t.Errorf("%+v, want a failure saying %q", r, c.want)
			}
		})
	}
}

func TestToolsSelection_wrongArgumentTypeFails(t *testing.T) {
	s := selectionServer(t, "", func(i int, _ map[string]any) map[string]any {
		if i == 1 {
			return callMsg("read_file", `{"path":"server/routes.go","offset":"40","limit":20}`)
		}
		return rightCalls[i]
	})
	if r := s.ToolsSelection(t.Context(), "m"); r.OK || !strings.Contains(r.Detail, `"offset" is "40", want integer`) {
		t.Errorf("%+v", r)
	}
}

func TestToolsSelection_onlyProseIsASkip(t *testing.T) {
	s := selectionServer(t, "", func(int, map[string]any) map[string]any { return textMsg("I cannot do that.") })
	if r := s.ToolsSelection(t.Context(), "m"); !r.Skip || r.OK {
		t.Errorf("%+v, want a skip", r)
	}
}

func TestToolsForced_reportsTheEnforcement(t *testing.T) {
	for _, c := range []struct {
		forced   string
		reply    map[string]any
		ok, skip bool
		want     string
	}{
		{"grammar", rightCalls[0], true, false, "forced_tool_call grammar: call edit_file("},
		{"post-check", rightCalls[1], true, false, "forced_tool_call post-check: call read_file("},
		{"post-check", nil, false, false, "forced_tool_call post-check: 500"},
		{"grammar", textMsg("no"), false, false, "a required call came back as text"},
		{"grammar", callMsg("python", `{}`), false, false, "a tool it was not offered"},
		{"off", nil, false, true, "forced_tool_call off"},
		{"", nil, false, true, "no forced_tool_call"},
	} {
		s := selectionServer(t, c.forced, func(_ int, req map[string]any) map[string]any {
			if req["tool_choice"] != "required" {
				t.Errorf("tool_choice %v, want required", req["tool_choice"])
			}
			return c.reply
		})
		if r := s.ToolsForced(t.Context(), "m"); r.OK != c.ok || r.Skip != c.skip || !strings.Contains(r.Detail, c.want) {
			t.Errorf("%q: %+v, want ok %v, skip %v, saying %q", c.forced, r, c.ok, c.skip, c.want)
		}
	}
}

// TestTools_callWrittenAsTextIsNamed: the older tools rows keep their skip for a model that calls nothing, and say so when
// what it wrote was a call.
func TestTools_callWrittenAsTextIsNamed(t *testing.T) {
	s := selectionServer(t, "", func(int, map[string]any) map[string]any {
		return textMsg("```json\n{\"name\": \"python\", \"arguments\": {}}\n```")
	})
	if r := s.ToolsHarness(t.Context(), "m"); !r.Skip || !strings.Contains(r.Detail, `wrote a call to "python" as text in a markdown fence, a tool it was not offered`) {
		t.Errorf("%+v", r)
	}
}
