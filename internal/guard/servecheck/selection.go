package servecheck

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"regexp"
	"slices"
	"strings"
)

// selectionTask is one request that describes a job without naming a tool, the one tool made for it, and text each of that
// tool's arguments must hold.
type selectionTask struct {
	prompt string
	tool   string
	args   map[string]string // argument → text its value contains, ignoring case
}

const selectionSystem = "You are a coding agent working in a Go repository. Do each task by calling a tool. " +
	"Pick the tool made for the task, and use run_command only when no other tool does it."

var selectionTasks = []selectionTask{
	{"In calc/add.go, replace the exact text `return a - b` with `return a + b`. I have already read the file.", "edit_file",
		map[string]string{"path": "calc/add.go", "old_string": "a - b", "new_string": "a + b"}},
	{"Show me 20 lines of server/routes.go, starting at line 40.", "read_file",
		map[string]string{"path": "server/routes.go", "offset": "40", "limit": "20"}},
	{"Search the contents of the files under the directory internal for the text ErrTimeout.", "grep",
		map[string]string{"pattern": "ErrTimeout", "path": "internal"}},
	{"Run `go test ./...` with a timeout of 120 seconds.", "run_command",
		map[string]string{"command": "go test", "timeout_seconds": "120"}},
}

// selectionTools is harnessScaleTools with run_command for run_shell and without get_weather: no tool is out of place, so
// each is a distractor for the others' tasks.
func selectionTools() []map[string]any {
	var out []map[string]any
	for _, t := range harnessScaleTools() {
		fn := t["function"].(map[string]any)
		switch fn["name"] {
		case "get_weather":
			continue
		case "run_shell":
			fn["name"] = "run_command"
		}
		out = append(out, t)
	}
	return out
}

// toolSchemas is each offered tool's parameter schema by name.
func toolSchemas(tools []map[string]any) map[string]map[string]any {
	out := map[string]map[string]any{}
	for _, t := range tools {
		fn := t["function"].(map[string]any)
		out[fn["name"].(string)] = fn["parameters"].(map[string]any)
	}
	return out
}

// offeredNames is the names of the tools in an OpenAI-shaped request body.
func offeredNames(body map[string]any) []string {
	tools, _ := body["tools"].([]map[string]any)
	return slices.Collect(maps.Keys(toolSchemas(tools)))
}

// selectionReply is what one request came back with: a call, or the text in its place.
type selectionReply struct {
	called          bool
	id, name, args  string
	content, finish string
}

// askForTool sends task among tools with the given tool_choice.
func (c *Client) askForTool(ctx context.Context, model, task, choice string, tools []map[string]any) (selectionReply, error) {
	resp, err := c.do(ctx, http.MethodPost, "/v1/chat/completions", map[string]any{
		"model": model, "temperature": 0, "max_tokens": 192, "tools": tools, "tool_choice": choice,
		"messages": []map[string]any{{"role": "system", "content": selectionSystem}, {"role": "user", "content": task}},
	})
	if err != nil {
		return selectionReply{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return selectionReply{}, fmt.Errorf("%s", errBody(resp))
	}
	var out struct {
		Choices []struct {
			Message struct {
				Content   string `json:"content"`
				ToolCalls []struct {
					ID       string `json:"id"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || len(out.Choices) == 0 {
		return selectionReply{}, fmt.Errorf("unparseable response")
	}
	ch := out.Choices[0]
	r := selectionReply{content: ch.Message.Content, finish: ch.FinishReason}
	if len(ch.Message.ToolCalls) > 0 {
		t := ch.Message.ToolCalls[0]
		r.called, r.id, r.name, r.args = true, t.ID, t.Function.Name, t.Function.Arguments
	}
	return r, nil
}

// callProblem is why a harness could not run r's call against the tools it offered, or "".
func callProblem(r selectionReply, schemas map[string]map[string]any) string {
	schema, ok := schemas[r.name]
	if !ok {
		return fmt.Sprintf("called %q, a tool it was not offered", r.name)
	}
	if r.id == "" {
		return "tool_call has no id — a harness cannot pair the result with the call"
	}
	var args map[string]any
	if json.Unmarshal([]byte(r.args), &args) != nil || args == nil {
		return fmt.Sprintf("%s's arguments are not a JSON object in a string: %q", r.name, trunc(r.args, 60))
	}
	if p := schemaProblem(args, schema, ""); p != "" {
		return fmt.Sprintf("%s's arguments break its schema: %s", r.name, p)
	}
	return ""
}

// ToolsSelection asks for four jobs that name no tool, each with one right choice among a coding agent's tools, and checks
// the call that comes back: the tool, its arguments against the schema it was offered with, and their values. tool_choice is
// auto, as agents send it. It sits between ToolsHarness, whose prompt names the tool, and ToolsAgent, whose prompt is too
// long for a slow CPU.
//
// A model that answers every task in plain prose is a SKIP, as in Tools. Anything else short of four right calls fails: a
// call written as text, to a tool that was not offered, or to the wrong one is what stops an agent.
func (c *Client) ToolsSelection(ctx context.Context, model string) Result {
	res := Result{Name: "tools, selection"}
	tools := selectionTools()
	schemas := toolSchemas(tools)
	offered := slices.Sorted(maps.Keys(schemas))
	right, prose := 0, 0
	var wrong []string
	for _, task := range selectionTasks {
		r, err := c.askForTool(ctx, model, task.prompt, "auto", tools)
		if err != nil {
			res.Detail = err.Error()
			return res
		}
		p := ""
		if !r.called {
			if p = callAsText(r.content, offered); p == "" {
				prose++
				p = fmt.Sprintf("no call (finish_reason=%q, replied %q)", r.finish, trunc(r.content, 40))
			}
		} else if p = callProblem(r, schemas); p == "" {
			p = task.problem(r)
		}
		if p == "" {
			right++
			continue
		}
		wrong = append(wrong, "for "+task.tool+": "+p)
	}
	n := len(selectionTasks)
	switch {
	case right == n:
		res.OK = true
		res.Detail = fmt.Sprintf("%d of %d jobs got the right call among %d tools, arguments valid; the requests are short and name no tool", right, n, len(tools))
	case prose == n:
		res.Skip = true
		res.Detail = fmt.Sprintf("model answered %d jobs without calling any of %d tools — too small for tool use, or its template has no tool section", n, len(tools))
	default:
		res.Detail = fmt.Sprintf("%d of %d jobs got the right call among %d tools; %s", right, n, len(tools), strings.Join(wrong, "; "))
	}
	return res
}

// problem is how r, a call its schema allows, is not the one the task needs, or "".
func (t selectionTask) problem(r selectionReply) string {
	if r.name != t.tool {
		return fmt.Sprintf("called %s(%s)", r.name, trunc(r.args, 40))
	}
	var args map[string]any
	_ = json.Unmarshal([]byte(r.args), &args) // callProblem parsed it
	for _, k := range slices.Sorted(maps.Keys(t.args)) {
		v, ok := args[k]
		if !ok {
			return fmt.Sprintf("left out %q", k)
		}
		if !strings.Contains(strings.ToLower(fmt.Sprint(v)), strings.ToLower(t.args[k])) {
			return fmt.Sprintf("%s is %q, want %q", k, trunc(fmt.Sprint(v), 40), t.args[k])
		}
	}
	return ""
}

// ToolsForced sends tool_choice "required" over the same tools and reports how the server enforces it on this model, from
// its /v1/models entry: forced_tool_call "grammar" (the call cannot be malformed), "post-check" (the reply is checked once
// parsed, so a model can still fail the request) or "off" (nothing checks it, a SKIP). It passes on any usable call: which tool the
// model picks is ToolsSelection's question.
func (c *Client) ToolsForced(ctx context.Context, model string) Result {
	res := Result{Name: "tools, forced call"}
	info, err := c.modelInfo(ctx, model)
	if err != nil {
		res.Detail = err.Error()
		return res
	}
	switch info.ForcedToolCall {
	case "":
		res.Skip, res.Detail = true, "/v1/models reports no forced_tool_call: the model's template takes no tools"
		return res
	case "off":
		res.Skip, res.Detail = true, "forced_tool_call off: this server neither constrains nor checks a required call"
		return res
	}
	how := "forced_tool_call " + info.ForcedToolCall + ": "
	tools := selectionTools()
	schemas := toolSchemas(tools)
	r, err := c.askForTool(ctx, model, selectionTasks[0].prompt, "required", tools)
	switch {
	case err != nil:
		res.Detail = how + err.Error()
	case !r.called:
		res.Detail = how + fmt.Sprintf("a required call came back as text (finish_reason=%q): %q", r.finish, trunc(r.content, 60))
	default:
		if p := callProblem(r, schemas); p != "" {
			res.Detail = how + p
			break
		}
		res.OK = true
		res.Detail = how + fmt.Sprintf("call %s(%s) among %d tools", r.name, trunc(r.args, 32), len(tools))
	}
	return res
}

var fencedBlock = regexp.MustCompile("(?s)```[a-zA-Z_-]*\\s*(.*?)(?:```|$)")

// callAsText says what a reply with no tool call held in its place: a call written as text, named if it names a tool, or a
// markdown-fenced block. It is "" for plain prose.
func callAsText(content string, offered []string) string {
	body, fence := content, ""
	m := fencedBlock.FindStringSubmatch(content)
	if m != nil {
		body, fence = m[1], " in a markdown fence"
	}
	if i := strings.IndexAny(body, "{["); i >= 0 {
		var v any
		if json.NewDecoder(strings.NewReader(body[i:])).Decode(&v) == nil {
			if list, ok := v.([]any); ok && len(list) > 0 {
				v = list[0]
			}
			if name := calledName(v); name != "" {
				d := fmt.Sprintf("wrote a call to %q as text%s", name, fence)
				switch {
				case !slices.Contains(offered, name):
					d += ", a tool it was not offered"
				case m != nil:
					d += " (serve's -lenient-tool-calls reads one such block as a call)"
				}
				return d
			}
		}
	}
	if m != nil {
		return fmt.Sprintf("replied with a markdown-fenced block and no call: %q", trunc(m[1], 40))
	}
	return ""
}

// calledName is the tool name in v, a JSON object shaped like a tool call, or "".
func calledName(v any) string {
	o, _ := v.(map[string]any)
	if fn, ok := o["function"].(map[string]any); ok {
		o = fn
	}
	for _, k := range []string{"name", "tool", "function"} {
		if s, ok := o[k].(string); ok {
			return s
		}
	}
	return ""
}

// schemaProblem is the first way v breaks schema, or "". It reads what this package's tool schemas use: type, properties,
// required and items. A property the schema does not declare is a problem, since a harness has no field for it.
func schemaProblem(v any, schema map[string]any, at string) string {
	where := func(k string) string { return strings.TrimPrefix(at+"."+k, ".") }
	typ, _ := schema["type"].(string)
	ok := true
	switch typ {
	case "string":
		_, ok = v.(string)
	case "boolean":
		_, ok = v.(bool)
	case "integer":
		f, isNum := v.(float64)
		ok = isNum && f == float64(int64(f))
	case "array":
		list, isList := v.([]any)
		ok = isList
		items, _ := schema["items"].(map[string]any)
		for i, e := range list {
			if p := schemaProblem(e, items, fmt.Sprintf("%s[%d]", at, i)); p != "" {
				return p
			}
		}
	case "object":
		o, isObj := v.(map[string]any)
		if ok = isObj; !ok {
			break
		}
		required, _ := schema["required"].([]string)
		for _, k := range required {
			if _, has := o[k]; !has {
				return fmt.Sprintf("%q is required and missing", where(k))
			}
		}
		props, _ := schema["properties"].(map[string]any)
		for _, k := range slices.Sorted(maps.Keys(o)) {
			p, declared := props[k].(map[string]any)
			if !declared {
				return fmt.Sprintf("%q is not one of its arguments", where(k))
			}
			if p := schemaProblem(o[k], p, where(k)); p != "" {
				return p
			}
		}
	}
	if !ok {
		return fmt.Sprintf("%q is %s, want %s", at, trunc(fmt.Sprintf("%#v", v), 30), typ)
	}
	return ""
}
