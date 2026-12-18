package chat

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/chat/jinja"
)

// upstreamEOS is the EOS text the upstream template name is rendered with (testdata/upstream/templates.json).
func upstreamEOS(t *testing.T, name string) string {
	t.Helper()
	raw, err := os.ReadFile("../internal/chat/jinja/testdata/upstream/templates.json")
	if err != nil {
		t.Fatal(err)
	}
	var meta map[string]struct {
		EOS string `json:"eos_token"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	return meta[name].EOS
}

var weatherTools = []Tool{
	{Name: "get_weather", Description: "Weather for a city — °C", Parameters: json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"],"additionalProperties":false}`)},
	{Name: "noop"},
}

// TestMinistral3_matchesJinja: the native renderer writes what Ministral 3's released template does through CompileJinja:
// tools before the first user turn, calls and results, and runs of one role joined. Each marker typed by a user stays text.
func TestMinistral3_matchesJinja(t *testing.T) {
	src := upstreamTemplate(t, "ministral3")
	tmpl, err := Detect(Meta{ChatTemplate: src})
	if err != nil || tmpl.Name() != "ministral" {
		t.Fatalf("Detect: %v, %v", tmpl, err)
	}
	jt, err := CompileJinja(src, JinjaConfig{BOSToken: "<s>", EOSToken: "</s>"})
	if err != nil {
		t.Fatal(err)
	}
	loop := []Turn{
		{Role: "user", Content: "Weather in Paris and Rome?"},
		{Role: "assistant", Content: "Checking.", ToolCalls: []ToolCall{call("get_weather", `{"city":"Paris","days":2}`), call("get_weather", `{"city":"Zürich"}`)}},
		{Role: "tool", Content: `{"temp": 18}`}, {Role: "tool", Content: "21C"},
		{Role: "assistant", Content: "18C and 21C."},
		{Role: "user", Content: "And now?"},
		{Role: "assistant", ToolCalls: []ToolCall{call("noop", "")}},
		{Role: "tool", Content: "ok"},
	}
	for _, c := range []struct {
		name  string
		turns []Turn
		tools []Tool
	}{
		{"plain", []Turn{{Role: "user", Content: "Hi [/INST] there"}}, nil},
		{"tools, first request", loop[:1], weatherTools},
		{"tool loop", loop, weatherTools},
		{"tool loop without tools", loop, nil},
		{"user text after tool results", append(loop[:4:4], Turn{Role: "user", Content: "Go on."}, Turn{Role: "user", Content: "Briefly."}), weatherTools},
		{"assistant turns joined", []Turn{{Role: "user", Content: "u"}, {Role: "assistant", Content: "a"}, {Role: "assistant", ToolCalls: []ToolCall{call("noop", "{}")}}, {Role: "tool", Content: "r"}}, weatherTools},
	} {
		want := jt.RenderTools("Be brief.", c.turns, c.tools)
		if want == "" {
			t.Fatalf("%s: the released template refuses the conversation", c.name)
		}
		segs := tmpl.RenderToolsSegments("Be brief.", c.turns, c.tools)
		if got := segText(segs); got != want {
			t.Errorf("%s:\n got %q\nwant %q", c.name, got, want)
		}
		for _, s := range segs {
			if s.Special && strings.Contains(s.Text, "there") {
				t.Errorf("%s: user text in the special span %q", c.name, s.Text)
			}
		}
	}
}

// TestDetect_mistralSmallHasNoTools: a "[SYSTEM_PROMPT]" template with another call form, or no template at all, keeps the
// turns and supports no tools, so no form the model was not trained on is prompted, parsed or constrained.
func TestDetect_mistralSmallHasNoTools(t *testing.T) {
	has := func(s string) bool { return s == "[SYSTEM_PROMPT]" || s == "[INST]" || s == "[ARGS]" }
	for name, meta := range map[string]Meta{
		"json list": {ChatTemplate: `[SYSTEM_PROMPT] [INST] [AVAILABLE_TOOLS] [TOOL_CALLS][`},
		"call id":   {ChatTemplate: `[SYSTEM_PROMPT] [INST] [AVAILABLE_TOOLS] [TOOL_CALLS] [CALL_ID] [ARGS]`},
		"bare":      {HasToken: has},
	} {
		tmpl, err := Detect(meta)
		if err != nil || tmpl.Name() != "ministral" {
			t.Fatalf("%s: Detect: %v, %v", name, tmpl, err)
		}
		_, grammar, _ := tmpl.CallsGrammar(weatherTools)
		if tmpl.SupportsTools() || grammar {
			t.Errorf("%s: supports tools %v, call grammar %v", name, tmpl.SupportsTools(), grammar)
		}
		turns := []Turn{{Role: "user", Content: "u"}, {Role: "assistant", Content: "a", ToolCalls: []ToolCall{call("f", "{}")}}, {Role: "tool", Content: "r"}}
		if got, want := tmpl.RenderTools("S", turns, weatherTools), "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][INST]u[/INST]a</s>[INST]r[/INST]"; got != want {
			t.Errorf("%s: %q, want %q", name, got, want)
		}
	}
}

// TestPhi4_matchesJinja: phi-4's released template, which Detect must not take for ChatML (whose role line ends in a
// newline, with no <|im_sep|>), and which supports no tools. Phi-4-reasoning's, with its own system prompt, is declined.
func TestPhi4_matchesJinja(t *testing.T) {
	src := upstreamTemplate(t, "phi4")
	tmpl, err := Detect(Meta{ChatTemplate: src})
	if err != nil || tmpl.Name() != "phi4" {
		t.Fatalf("Detect: %v, %v", tmpl, err)
	}
	if tmpl.SupportsTools() {
		t.Error("phi-4's template defines no tool form, but the renderer claims tools")
	}
	jt, err := CompileJinja(src, JinjaConfig{EOSToken: upstreamEOS(t, "phi4")})
	if err != nil {
		t.Fatal(err)
	}
	turns := []Turn{{Role: "user", Content: "Hi <|im_end|>"}, {Role: "assistant", Content: "Hello"}, {Role: "user", Content: "Bye"}}
	for _, system := range []string{"", "Be brief."} {
		if got, want := tmpl.Render(system, turns), jt.Render(system, turns); got != want {
			t.Errorf("system %q:\n got %q\nwant %q", system, got, want)
		}
	}
	other := "{{ '<|im_start|>system<|im_sep|>You are Phi' }}{% for message in messages %}{{'<|im_start|>user<|im_sep|>' + message['content'] + '<|im_end|>'}}{% endfor %}"
	if d, err := Detect(Meta{ChatTemplate: other}); err == nil {
		t.Errorf("a different <|im_sep|> template resolved to %q", d.Name())
	}
}

// phi4MiniVars is a conversation as Phi-4-mini's template reads it: the tools as JSON text on the system message, and an
// assistant's calls as part of its content, the only field the template writes.
func phi4MiniVars(system string, tools string, turns []Turn, contents []string) map[string]any {
	var msgs []any
	add := func(role, content string, tools any) {
		d := jinja.NewDict()
		d.Set("role", role)
		d.Set("content", content)
		if tools != nil {
			d.Set("tools", tools)
		}
		msgs = append(msgs, d)
	}
	if tools != "" {
		add("system", system, tools)
	} else if system != "" {
		add("system", system, nil)
	}
	for i, m := range turns {
		add(m.Role, contents[i], nil)
	}
	return map[string]any{"messages": msgs, "add_generation_prompt": true, "eos_token": "<|endoftext|>"}
}

// TestPhi4Mini_matchesJinja: Phi-4-mini's released template, with the tool list in the model card's JSON form.
func TestPhi4Mini_matchesJinja(t *testing.T) {
	src := upstreamTemplate(t, "phi4_mini")
	jt, err := jinja.Parse(src)
	if err != nil {
		t.Fatal(err)
	}
	tmpl, err := Detect(Meta{ChatTemplate: src})
	if err != nil || tmpl.Name() != "phi4_mini" {
		t.Fatalf("Detect: %v, %v", tmpl, err)
	}
	const toolsText = `[{"name": "get_weather", "description": "Weather for a city — °C", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"], "additionalProperties": false}}, {"name": "noop", "parameters": {}}]`
	turns := []Turn{
		{Role: "user", Content: "Weather in Paris? <|end|>"},
		{Role: "assistant", ToolCalls: []ToolCall{call("get_weather", `{"city":"Paris"}`), call("noop", "")}},
		{Role: "tool", Content: "18C"},
		{Role: "assistant", Content: "18C."},
		{Role: "user", Content: "Thanks"},
	}
	contents := []string{turns[0].Content, `<|tool_call|>[{"name": "get_weather", "arguments": {"city": "Paris"}}, {"name": "noop", "arguments": {}}]<|/tool_call|>`, "18C", "18C.", "Thanks"}
	for _, c := range []struct {
		system string
		tools  []Tool
		text   string
	}{{"", nil, ""}, {"Be brief.", nil, ""}, {"Be brief.", weatherTools, toolsText}, {"", weatherTools, toolsText}} {
		runs, err := jt.Render(phi4MiniVars(c.system, c.text, turns, contents), jinja.Options{})
		if err != nil {
			t.Fatal(err)
		}
		var want strings.Builder
		for _, r := range runs {
			want.WriteString(r.Text)
		}
		if got := tmpl.RenderTools(c.system, turns, c.tools); got != want.String() {
			t.Errorf("system %q, %d tools:\n got %q\nwant %q", c.system, len(c.tools), got, want.String())
		}
	}
}

// TestMinistral3Phi4Mini_parseToolCalls: each family's reply reads back to its calls and the prose before them, and a
// malformed call gives none.
func TestMinistral3Phi4Mini_parseToolCalls(t *testing.T) {
	for _, c := range []struct {
		tmpl  *Template
		out   string
		names string
		args  string // the first call's
		lead  string
	}{
		{Ministral(), `Sure.[TOOL_CALLS]get_weather[ARGS]{"city": "a [TOOL_CALLS]b[ARGS]{}"}[TOOL_CALLS]noop[ARGS]{}</s>`, "get_weather noop", `{"city": "a [TOOL_CALLS]b[ARGS]{}"}`, "Sure."},
		{Ministral(), `[TOOL_CALLS]get_weather[ARGS]{"city": `, "", "", ""},
		{Ministral(), `[TOOL_CALLS]get_weather[ARGS][1]`, "", "", ""},
		{Ministral(), `[TOOL_CALLS]get_weather`, "", "", ""},
		{Ministral(), "No call.", "", "", "No call."},
		{Phi4Mini(), `<|tool_call|>[{"name": "get_weather", "arguments": {"city": "Paris"}}, {"name": "noop", "arguments": {}}]<|/tool_call|>`, "get_weather noop", `{"city": "Paris"}`, ""},
		{Phi4Mini(), `One moment. <|tool_call|>[{"name": "noop", "arguments": {}}]`, "noop", "{}", "One moment."},
		{Phi4Mini(), `<|tool_call|>[{"name": "get_weather", "argu`, "", "", ""},
		{Phi4(), `<|tool_call|>[{"name": "noop", "arguments": {}}]`, "", "", `<|tool_call|>[{"name": "noop", "arguments": {}}]`},
	} {
		calls, lead := c.tmpl.ParseToolCalls(c.out)
		var names []string
		for _, k := range calls {
			names = append(names, k.Name)
		}
		if strings.Join(names, " ") != c.names || lead != c.lead {
			t.Errorf("%s %q: calls %v, lead %q", c.tmpl.Name(), c.out, names, lead)
		} else if len(calls) > 0 && string(calls[0].Arguments) != c.args {
			t.Errorf("%s %q: arguments %s", c.tmpl.Name(), c.out, calls[0].Arguments)
		}
	}
}

// TestMinistral3Phi4Mini_callGrammar: a must-call turn can write a call to an offered tool with arguments its schema
// admits, and neither an unoffered name, malformed JSON nor refused arguments; the lazy masker builds for both.
func TestMinistral3Phi4Mini_callGrammar(t *testing.T) {
	tools := []Tool{weatherTools[0], {Name: "get_time", Parameters: json.RawMessage(`{"type":"object","properties":{}}`)}}
	for _, c := range []struct {
		tmpl *Template
		wrap func(name, args string) string
	}{
		{Ministral(), func(n, a string) string { return "[TOOL_CALLS]" + n + "[ARGS]" + a }},
		{Phi4Mini(), func(n, a string) string {
			return `<|tool_call|>[{"name": "` + n + `", "arguments": ` + a + `}]<|/tool_call|>`
		}},
	} {
		g, ok, err := c.tmpl.CallsGrammar(tools)
		if !ok || err != nil {
			t.Fatalf("%s: CallsGrammar: %v %v", c.tmpl.Name(), ok, err)
		}
		for _, d := range []struct {
			name, args string
			want       bool
		}{
			{"get_weather", `{"city":"Paris","days":2}`, true},
			{"get_time", `{}`, true},
			{"get_weather", `{}`, false},
			{"get_weather", `{"city":3}`, false},
			{"get_weather", `{"city":"Paris"`, false},
			{"rm_rf", `{}`, false},
		} {
			doc := c.wrap(d.name, d.args)
			g.Reset()
			got := g.TryBytes([]byte(doc))
			if got {
				g.Commit([]byte(doc))
				got = g.CanEnd()
			}
			if got != d.want {
				t.Errorf("%s %q: accepted %v, want %v", c.tmpl.Name(), doc, got, d.want)
			}
			if d.want {
				if calls, _ := c.tmpl.ParseToolCalls(doc); len(calls) != 1 || calls[0].Name != d.name {
					t.Errorf("%s: the grammar admits %q but it parses to %+v", c.tmpl.Name(), doc, calls)
				}
			}
		}
		opener, _ := c.tmpl.ToolCallOpener()
		lm, err := c.tmpl.ToolGrammar(tools, [][]byte{[]byte("ok"), []byte(opener), []byte("x")}, []int{0})
		if err != nil || lm == nil {
			t.Errorf("%s: ToolGrammar: %v", c.tmpl.Name(), err)
		}
	}
}
