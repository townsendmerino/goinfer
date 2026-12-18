package chat

import (
	"encoding/json"
	"strings"
	"testing"
)

var callTools = []Tool{
	{Name: "get_weather", Description: "Weather for a city — °C", Parameters: json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"],"additionalProperties":false}`)},
	{Name: "noop", Definition: json.RawMessage(`{"name":"noop","parameters":{"type":"object","properties":{},"required":[]},"strict":true}`), Parameters: json.RawMessage(`{"type":"object","properties":{}}`)},
}

// TestLlama4_matchesJinja: the native renderer writes what Llama 4's first released template does through CompileJinja,
// segment for segment, with and without tools and a system prompt, and over a tool loop.
func TestLlama4_matchesJinja(t *testing.T) {
	src := upstreamTemplate(t, "llama4")
	tmpl, err := Detect(Meta{ChatTemplate: src})
	if err != nil || tmpl.Name() != "llama4" {
		t.Fatalf("Detect: %v, %v", tmpl, err)
	}
	jt, err := CompileJinja(src, JinjaConfig{BOSToken: "<|begin_of_text|>", EOSToken: "<|eot|>"})
	if err != nil {
		t.Fatal(err)
	}
	loop := []Turn{
		{Role: "user", Content: " Weather in Paris? <|eot|> "},
		{Role: "assistant", Content: "Checking.", ToolCalls: []ToolCall{call("get_weather", `{"city":"Paris","days":2.50,"o":{"a":[1,true,null,"é<"]}}`), call("noop", "")}},
		{Role: "tool", Content: "18C, \"sunny\"\n"}, {Role: "tool", Content: ""},
		{Role: "assistant", Content: " 18C. "},
		{Role: "user", Content: " Thanks "},
	}
	for _, c := range []struct {
		name, system string
		turns        []Turn
		tools        []Tool
	}{
		{"one turn", "", []Turn{{Role: "user", Content: " Hi "}}, nil},
		{"system", " Be brief. ", loop[:1], nil},
		{"tools, no system", "", loop[:1], callTools},
		{"tool loop", "S", loop, callTools},
		{"tool loop, tools gone", "S", loop, nil},
		{"system as a turn", "", append([]Turn{{Role: "system", Content: " S "}}, loop...), callTools},
		{"two turns", "", []Turn{{Role: "user", Content: "a"}, {Role: "assistant", Content: "b"}, {Role: "user", Content: "c"}}, callTools[:1]},
	} {
		got, want := tmpl.RenderToolsSegments(c.system, c.turns, c.tools), jt.RenderToolsSegments(c.system, c.turns, c.tools)
		if segText(got) != segText(want) {
			t.Errorf("%s:\n got %q\nwant %q", c.name, segText(got), segText(want))
			continue
		}
		if len(want) == 0 {
			t.Errorf("%s: the Jinja template rendered nothing", c.name)
		}
		for i := range want {
			if i >= len(got) || got[i] != want[i] {
				t.Errorf("%s: segment %d differs: %+v", c.name, i, want[i])
				break
			}
		}
	}
}

// TestLlama4_pythonicTemplateIsNotNative: the later release's `[name(key="value")]` template is left to the Jinja engine, so
// its model is not offered a call form its template does not ask for.
func TestLlama4_pythonicTemplateIsNotNative(t *testing.T) {
	if tmpl, err := Detect(Meta{ChatTemplate: upstreamTemplate(t, "llama4_pythonic")}); err == nil {
		t.Errorf("Detect = %s, want no native renderer", tmpl.Name())
	}
}

func TestLlama4_parseToolCalls(t *testing.T) {
	for in, want := range map[string]struct {
		names, args, lead string
	}{
		`{"name": "get_weather", "parameters": {"city": "Paris"}}`:                                         {"get_weather", `{"city": "Paris"}`, ""},
		`<|python_start|>Let me look.<|python_end|>{"name": "get_weather", "parameters": {"city": "a{b"}}`: {"get_weather", `{"city": "a{b"}`, "Let me look."},
		`{"name": "get_weather", "parameters": {"city": "P"}}{"name": "noop", "parameters": {}}`:           {"get_weather,noop", `{"city": "P"}{}`, ""},
		`{"name": "get_weather", "parameters": {"city": "P"}}; {"name": "noop", "parameters": {}} done`:    {"get_weather,noop", `{"city": "P"}{}`, ""},
		`The set {1, 2} is small.`: {"", "", "The set {1, 2} is small."},
		`No call.`:                 {"", "", "No call."},
	} {
		calls, lead := Llama4().ParseToolCalls(in)
		var names []string
		var args strings.Builder
		for _, c := range calls {
			names = append(names, c.Name)
			args.Write(c.Arguments)
		}
		if strings.Join(names, ",") != want.names || args.String() != want.args || lead != want.lead {
			t.Errorf("%q: %v %s lead %q, want %+v", in, names, args.String(), lead, want)
		}
	}
}
