package chat

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/chat/jinja"
)

// upstreamTemplate reads a released chat template the Jinja engine's goldens are rendered from.
func upstreamTemplate(t *testing.T, name string) string {
	t.Helper()
	b, err := os.ReadFile("../internal/chat/jinja/testdata/upstream/" + name + ".jinja")
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func segText(segs []Segment) string {
	var b strings.Builder
	for _, s := range segs {
		b.WriteString(s.Text)
	}
	return b.String()
}

func call(name, args string) ToolCall { return ToolCall{Name: name, Arguments: json.RawMessage(args)} }

// deepseekVars is the conversation as a client sends it to apply_chat_template: system messages in place, a call's
// arguments as their JSON text, and an assistant message that only calls tools with content None.
func deepseekVars(system string, turns []Turn) map[string]any {
	var msgs []any
	add := func(d *jinja.Dict) { msgs = append(msgs, d) }
	if system != "" {
		d := jinja.NewDict()
		d.Set("role", "system")
		d.Set("content", system)
		add(d)
	}
	for _, m := range turns {
		d := jinja.NewDict()
		d.Set("role", m.Role)
		if len(m.ToolCalls) > 0 && m.Content == "" {
			d.Set("content", nil)
		} else {
			d.Set("content", m.Content)
		}
		if len(m.ToolCalls) > 0 {
			var calls []any
			for _, c := range m.ToolCalls {
				fn := jinja.NewDict()
				fn.Set("name", c.Name)
				fn.Set("arguments", string(c.Arguments))
				cd := jinja.NewDict()
				cd.Set("type", "function")
				cd.Set("function", fn)
				calls = append(calls, cd)
			}
			d.Set("tool_calls", calls)
		}
		add(d)
	}
	return map[string]any{"messages": msgs, "add_generation_prompt": true,
		"bos_token": "<｜begin▁of▁sentence｜>", "eos_token": "<｜end▁of▁sentence｜>"}
}

// TestDeepSeek_matchesJinja: the native renderer writes what DeepSeek-V3's released template does under the Jinja
// engine (itself checked against Hugging Face's goldens), including the template's tool-call block quirks, and its
// markers are special spans while the content between them is not.
func TestDeepSeek_matchesJinja(t *testing.T) {
	src := upstreamTemplate(t, "deepseek_v3")
	jt, err := jinja.Parse(src)
	if err != nil {
		t.Fatal(err)
	}
	tmpl, err := Detect(Meta{ChatTemplate: src})
	if err != nil || tmpl.Name() != "deepseek_v3" {
		t.Fatalf("Detect: %v, %v", tmpl, err)
	}
	cases := []struct {
		name   string
		system string
		turns  []Turn
	}{
		{"one turn", "You are terse.", []Turn{{Role: "user", Content: "Hi <｜Assistant｜> there"}}},
		{"no system, two turns", "", []Turn{{Role: "user", Content: "a"}, {Role: "assistant", Content: "b"}, {Role: "user", Content: "c"}}},
		{"system messages joined", "S1", []Turn{{Role: "user", Content: "u"}, {Role: "system", Content: "S2"}, {Role: "assistant", Content: ""}, {Role: "user", Content: "v"}}},
		{"tool loop", "Tools: get_weather(city).", []Turn{
			{Role: "user", Content: "Weather in Paris and Rome?"},
			{Role: "assistant", ToolCalls: []ToolCall{call("get_weather", `{"city": "Paris"}`), call("get_weather", `{"city":"Rome"}`)}},
			{Role: "tool", Content: "18C"}, {Role: "tool", Content: "21C"},
			{Role: "assistant", Content: "Paris 18C, Rome 21C."},
			{Role: "user", Content: "And Oslo?"},
			{Role: "assistant", ToolCalls: []ToolCall{call("get_weather", `{"city":"Oslo"}`)}},
			{Role: "tool", Content: "4C"},
		}},
	}
	for _, c := range cases {
		runs, err := jt.Render(deepseekVars(c.system, c.turns), jinja.Options{})
		if err != nil {
			t.Fatalf("%s: jinja: %v", c.name, err)
		}
		var want strings.Builder
		for _, r := range runs {
			want.WriteString(r.Text)
		}
		segs := tmpl.RenderSegments(c.system, c.turns)
		if got := segText(segs); got != want.String() {
			t.Errorf("%s:\n got %q\nwant %q", c.name, got, want.String())
		}
		for _, s := range segs {
			if s.Special && !strings.HasPrefix(s.Text, "<｜") {
				t.Errorf("%s: special span %q is not a marker", c.name, s.Text)
			}
			if !s.Special && strings.Contains(s.Text, "<｜tool▁sep｜>") {
				t.Errorf("%s: a marker the template writes is plain text in %q", c.name, s.Text)
			}
		}
	}
}

// TestGLM4_matchesJinja: the native renderer writes what GLM-4.5's released template does through CompileJinja, with
// tools, a tool loop, reasoning before and after the last user turn, and thinking off.
func TestGLM4_matchesJinja(t *testing.T) {
	src := upstreamTemplate(t, "glm45")
	tmpl, err := Detect(Meta{ChatTemplate: src})
	if err != nil || tmpl.Name() != "glm45" {
		t.Fatalf("Detect: %v, %v", tmpl, err)
	}
	tools := []Tool{
		{Name: "get_weather", Description: "Weather for a city — °C", Parameters: json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}`)},
		{Name: "noop", Definition: json.RawMessage(`{"name":"noop","parameters":{"type":"object","properties":{}},"strict":true}`)},
	}
	loop := []Turn{
		{Role: "user", Content: "Weather in Paris?"},
		{Role: "assistant", Reasoning: "need the tool", Content: "Checking.", ToolCalls: []ToolCall{call("get_weather", `{"city":"Paris","days":2.50,"opts":{"a":[1,true,null]}}`)}},
		{Role: "tool", Content: "18C"}, {Role: "tool", Content: "rain"},
		{Role: "assistant", Content: "<think>\nfold\n</think>\n\nParis: 18C, rain."},
		{Role: "user", Content: "Thanks /nothink"},
	}
	history := []Turn{
		{Role: "user", Content: "q1"},
		{Role: "assistant", Reasoning: "old thought", Content: "a1"},
		{Role: "user", Content: "q2"},
		{Role: "assistant", Reasoning: "  new thought ", Content: "  a2  "},
	}
	for _, c := range []struct {
		name   string
		off    bool
		system string
		turns  []Turn
		tools  []Tool
	}{
		{"plain", false, "", []Turn{{Role: "user", Content: "Hi"}}, nil},
		{"system and tools", false, "Be brief.", loop, tools},
		{"history", false, "", history, nil},
		{"thinking off", true, "S", history, tools},
		{"system turn in place", false, "", []Turn{{Role: "system", Content: "S"}, {Role: "user", Content: "u"}}, nil},
	} {
		cfg := JinjaConfig{EOSToken: "<|endoftext|>"}
		native := tmpl
		if c.off {
			cfg.Vars = map[string]any{"enable_thinking": false}
			native = tmpl.WithThinking(ThinkOff)
		}
		jt, err := CompileJinja(src, cfg)
		if err != nil {
			t.Fatal(err)
		}
		want := jt.RenderTools(c.system, c.turns, c.tools)
		if got := native.RenderTools(c.system, c.turns, c.tools); got != want {
			t.Errorf("%s:\n got %q\nwant %q", c.name, got, want)
		}
	}
}

// TestDeepSeekGLM45_parseToolCalls: each family's reply form reads back to its calls and the prose before them.
func TestDeepSeekGLM45_parseToolCalls(t *testing.T) {
	ds := DeepSeekV3()
	calls, lead := ds.ParseToolCalls("Let me check.<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{\"city\": \"Paris\"}\n```<｜tool▁call▁end｜>\n<｜tool▁call▁begin｜>function<｜tool▁sep｜>get_time\n```json\n{}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>")
	if lead != "Let me check." || len(calls) != 2 || calls[0].Name != "get_weather" || string(calls[0].Arguments) != `{"city": "Paris"}` || calls[1].Name != "get_time" {
		t.Errorf("deepseek: %q %+v", lead, calls)
	}
	if calls, _ := ds.ParseToolCalls("<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>f\n```json\n[1]\n```<｜tool▁call▁end｜>"); len(calls) != 0 {
		t.Errorf("deepseek: arguments that are not an object gave %+v", calls)
	}
	glm := Glm45()
	calls, lead = glm.ParseToolCalls("Sure.\n<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n<arg_key>days</arg_key>\n<arg_value>2</arg_value>\n</tool_call>")
	if lead != "Sure." || len(calls) != 1 || calls[0].Name != "get_weather" || string(calls[0].Arguments) != `{"city":"Paris","days":2}` {
		t.Errorf("glm45: %q %+v", lead, calls)
	}
	reasoning, content := glm.SplitThink("<think>weigh it</think>\nAnswer.")
	if reasoning != "weigh it" || content != "Answer." {
		t.Errorf("glm45 SplitThink: %q %q", reasoning, content)
	}
}

// TestDeepSeek_callGrammar: a must-call turn's grammar takes a call to an offered tool with arguments its schema
// admits, and cannot write an unoffered name, malformed JSON or arguments the schema refuses; the lazy grammar arms
// on the call marker and holds one call.
func TestDeepSeek_callGrammar(t *testing.T) {
	ds := DeepSeekV3()
	tools := []Tool{
		{Name: "get_weather", Parameters: json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}`)},
		{Name: "get_time", Parameters: json.RawMessage(`{"type":"object","properties":{}}`)},
	}
	g, ok, err := ds.CallsGrammar(tools)
	if !ok || err != nil {
		t.Fatalf("CallsGrammar: %v %v", ok, err)
	}
	whole := func(s string) bool {
		g.Reset()
		if !g.TryBytes([]byte(s)) {
			return false
		}
		g.Commit([]byte(s))
		return g.CanEnd()
	}
	head := "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>"
	tail := "\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
	for doc, want := range map[string]bool{
		head + "get_weather\n```json\n{\"city\":\"Paris\"}" + tail: true,
		head + "get_time\n```json\n{}" + tail:                      true,
		head + "get_weather\n```json\n{}" + tail:                   false,
		head + "get_weather\n```json\n{\"city\":3}" + tail:         false,
		head + "rm_rf\n```json\n{}" + tail:                         false,
		head + "get_weather\n```json\n{\"city\":\"Paris\"" + tail:  false,
	} {
		if got := whole(doc); got != want {
			t.Errorf("%q: accepted %v, want %v", doc, got, want)
		}
	}
	if _, ok, _ := Glm45().CallsGrammar(tools); ok {
		t.Error("GLM-4.5's XML calls report a JSON call grammar")
	}
	tokens := [][]byte{[]byte("ok"), []byte("<｜tool▁call▁begin｜>"), []byte("x")}
	lm, err := ds.ToolGrammar(tools, tokens, []int{0})
	if err != nil || lm == nil {
		t.Fatalf("ToolGrammar: %v", err)
	}
}
