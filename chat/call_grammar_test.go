package chat

import (
	"bytes"
	"encoding/json"
	"math/rand/v2"
	"reflect"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/constrain"
)

// mustCallGrammar is the grammar a must-call turn of tm is held to from its first byte.
func mustCallGrammar(t *testing.T, tm *Template, tools []Tool) constrain.Grammar {
	t.Helper()
	if g, ok, err := tm.CallsGrammar(tools); ok {
		if err != nil {
			t.Fatal(err)
		}
		return g
	}
	prefix, suffix, argsKey, array, ok := tm.ToolCallWrapper()
	if !ok {
		t.Fatalf("%s has no call form to constrain", tm.Name())
	}
	g, err := constrain.ToolCallsGrammar(prefix, suffix, argsKey, array, toolSpecs(tools))
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func sameJSON(a []byte, b string) bool {
	var x, y any
	return json.Unmarshal(a, &x) == nil && json.Unmarshal([]byte(b), &y) == nil && reflect.DeepEqual(x, y)
}

// plainJSON is raw without the \u003c spelling json.Marshal gives '<', which an enum's literal does not match.
func plainJSON(t *testing.T, raw []byte) string {
	t.Helper()
	var v any
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if err := dec.Decode(&v); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	enc := json.NewEncoder(&out)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		t.Fatal(err)
	}
	return strings.TrimSpace(out.String())
}

func acceptsWhole(g constrain.Grammar, s string) bool {
	g.Reset()
	if !g.TryBytes([]byte(s)) {
		return false
	}
	g.Commit([]byte(s))
	return g.CanEnd()
}

// TestCallGrammar_gemma4HarmonyLlama4: from the first token a must-call reply is one call to an offered tool with arguments
// its schema admits, in the markup the family's own parser reads.
func TestCallGrammar_gemma4HarmonyLlama4(t *testing.T) {
	const q = `<|"|>`
	hm := func(name, args string) string {
		return "<|channel|>commentary to=functions." + name + " <|constrain|>json<|message|>" + args
	}
	for _, c := range []struct {
		tmpl *Template
		good map[string]string // reply → the call's arguments as parsed
		bad  []string
	}{
		{Gemma4(), map[string]string{
			`<|tool_call>call:get_weather{city:` + q + `Pa"ris` + q + `,days:2}<tool_call|>`:      `{"city":"Pa\"ris","days":2}`,
			`<|tool_call>call:get_weather{city:` + q + `a}<tool_call|>{,:b` + q + `}<tool_call|>`: `{"city":"a}<tool_call|>{,:b"}`,
			`<|tool_call>call:noop{}<tool_call|>`:                                                 `{}`,
		}, []string{
			`<|tool_call>call:rm_rf{}<tool_call|>`, `<|tool_call>call:get_weather{}<tool_call|>`, `Sure.`,
			`<|tool_call>call:get_weather{city:3}<tool_call|>`, `<|tool_call>call:get_weather{"city":"Paris"}<tool_call|>`,
		}},
		{Harmony(), map[string]string{
			hm("get_weather", `{"city":"Paris","days":2}`): `{"city":"Paris","days":2}`,
			hm("noop", `{}`): `{}`,
		}, []string{
			hm("rm_rf", `{}`), hm("get_weather", `{}`), hm("get_weather", `{"city":3}`), hm("get_weather", `["Paris"]`),
			"<|channel|>final<|message|>Sure.", "<|channel|>analysis<|message|>hm",
		}},
		{Llama4(), map[string]string{
			`{"name": "get_weather", "parameters": {"city": "Paris"}}`: `{"city": "Paris"}`,
			`{"name": "noop", "parameters": {}}`:                       `{}`,
		}, []string{
			`{"name": "rm_rf", "parameters": {}}`, `{"name": "get_weather", "parameters": {}}`, `[get_weather(city="Paris")]`, `Sure.`,
		}},
	} {
		g := mustCallGrammar(t, c.tmpl, callTools)
		for reply, args := range c.good {
			if !acceptsWhole(g, reply) {
				t.Errorf("%s: refused %q", c.tmpl.Name(), reply)
			}
			if calls, lead := c.tmpl.ParseToolCalls(reply); len(calls) != 1 || !sameJSON(calls[0].Arguments, args) || lead != "" {
				t.Errorf("%s: %q parses as %+v, lead %q; want arguments %s", c.tmpl.Name(), reply, calls, lead, args)
			}
		}
		for _, reply := range c.bad {
			if acceptsWhole(g, reply) {
				t.Errorf("%s: accepted %q", c.tmpl.Name(), reply)
			}
		}
		// A named choice is the same grammar over that tool alone.
		one := mustCallGrammar(t, c.tmpl, callTools[1:])
		for reply := range c.good {
			if got, want := acceptsWhole(one, reply), strings.Contains(reply, "noop"); got != want {
				t.Errorf("%s forced to noop: %q accepted %v", c.tmpl.Name(), reply, got)
			}
		}
	}
}

// TestCallGrammar_autoArms: under auto, prose is unmasked and the call's opener arms the grammar, which then refuses a name
// that was not offered. gpt-oss's two headers both arm, and a message to another channel does not.
func TestCallGrammar_autoArms(t *testing.T) {
	vocab := []string{"<stop>", "Sure", "<|tool_call>", "call", ":", "noop", "rm", "{", "}", "<tool_call|>",
		"<|channel|>", "commentary", " to=", "functions", ".", "<|start|>", "assistant", "final", "<|message|>", "<|end|>",
		"<|python_start|>", "<|python_end|>", `{"name": "`, "analysis", "browser"}
	tokens := make([][]byte, len(vocab))
	id := map[string]int{}
	for i, s := range vocab {
		tokens[i], id[s] = []byte(s), i
	}
	ids := func(toks ...string) []int {
		out := make([]int, len(toks))
		for i, s := range toks {
			n, ok := id[s]
			if !ok {
				t.Fatalf("no token %q", s)
			}
			out[i] = n
		}
		return out
	}
	for _, c := range []struct {
		name  string
		tmpl  *Template
		out   []int
		armed bool
	}{
		{"gemma4 prose", Gemma4(), ids("Sure", "{", "call", ":"), false},
		{"gemma4 call", Gemma4(), ids("Sure", "<|tool_call>", "call", ":"), true},
		{"gemma4 after a call", Gemma4(), ids("<|tool_call>", "call", ":", "noop", "{", "}", "<tool_call|>"), false},
		{"harmony final", Harmony(), ids("<|channel|>", "final", "<|message|>", "Sure"), false},
		{"harmony preamble", Harmony(), ids("<|channel|>", "commentary", "<|message|>", "Sure"), false},
		{"harmony call", Harmony(), ids("<|channel|>", "analysis", "<|message|>", "Sure", "<|end|>", "<|start|>", "assistant",
			"<|channel|>", "commentary", " to=", "functions", "."), true},
		{"harmony call, recipient after the role", Harmony(), ids("<|start|>", "assistant", " to=", "functions", "."), true},
		{"harmony, reasoning about a call", Harmony(), ids("<|channel|>", "analysis", "<|message|>", " to=", "functions", "."), false},
		{"harmony built-in", Harmony(), ids("<|channel|>", "commentary", " to=", "browser", "."), false},
		{"llama4 call", Llama4(), ids("<|python_start|>", "<|python_end|>", `{"name": "`), true},
		{"llama4 prose", Llama4(), ids("Sure", `{"name": "`), false},
	} {
		lm, err := c.tmpl.ToolGrammar(callTools, tokens, []int{0})
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		if got := lm.Gate(c.out); got != c.armed {
			t.Errorf("%s: armed %v, want %v", c.name, got, c.armed)
			continue
		}
		logits := make([]float32, len(vocab))
		lm.Process(c.out, logits)
		if offered, not := logits[id["noop"]] == 0, logits[id["rm"]] == 0; !offered || not == c.armed {
			t.Errorf("%s: noop legal %v, rm legal %v", c.name, offered, not)
		}
	}
}

// TestCallGrammar_gemma4RandomCallsParse: whatever the grammar lets through, the parser reads back as one call whose arguments
// fit the tool's schema. Random legal bytes and markers are drawn, weighted to the markup so that strings end. The numbers
// are integers: the parser reads one past float64's range (1e999) as a string.
func TestCallGrammar_gemma4RandomCallsParse(t *testing.T) {
	params := `{"type":"object","properties":{"s":{"type":"string"},"e":{"enum":["a<|","a","b c",2]},"n":{"type":"integer"},
		"l":{"type":"array","items":{"type":"string"}},"o":{"type":"object","properties":{"k":{"type":"integer"}},"required":["k"],"additionalProperties":false}},
		"required":["s","l"],"additionalProperties":false}`
	tools := []Tool{{Name: "f", Parameters: json.RawMessage(params)}}
	g := mustCallGrammar(t, Gemma4(), tools)
	schema, err := constrain.JSONSchema([]byte(params))
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(7, 0))
	const markup = `<|"|>{}[],:tool_call`
	finished := 0
	for range 400 {
		g.Reset()
		var out []byte
		for len(out) < 4000 && !g.CanEnd() {
			b := []byte{byte(0x09 + rng.IntN(0x76))}
			switch rng.IntN(4) {
			case 0:
				b = []byte(`<|"|>`)
			case 1, 2:
				b[0] = markup[rng.IntN(len(markup))]
			}
			if g.TryBytes(b) {
				g.Commit(b)
				out = append(out, b...)
			}
		}
		if !g.CanEnd() {
			continue
		}
		finished++
		calls, lead := Gemma4().ParseToolCalls(string(out))
		if len(calls) != 1 || calls[0].Name != "f" || lead != "" {
			t.Fatalf("%q parses as %+v, lead %q", out, calls, lead)
		}
		if !acceptsWhole(schema, plainJSON(t, calls[0].Arguments)) {
			t.Fatalf("%q parses to arguments outside the schema: %s", out, calls[0].Arguments)
		}
	}
	if finished < 100 {
		t.Errorf("only %d of 400 random calls finished", finished)
	}
}
