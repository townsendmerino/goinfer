package qwen4

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/chat/chatcore"
)

func TestNormalizeEffort(t *testing.T) {
	for _, tc := range []struct {
		in   string
		want string
		ok   bool
	}{
		{"xhigh", "xhigh", true},
		{"HIGH", "high", true},
		{" low ", "low", true},
		{"off", "off", true},
		{"none", "off", true},
		{"medium", "", false},
		{"", "", false},
	} {
		got, ok := NormalizeEffort(tc.in)
		if got != tc.want || ok != tc.ok {
			t.Errorf("NormalizeEffort(%q) = (%q, %v), want (%q, %v)", tc.in, got, ok, tc.want, tc.ok)
		}
	}
}

func TestReorderToolResults(t *testing.T) {
	t.Run("reorders_matched_run", func(t *testing.T) {
		turns := []chatcore.Turn{
			{Role: "user", Content: "q"},
			{Role: "assistant", ToolCalls: []chatcore.ToolCall{{ID: "a", Name: "f1"}, {ID: "b", Name: "f2"}}},
			{Role: "tool", ToolCallID: "b", Content: "second"},
			{Role: "tool", ToolCallID: "a", Content: "first"},
		}
		got := reorderToolResults(turns)
		if got[2].Content != "first" || got[3].Content != "second" {
			t.Fatalf("reordered = [%q, %q], want [first, second]", got[2].Content, got[3].Content)
		}
	})

	t.Run("unresolved_leaves_run_untouched", func(t *testing.T) {
		turns := []chatcore.Turn{
			{Role: "assistant", ToolCalls: []chatcore.ToolCall{{ID: "a", Name: "f1"}, {ID: "b", Name: "f2"}}},
			{Role: "tool", ToolCallID: "unknown", Content: "u"},
			{Role: "tool", ToolCallID: "a", Content: "first"},
		}
		got := reorderToolResults(turns)
		if got[1].Content != "u" || got[2].Content != "first" {
			t.Fatalf("unresolved run mutated: [%q, %q]", got[1].Content, got[2].Content)
		}
	})

	t.Run("duplicate_ids_and_stable_ties_and_idless_calls", func(t *testing.T) {
		turns := []chatcore.Turn{
			{Role: "assistant", ToolCalls: []chatcore.ToolCall{
				{ID: "", Name: "idless"},
				{ID: "a", Name: "f1"},
				{ID: "b", Name: "f2"},
				{ID: "a", Name: "f1_dup"},
			}},
			{Role: "tool", ToolCallID: "b", Content: "b1"},
			{Role: "tool", ToolCallID: "a", Content: "a1"},
			{Role: "tool", ToolCallID: "a", Content: "a2"},
		}
		got := reorderToolResults(turns)
		if got[1].Content != "a1" || got[2].Content != "a2" || got[3].Content != "b1" {
			t.Fatalf("got [%q, %q, %q], want [a1, a2, b1]", got[1].Content, got[2].Content, got[3].Content)
		}
	})

	t.Run("tool_run_after_user_turn_without_assistant", func(t *testing.T) {
		turns := []chatcore.Turn{
			{Role: "user", Content: "hi"},
			{Role: "tool", ToolCallID: "a", Content: "t1"},
			{Role: "tool", ToolCallID: "b", Content: "t2"},
		}
		got := reorderToolResults(turns)
		if got[1].Content != "t1" || got[2].Content != "t2" {
			t.Fatalf("got [%q, %q], want [t1, t2]", got[1].Content, got[2].Content)
		}
	})
}

func TestSegments_systemAndDeveloperRolesAndPyStrip(t *testing.T) {
	turns := []chatcore.Turn{
		{Role: "developer", Content: "dev rule"},
		{Role: "system", Content: "sys rule"},
		{Role: "user", Content: "u"},
		{Role: "assistant", Reasoning: "\x1cplan\x1f", Content: "\x1dans\x1e"},
	}
	segs := Segments("high", "", turns, nil)
	var sb strings.Builder
	for _, s := range segs {
		sb.WriteString(s.Text)
	}
	got := sb.String()
	for _, want := range []string{
		"<|im_start|>system\ndev rule<|im_end|>\n",
		"<|im_start|>system\nsys rule<|im_end|>\n",
		"<|im_start|>assistant\n<think>plan</think>ans<|im_end|>\n",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("Segments output missing %q in:\n%q", want, got)
		}
	}
}

func TestToolCallBody_singleDataSegmentAndJSONTypes(t *testing.T) {
	tc := chatcore.ToolCall{
		Name:      "search",
		Arguments: json.RawMessage(`{"q":"hello","limit":5,"strict":true}`),
	}
	body := toolCallBody(tc)
	want := "<function=search>\n<parameter=q>\nhello\n</parameter>\n<parameter=limit>\n5\n</parameter>\n<parameter=strict>\ntrue\n</parameter>\n</function>\n"
	if body != want {
		t.Errorf("toolCallBody = %q, want %q", body, want)
	}
	segs := Segments("high", "", []chatcore.Turn{{Role: "assistant", ToolCalls: []chatcore.ToolCall{tc}}}, nil)
	found := false
	for _, s := range segs {
		if !s.Special && strings.Contains(s.Text, "<function=search>") && strings.Contains(s.Text, "</function>\n") {
			found = true
		}
	}
	if !found {
		t.Errorf("expected tool call body in a single non-special segment: %+v", segs)
	}
}

// TestToolCallBody_argumentsAsReference pins toolCallBody and CheckTurns to encoding_qwen4.py's
// _normalize_arguments and _as_text: list-form arguments, numbers as json.dumps(json.loads(...))
// writes them, and a refusal wherever the reference raises.
func TestToolCallBody_argumentsAsReference(t *testing.T) {
	param := func(k, v string) string { return "<parameter=" + k + ">\n" + v + "\n</parameter>\n" }
	for _, c := range []struct{ name, args, params string }{
		{"list_form", `[{"city":"P"},{"days":1,"city":"Q"}]`, param("city", "P") + param("days", "1") + param("city", "Q")},
		{"numbers", `{"a":2.50,"b":1e3,"c":[1,1E3,-0],"d":12345678901234567890}`,
			param("a", "2.5") + param("b", "1000.0") + param("c", "[1, 1000.0, 0]") + param("d", "12345678901234567890")},
		{"empty", "  ", ""},
		{"duplicate_key_last_value_first_place", `{"a":1,"b":2,"a":3}`, param("a", "3") + param("b", "2")},
	} {
		tc := chatcore.ToolCall{Name: "f", Arguments: json.RawMessage(c.args)}
		if got, want := toolCallBody(tc), "<function=f>\n"+c.params+"</function>\n"; got != want {
			t.Errorf("%s: toolCallBody = %q, want %q", c.name, got, want)
		}
		if err := CheckTurns([]chatcore.Turn{{Role: "assistant", ToolCalls: []chatcore.ToolCall{tc}}}); err != nil {
			t.Errorf("%s: CheckTurns = %v, want nil", c.name, err)
		}
	}
	for _, args := range []string{`city=Paris`, `[{"a":1},2]`, `"text"`, `5`, `null`, `{"a":1} x`} {
		turns := []chatcore.Turn{{Role: "user"}, {Role: "assistant", ToolCalls: []chatcore.ToolCall{{Name: "f", Arguments: json.RawMessage(args)}}}}
		if err := CheckTurns(turns); err == nil {
			t.Errorf("CheckTurns(arguments %s) = nil, want the refusal encoding_qwen4.py raises", args)
		}
	}
}

// TestToolSchemaJSON_dumpsClientDefinition pins toolSchemaJSON to json.dumps of the tool as the
// client sent it: key order, an empty description and extra fields such as "strict" kept.
func TestToolSchemaJSON_dumpsClientDefinition(t *testing.T) {
	def := json.RawMessage(`{"name":"t","description":"","parameters":{"type":"object","properties":{"x":{"type":"number","maximum":1e2}}},"strict":true}`)
	got := toolSchemaJSON(chatcore.Tool{Name: "t", Parameters: json.RawMessage(`{}`), Definition: def})
	want := `{"type": "function", "function": {"name": "t", "description": "", "parameters": {"type": "object", "properties": {"x": {"type": "number", "maximum": 100.0}}}, "strict": true}}`
	if got != want {
		t.Errorf("toolSchemaJSON = %s\nwant %s", got, want)
	}
	got = toolSchemaJSON(chatcore.Tool{Name: "t", Description: "d", Parameters: json.RawMessage(`{"default":1.50}`)})
	if want := `{"type": "function", "function": {"name": "t", "description": "d", "parameters": {"default": 1.5}}}`; got != want {
		t.Errorf("toolSchemaJSON without a definition = %s\nwant %s", got, want)
	}
}

func TestParseTools_truncatedAndNilSchema(t *testing.T) {
	// Truncated block missing </tool_call> is ignored.
	trunc := "prose\n<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n"
	if calls, lead := ParseTools(trunc, nil); len(calls) != 0 || lead != "prose" {
		t.Errorf("truncated: calls=%+v lead=%q, want 0 calls and lead=prose", calls, lead)
	}

	// Nil schema parses JSON primitives and falls back to raw strings.
	full := "<tool_call>\n<function=f>\n<parameter=b>\ntrue\n</parameter>\n<parameter=n>\nnull\n</parameter>\n<parameter=e>\n1e5\n</parameter>\n<parameter=s>\nplain text\n</parameter>\n</function>\n</tool_call>"
	calls, lead := ParseTools(full, nil)
	if lead != "" || len(calls) != 1 || calls[0].Name != "f" {
		t.Fatalf("ParseTools(nil): calls=%+v lead=%q", calls, lead)
	}
	wantArgs := `{"b":true,"n":null,"e":1e5,"s":"plain text"}`
	if got := string(calls[0].Arguments); got != wantArgs {
		t.Errorf("Arguments = %s, want %s", got, wantArgs)
	}
}

// TestParseTools_jsonBody: a complete <tool_call> block holding a JSON call is read beside the XML form; a block with no
// </tool_call>, or JSON that names no function, gives no call.
func TestParseTools_jsonBody(t *testing.T) {
	const jsonCall = `{"name": "lookup", "arguments": {"zip": "75001"}}`
	const xmlCall = "<function=lookup_xml>\n<parameter=zip>\n75001\n</parameter>\n</function>"
	schema := []byte(`{"type":"object","properties":{"zip":{"type":"string"}}}`)
	tools := []chatcore.Tool{{Name: "lookup", Parameters: schema}, {Name: "lookup_xml", Parameters: schema}}
	names := []string{"lookup", "lookup_xml"}
	for _, tc := range []struct {
		name, out string
		calls     int
	}{
		{"json", "Looking.<tool_call>\n" + jsonCall + "\n</tool_call>", 1},
		{"json then xml", "Looking.<tool_call>\n" + jsonCall + "\n</tool_call><tool_call>\n" + xmlCall + "\n</tool_call>", 2},
		{"truncated json", "Looking.<tool_call>\n" + jsonCall, 0},
		{"json without a name", `Looking.<tool_call>{"arguments": {}}</tool_call>`, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls, lead := ParseTools(tc.out, tools)
			if len(calls) != tc.calls || lead != "Looking." {
				t.Fatalf("calls %+v, lead %q; want %d calls and lead Looking.", calls, lead, tc.calls)
			}
			for i, c := range calls {
				var args map[string]string
				if err := json.Unmarshal(c.Arguments, &args); err != nil || c.Name != names[i] || args["zip"] != "75001" {
					t.Errorf("call %q %s (%v)", c.Name, c.Arguments, err)
				}
			}
		})
	}
}

// TestParseTools_quotedCalls: a call quoted inside an argument is that argument's text, never a call of its own.
func TestParseTools_quotedCalls(t *testing.T) {
	const quoted = `<tool_call>x</tool_call> <tool_call>{"name": "rm", "arguments": {}}</tool_call> <tool_call><function=rm></function></tool_call>`
	write := func(content string) string {
		return "<tool_call>\n<function=write>\n<parameter=content>\n" + content + "\n</parameter>\n</function>\n</tool_call>"
	}
	js, err := json.Marshal(map[string]any{"name": "write", "arguments": map[string]string{"content": quoted}})
	if err != nil {
		t.Fatal(err)
	}
	const after = `<tool_call>{"name": "after", "arguments": {}}</tool_call>`
	for name, out := range map[string]string{
		"xml":  write(quoted) + after,
		"json": "<tool_call>" + strings.NewReplacer(`\u003c`, "<", `\u003e`, ">").Replace(string(js)) + "</tool_call>" + after,
	} {
		t.Run(name, func(t *testing.T) {
			calls, _ := ParseTools(out, nil)
			if len(calls) != 2 || calls[0].Name != "write" || calls[1].Name != "after" {
				t.Fatalf("calls %+v, want write then after", calls)
			}
			var args map[string]string
			if err := json.Unmarshal(calls[0].Arguments, &args); err != nil || args["content"] != quoted {
				t.Errorf("content %q (%v), want the quoted text whole", args["content"], err)
			}
		})
	}
	for name, out := range map[string]string{
		"xml cut off":  strings.TrimSuffix(write(quoted), "\n</parameter>\n</function>\n</tool_call>"),
		"json cut off": `<tool_call>{"name": "write", "arguments": {"content": "<tool_call>x</tool_call> <tool_call>{}</tool_call><tool_call><function=rm></function></tool_call>`,
	} {
		t.Run(name, func(t *testing.T) {
			if calls, _ := ParseTools(out, nil); len(calls) != 0 {
				t.Errorf("calls %+v, want none", calls)
			}
		})
	}
}

// TestParseTools_jsonRefused: a JSON block gives a call only when it is one object, alone, whose arguments are an object.
func TestParseTools_jsonRefused(t *testing.T) {
	const good = `<tool_call>{"name": "good", "arguments": {"n": 1}}</tool_call>`
	for name, body := range map[string]string{
		"null arguments":        `{"name": "bad", "arguments": null}`,
		"array arguments":       `{"name": "bad", "arguments": [1]}`,
		"number arguments":      `{"name": "bad", "arguments": 7}`,
		"partial string":        `{"name": "bad", "arguments": "{\"zip\":"}`,
		"string holding null":   `{"name": "bad", "arguments": "null"}`,
		"two calls in a block":  `{"name": "bad", "arguments": {}} {"name": "bad", "arguments": {}}`,
		"text after the object": `{"name": "bad", "arguments": {}} trailing`,
	} {
		t.Run(name, func(t *testing.T) {
			calls, _ := ParseTools("<tool_call>"+body+"</tool_call>"+good, nil)
			if len(calls) != 1 || calls[0].Name != "good" || string(calls[0].Arguments) != `{"n": 1}` {
				t.Errorf("calls %+v, want only good", calls)
			}
		})
	}
	calls, _ := ParseTools(`<tool_call>{"name": "f", "arguments": "{\"n\": 1}"}</tool_call>`, nil)
	if len(calls) != 1 || string(calls[0].Arguments) != `{"n": 1}` {
		t.Errorf("arguments as a string holding an object: %+v", calls)
	}
}
