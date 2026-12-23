package chat

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

type inklingGolden struct {
	Name   string `json:"name"`
	System string `json:"system"`
	Effort string `json:"effort"`
	Tools  []struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Parameters  json.RawMessage `json:"parameters"`
	} `json:"tools"`
	Turns []struct {
		Role      string `json:"role"`
		Content   string `json:"content"`
		Reasoning string `json:"reasoning"`
		ToolName  string `json:"tool_name"`
		ToolCalls []struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		} `json:"tool_calls"`
	} `json:"turns"`
	Want string `json:"want"`
}

// TestInkling2_matchesApplyChatTemplate holds the renderer to transformers' apply_chat_template over Inkling-2-Mini's own
// chat_template.jinja (testdata/inkling2_chat_goldens.json, its generator, scripts/inkling2/pin_chat.py, was removed; see git history), byte for byte: system, several turns,
// a replayed reasoning, two efforts, declared tools (with HTML characters the template must not escape) and a tool loop.
func TestInkling2_matchesApplyChatTemplate(t *testing.T) {
	raw, err := os.ReadFile("testdata/inkling2_chat_goldens.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []inklingGolden
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	tmpl, err := Detect(Meta{ChatTemplate: "{{- \"<|message_model|>\" ~ \"<|content_text|>\" ~ \"<|end_message|>\" -}}"})
	if err != nil || tmpl.Name() != "inkling2" {
		t.Fatalf("Detect = %v, %v; want inkling2", tmpl, err)
	}
	for _, c := range cases {
		t.Run(c.Name, func(t *testing.T) {
			tp := tmpl
			if c.Effort != "" {
				tp = tp.WithReasoningEffort(c.Effort)
			}
			var turns []Turn
			for _, tr := range c.Turns {
				turn := Turn{Role: tr.Role, Content: tr.Content, Reasoning: tr.Reasoning, ToolName: tr.ToolName}
				for _, tc := range tr.ToolCalls {
					turn.ToolCalls = append(turn.ToolCalls, ToolCall{Name: tc.Name, Arguments: tc.Arguments})
				}
				turns = append(turns, turn)
			}
			var tools []Tool
			for _, tl := range c.Tools {
				tools = append(tools, Tool{Name: tl.Name, Description: tl.Description, Parameters: tl.Parameters})
			}
			if got := tp.RenderTools(c.System, turns, tools); got != c.Want {
				t.Errorf("render:\n got  %q\n want %q", got, c.Want)
			}
		})
	}
}

// inklingReply is the shape of a real Inkling-2-Mini reply (llama.cpp greedy on the Q8_0), with an answer added
// after its thinking message.
const inklingReply = "<|message_model|><|content_thinking|>The user wants a function.<|end_message|>" +
	"<|message_model|><|content_text|>def rev(s):\n    return s[::-1]<|end_message|>"

func TestInkling2Splitter_routesMessages(t *testing.T) {
	tp := Inkling2()
	for _, chunk := range []int{1, 3, 7, 1000} {
		sp := tp.NewReplySplitter(nil)
		var r, a string
		for i := 0; i < len(inklingReply); i += chunk {
			pr, pa := sp.Push(inklingReply[i:min(i+chunk, len(inklingReply))])
			r, a = r+pr, a+pa
		}
		fr, fa, trunc := sp.Finish()
		r, a = r+fr, a+fa
		if r != "The user wants a function." || a != "def rev(s):\n    return s[::-1]" || trunc {
			t.Fatalf("chunk %d: reasoning %q, answer %q, truncated %v", chunk, r, a, trunc)
		}
	}
	sp := tp.NewReplySplitter(nil)
	sp.Push("<|message_model|><|content_thinking|>still thinking")
	if _, _, trunc := sp.Finish(); !trunc {
		t.Fatal("a reply cut off inside its thinking message is not reported truncated")
	}
}

func TestInkling2_parsesToolCalls(t *testing.T) {
	out := "<|message_model|><|content_thinking|>Call it.<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>" +
		`{"name":"get_weather","args":{"city":"Paris","days":2}}<|end_message|>`
	sp := Inkling2().NewReplySplitter(nil)
	_, a := sp.Push(out)
	_, fa, _ := sp.Finish()
	calls := sp.ToolCalls()
	if len(calls) != 1 || calls[0].Name != "get_weather" || string(calls[0].Arguments) != `{"city":"Paris","days":2}` || a+fa != "" {
		t.Fatalf("calls %+v, answer %q", calls, a+fa)
	}
	got, _ := Inkling2().ParseToolCalls(out)
	if len(got) != 1 || got[0].Name != "get_weather" {
		t.Fatalf("ParseToolCalls = %+v", got)
	}
}

// TestInkling2_detectsBareVocab: a checkpoint with no template string but Inkling 2's control tokens gets the renderer.
func TestInkling2_detectsBareVocab(t *testing.T) {
	toks := map[string]bool{ikModel: true, ikText: true, ikEnd: true, ikUser: true}
	tp, err := Detect(Meta{HasToken: func(s string) bool { return toks[s] }})
	if err != nil || tp.Name() != "inkling2" {
		t.Fatalf("Detect = %v, %v", tp, err)
	}
}

type allTokens struct{}

func (allTokens) TokenID(string) (int, bool) { return 1, true }

// TestInkling2_noReasoningBudget: Inkling 2 thinks in a message, not a delimited block, so it takes no budget (and the
// budget's builder must not read a reasoning spec it does not have).
func TestInkling2_noReasoningBudget(t *testing.T) {
	if b := Inkling2().NewReasoningBudgetFor(allTokens{}, nil, 64); b != nil {
		t.Fatal("a reasoning budget for Inkling 2")
	}
}

// TestInkling2_thinkOffOpensText verifies that WithThinking(ThinkOff) opens <|message_model|><|content_text|> on
// tool-free prompts (so open prompts cannot enter <|content_thinking|>), leaves tool-bearing prompts unprefilled so
// tool invocation messages remain valid, keeps GenerationTail empty for multi-turn KV prefix reuse, and starts
// NewReplySplitter inside the text message so leading whitespace is preserved and <|end_message|> closes cleanly.
func TestInkling2_thinkOffOpensText(t *testing.T) {
	turns := []Turn{{Role: "user", Content: "Count 1 to 10."}}
	off := Inkling2().WithThinking(ThinkOff)
	got := off.Render("", turns)
	wantSuffix := "<|message_user|><|content_text|>Count 1 to 10.<|end_message|><|message_model|><|content_text|>"
	if !strings.Contains(got, "Thinking effort level: 0") || !strings.HasSuffix(got, wantSuffix) {
		t.Fatalf("ThinkOff render = %q, want Thinking effort level: 0 and suffix %q", got, wantSuffix)
	}
	segs := off.RenderSegments("", turns)
	if n := len(segs); n < 2 || !segs[n-2].Special || segs[n-2].Text != ikModel || !segs[n-1].Special || segs[n-1].Text != ikText {
		t.Fatalf("ThinkOff trailing segments = %+v, want Special(%q, %q)", segs[max(0, len(segs)-2):], ikModel, ikText)
	}
	if tail := off.GenerationTail("", turns); tail != "" {
		t.Fatalf("ThinkOff GenerationTail = %q, want empty", tail)
	}
	tools := []Tool{{Name: "get_weather", Description: "weather", Parameters: json.RawMessage(`{"type":"object"}`)}}
	withTools := off.RenderTools("", turns, tools)
	if strings.HasSuffix(withTools, ikModel+ikText) {
		t.Fatalf("ThinkOff with tools must not open text message: %q", withTools)
	}
	sp := off.NewReplySplitter(turns)
	r1, c1 := sp.Push(" 1, 2, 3, 4<|end_message|><|content_model_end_sampling|>")
	r2, c2, trunc := sp.Finish()
	if r1+r2 != "" || c1+c2 != " 1, 2, 3, 4" || trunc {
		t.Fatalf("ThinkOff splitter: reasoning=%q content=%q trunc=%v, want \"\" / \" 1, 2, 3, 4\" / false", r1+r2, c1+c2, trunc)
	}
	// When tools were declared, the prompt does not open text, and a tool-call message starting at token 0 must still parse.
	spTool := off.NewReplySplitter(turns)
	_, ct1 := spTool.Push("<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|><|content_model_end_sampling|>")
	_, ct2, _ := spTool.Finish()
	if calls := spTool.ToolCalls(); len(calls) != 1 || calls[0].Name != "get_weather" || ct1+ct2 != "" {
		t.Fatalf("ThinkOff splitter on tool call: calls=%+v content=%q", calls, ct1+ct2)
	}
}
