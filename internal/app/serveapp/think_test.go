package serveapp

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// thinkTokenizer is a byte-level vocab where every character the tests use is one token, plus "<think>" and "</think>" as
// whole tokens — so a reply can be fed as real special tokens OR spelled out a character at a time (a model is free to do
// either, and the splitter must not care).
func thinkTokenizer(t *testing.T, alphabet string) (*tokenizer.Tokenizer, map[string]int) {
	t.Helper()
	vocab := map[string]int{}
	add := func(tok string) {
		if _, ok := vocab[tok]; !ok {
			vocab[tok] = len(vocab)
		}
	}
	for _, r := range alphabet {
		switch r {
		case ' ':
			add("Ġ")
		case '\n':
			add("Ċ")
		default:
			add(string(r))
		}
	}
	add("<think>")
	add("</think>")
	raw, _ := json.Marshal(map[string]any{
		"model":   map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{}},
		"decoder": map[string]any{"type": "ByteLevel"},
	})
	tk, err := tokenizer.LoadJSONBytes(raw)
	if err != nil {
		t.Fatal(err)
	}
	return tk, vocab
}

// thinkIDs encodes text as ids; with whole, "<think>" / "</think>" become their single tokens, otherwise every character
// is its own token.
func thinkIDs(vocab map[string]int, text string, whole bool) []int {
	var ids []int
	for i := 0; i < len(text); {
		if whole {
			if strings.HasPrefix(text[i:], "</think>") {
				ids, i = append(ids, vocab["</think>"]), i+len("</think>")
				continue
			}
			if strings.HasPrefix(text[i:], "<think>") {
				ids, i = append(ids, vocab["<think>"]), i+len("<think>")
				continue
			}
		}
		switch c := text[i]; c {
		case ' ':
			ids = append(ids, vocab["Ġ"])
		case '\n':
			ids = append(ids, vocab["Ċ"])
		default:
			ids = append(ids, vocab[string(c)])
		}
		i++
	}
	return ids
}

// templateFromGolden detects the real chat template of a checkpoint pinned in testdata/chat_think_goldens.
func templateFromGolden(t *testing.T, checkpoint string) *chat.Template {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("../../../testdata/chat_think_goldens/think_modes.json"))
	if err != nil {
		t.Fatal(err)
	}
	var gs []struct {
		Checkpoint   string `json:"checkpoint"`
		ChatTemplate string `json:"chat_template"`
	}
	if err := json.Unmarshal(raw, &gs); err != nil {
		t.Fatal(err)
	}
	for _, g := range gs {
		if g.Checkpoint == checkpoint {
			tm, err := chat.Detect(chat.Meta{ChatTemplate: g.ChatTemplate})
			if err != nil {
				t.Fatal(err)
			}
			return tm
		}
	}
	t.Fatalf("no golden for %s", checkpoint)
	return nil
}

type thinkRun struct {
	reasoning, content string
	finish             string
	stopHit            string   // the stop string that ended the reply ("" = none)
	fragments          []string // the reasoning as it was reported, fragment by fragment
	ended              bool     // the reply ended inside an unclosed block
}

// runThink drives ids through the real streamTokens with a thinkOut built from tm/ts.
func runThink(t *testing.T, tk *tokenizer.Tokenizer, ids []int, tm *chat.Template, ts thinkSettings, stops []string, maxTokens int) thinkRun {
	t.Helper()
	lm := &loadedModel{modelIdentity: modelIdentity{tk: tk}}
	stream := make(chan int, len(ids))
	for _, id := range ids {
		stream <- id
	}
	close(stream)
	var r, c strings.Builder
	var frags []string
	gr := genRequest{maxTokens: maxTokens, stopStrings: stops}
	gr.think = newThinkOut(tm, nil, ts, func(s string) { r.WriteString(s); frags = append(frags, s) })
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	finish, _, stopHit := lm.streamTokens(ctx, cancel, stream, gr, nil, func(s string) { c.WriteString(s) })
	out := thinkRun{reasoning: r.String(), content: c.String(), finish: finish, stopHit: stopHit, fragments: frags}
	if gr.think != nil {
		out.ended = gr.think.EndedInReasoning()
	}
	return out
}

const thinkAlphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,!?'-<>/|\n0123456789"

func TestStreamTokens_thinkSplit(t *testing.T) {
	tk, vocab := thinkTokenizer(t, thinkAlphabet)
	qwen3 := templateFromGolden(t, "qwen3-4b")
	nineB := templateFromGolden(t, "qwen3.5-9b").WithThinking(chat.ThinkTemplate) // prompt ends inside an open <think>
	small := templateFromGolden(t, "qwen3.5-0.8b").WithThinking(chat.ThinkTemplate)
	split := thinkSettings{Format: rfSplit}

	cases := []struct {
		name  string
		tm    *chat.Template
		reply string
		wantR string
		wantC string
		ended bool
	}{
		{"qwen3 self-opened", qwen3, "<think>\nlet me see\n</think>\n\nThe answer is 4.", "let me see", "The answer is 4.", false},
		{"9B prompt opened the block: only the close is generated", nineB, "Okay the user wants a greeting.\n</think>\n\nHello!", "Okay the user wants a greeting.", "Hello!", false},
		{"0.8B closed prefill: the reply is all content", small, "Hello there.", "", "Hello there.", false},
		{"truncated inside the block: reasoning only, no answer", nineB, "Okay the user asks for a very long", "Okay the user asks for a very long", "", true},
		{"content that mentions the tag stays content", qwen3, "Use <think> tags to reason.", "", "Use <think> tags to reason.", false},
		{"a reply ending on a partial open tag: the splitter's held text is flushed as answer", qwen3, "<thin", "", "<thin", false},
		{"a block closed for the model, then the model's own close in the answer: the answer carries no tag", qwen3, "<think>\nr\n</think>5</think> maybe? Or just 5?", "r", "5 maybe? Or just 5?", false},
	}
	for _, tc := range cases {
		for _, whole := range []bool{true, false} {
			name := tc.name + map[bool]string{true: " / tag tokens", false: " / tag spelled out"}[whole]
			t.Run(name, func(t *testing.T) {
				got := runThink(t, tk, thinkIDs(vocab, tc.reply, whole), tc.tm, split, nil, 1000)
				if got.reasoning != tc.wantR || got.content != tc.wantC || got.ended != tc.ended {
					t.Fatalf("reply %q\n got reasoning=%q content=%q ended=%v\nwant reasoning=%q content=%q ended=%v",
						tc.reply, got.reasoning, got.content, got.ended, tc.wantR, tc.wantC, tc.ended)
				}
			})
		}
	}
}

// -reasoning-format none is nothing separated — the raw text, tags and all, exactly what serve sent before thinking was
// modelled — and deepseek-legacy is both at once.
func TestStreamTokens_thinkFormats(t *testing.T) {
	tk, vocab := thinkTokenizer(t, thinkAlphabet)
	tm := templateFromGolden(t, "qwen3-4b")
	reply := "<think>\nhmm\n</think>\n\nDone."
	ids := thinkIDs(vocab, reply, true)

	none := runThink(t, tk, ids, tm, thinkSettings{Format: rfNone}, nil, 1000)
	if none.content != reply || none.reasoning != "" {
		t.Fatalf("none: content=%q reasoning=%q, want the raw reply and no reasoning", none.content, none.reasoning)
	}
	legacy := runThink(t, tk, ids, tm, thinkSettings{Format: rfLegacy}, nil, 1000)
	if legacy.content != reply || legacy.reasoning != "hmm" {
		t.Fatalf("legacy: content=%q reasoning=%q, want raw content and reasoning %q", legacy.content, legacy.reasoning, "hmm")
	}
}

// A model with no recognised thinking control is never split, whatever the settings say.
func TestStreamTokens_thinkUnmanagedIsPassthrough(t *testing.T) {
	tk, vocab := thinkTokenizer(t, thinkAlphabet)
	for _, tm := range []*chat.Template{chat.ChatML(), nil} {
		got := runThink(t, tk, thinkIDs(vocab, "<think>\nx\n</think>\n\nAnswer", true), tm, thinkSettings{Format: rfSplit}, nil, 1000)
		if got.content != "<think>\nx\n</think>\n\nAnswer" || got.reasoning != "" {
			t.Fatalf("template %v: content=%q reasoning=%q, want the raw text untouched", tm, got.content, got.reasoning)
		}
	}
}

// Stop strings are matched against the ANSWER only. A stop string is a request about what the model says to
// the client; the reasoning is scratch work, and one that appears in it must not end the reply there with no
// answer at all. (Not so in deepseek-legacy, where `content` is the raw text, tags included: what the client
// sees is what the stop logic watches.)
func TestStreamTokens_thinkStopStrings(t *testing.T) {
	tk, vocab := thinkTokenizer(t, thinkAlphabet)
	tm := templateFromGolden(t, "qwen3-4b")
	split := thinkSettings{Format: rfSplit}
	for _, whole := range []bool{true, false} {
		name := map[bool]string{true: "tag tokens", false: "tag spelled out"}[whole]
		t.Run(name, func(t *testing.T) {
			// A stop in the ANSWER still ends the reply there.
			got := runThink(t, tk, thinkIDs(vocab, "<think>\nhmm\n</think>\n\nOne. END Two.", whole), tm, split, []string{"END"}, 1000)
			if got.content != "One. " || got.reasoning != "hmm" || got.finish != "stop" || got.stopHit != "END" {
				t.Fatalf("stop in the answer: %+v", got)
			}
			// A stop in the REASONING is ignored: the reasoning is intact, the answer is written, no stop is reported.
			got = runThink(t, tk, thinkIDs(vocab, "<think>\nthe word END appears\n</think>\n\nAnswer.", whole), tm, split, []string{"END"}, 1000)
			if got.reasoning != "the word END appears" || got.content != "Answer." || got.stopHit != "" {
				t.Fatalf("a stop string inside the reasoning must be ignored: %+v", got)
			}
			// In both: the answer's stop still wins even though the reasoning also said it.
			got = runThink(t, tk, thinkIDs(vocab, "<think>\nEND is a stop\n</think>\n\nFine END rest", whole), tm, split, []string{"END"}, 1000)
			if got.reasoning != "END is a stop" || got.content != "Fine " || got.stopHit != "END" {
				t.Fatalf("stop in both: %+v", got)
			}
			// A stop split ACROSS the reasoning/answer boundary is not a match: they are separate streams.
			got = runThink(t, tk, thinkIDs(vocab, "<think>\nEN\n</think>\n\nD is fine", whole), tm, split, []string{"END"}, 1000)
			if got.content != "D is fine" || got.stopHit != "" {
				t.Fatalf("a stop must not match across the reasoning/answer boundary: %+v", got)
			}
			// A reply that never leaves its reasoning has no answer to stop: a stop in it is ignored and it is truncated, not stopped.
			got = runThink(t, tk, thinkIDs(vocab, "<think>\nEND END END", whole), tm, split, []string{"END"}, 10000)
			if got.stopHit != "" || got.content != "" || !got.ended {
				t.Fatalf("stop strings in an unfinished block: %+v", got)
			}
		})
	}
	// deepseek-legacy: content is the raw text, so a stop in the thinking stops the reply there, as it always did.
	got := runThink(t, tk, thinkIDs(vocab, "<think>\nthe word END appears\n</think>\n\nAnswer.", true), tm, thinkSettings{Format: rfLegacy}, []string{"END"}, 1000)
	if got.stopHit != "END" || got.content != "<think>\nthe word " {
		t.Fatalf("deepseek-legacy watches the raw text: %+v", got)
	}
	// No splitter (-reasoning-format none): the stop logic watches everything, unchanged.
	got = runThink(t, tk, thinkIDs(vocab, "<think>\nthe word END appears\n</think>\n\nAnswer.", true), tm, thinkSettings{Format: rfNone}, []string{"END"}, 1000)
	if got.stopHit != "END" || got.content != "<think>\nthe word " {
		t.Fatalf("-reasoning-format none: %+v", got)
	}
}

// Reasoning does not ride through the stop logic (which holds a partial UTF-8 rune back). A multi-byte
// character split across two tokens inside the reasoning must still reach the client whole: every reported
// fragment valid UTF-8.
func TestStreamTokens_thinkReasoningNeverSplitsARune(t *testing.T) {
	tk, vocab := thinkTokenizer(t, thinkAlphabet+"Ã©")
	tm := templateFromGolden(t, "qwen3-4b")
	reply := "<think>\ncaf\u00e9 au lait \u00e9t\u00e9\n</think>\n\nOK \u00e9"
	for _, whole := range []bool{true, false} {
		got := runThink(t, tk, thinkIDs(vocab, reply, whole), tm, thinkSettings{Format: rfSplit}, nil, 1000)
		if got.reasoning != "caf\u00e9 au lait \u00e9t\u00e9" || got.content != "OK \u00e9" {
			t.Fatalf("whole=%v reasoning=%q content=%q", whole, got.reasoning, got.content)
		}
		for i, f := range got.fragments {
			if !utf8.ValidString(f) {
				t.Errorf("whole=%v: reasoning fragment %d %q is not valid UTF-8 (a rune was split)", whole, i, f)
			}
		}
	}
	// A reply that is cut off mid-rune inside its reasoning: the bytes that are there are still reported at the end.
	ids := thinkIDs(vocab, "<think>\nab\u00e9", true)
	ids = ids[:len(ids)-1] // drop the rune's second byte
	got := runThink(t, tk, ids, tm, thinkSettings{Format: rfSplit}, nil, 1000)
	if !strings.HasPrefix(got.reasoning, "ab") {
		t.Errorf("truncated mid-rune reasoning lost its text: %q", got.reasoning)
	}
}

// ---------------------------------------------------------------------------------------------------------------------

func TestResolveThink(t *testing.T) {
	raw := func(s string) json.RawMessage { return json.RawMessage(s) }
	cases := []struct {
		name     string
		cfg      config
		tr       thinkRequest
		wantMode chat.ThinkMode
		explicit bool
		wantFmt  reasoningFormat
		wantErr  string
	}{
		{"nothing: the model's own template default, and deepseek", config{}, thinkRequest{}, chat.ThinkTemplate, false, rfSplit, ""},
		{"server asked for asis by name", config{thinking: "asis"}, thinkRequest{}, chat.ThinkAsIs, false, rfSplit, ""},
		{"server default thinking=off", config{thinking: "off"}, thinkRequest{}, chat.ThinkOff, false, rfSplit, ""},
		{"server default template", config{thinking: "template"}, thinkRequest{}, chat.ThinkTemplate, false, rfSplit, ""},
		{"server format none", config{reasoningFmt: "none"}, thinkRequest{}, chat.ThinkTemplate, false, rfNone, ""},
		{"kwargs enable_thinking true", config{}, thinkRequest{Kwargs: map[string]json.RawMessage{"enable_thinking": raw("true")}}, chat.ThinkOn, true, rfSplit, ""},
		{"kwargs enable_thinking false overrides server on", config{thinking: "on"}, thinkRequest{Kwargs: map[string]json.RawMessage{"enable_thinking": raw("false")}}, chat.ThinkOff, true, rfSplit, ""},
		{"kwargs win over effort", config{}, thinkRequest{Kwargs: map[string]json.RawMessage{"enable_thinking": raw("false")}, ReasoningEffort: "high"}, chat.ThinkOff, true, rfSplit, ""},
		{"effort none is off", config{}, thinkRequest{ReasoningEffort: "none"}, chat.ThinkOff, true, rfSplit, ""},
		{"effort medium changes nothing (a bare reasoning_effort must not flip a client's prompt)", config{}, thinkRequest{ReasoningEffort: "Medium"}, chat.ThinkTemplate, false, rfSplit, ""},
		{"effort high under server thinking=on stays on", config{thinking: "on"}, thinkRequest{ReasoningEffort: "high"}, chat.ThinkOn, false, rfSplit, ""},
		{"anthropic enabled", config{}, thinkRequest{AnthropicType: "enabled"}, chat.ThinkOn, true, rfSplit, ""},
		{"anthropic adaptive", config{}, thinkRequest{AnthropicType: "adaptive"}, chat.ThinkOn, true, rfSplit, ""},
		{"anthropic disabled", config{}, thinkRequest{AnthropicType: "disabled"}, chat.ThinkOff, true, rfSplit, ""},
		{"per-request format", config{}, thinkRequest{Format: "deepseek-legacy"}, chat.ThinkTemplate, false, rfLegacy, ""},
		{"enable_thinking must be a bool", config{}, thinkRequest{Kwargs: map[string]json.RawMessage{"enable_thinking": raw(`"yes"`)}}, 0, false, 0, "enable_thinking must be a boolean"},
		{"unknown format is a 400", config{}, thinkRequest{Format: "xml"}, 0, false, 0, "reasoning_format"},
		{"unknown anthropic type is a 400", config{}, thinkRequest{AnthropicType: "maybe"}, 0, false, 0, "thinking.type"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := &server{cfg: tc.cfg}
			ts, err := s.resolveThink(tc.tr)
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("err = %v, want one containing %q", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if ts.Mode != tc.wantMode || ts.Explicit != tc.explicit || ts.Format != tc.wantFmt {
				t.Fatalf("got mode=%v explicit=%v format=%v, want mode=%v explicit=%v format=%v", ts.Mode, ts.Explicit, ts.Format, tc.wantMode, tc.explicit, tc.wantFmt)
			}
		})
	}
}

// The constrained-request rule: a token-0 output grammar collides with any reasoning tag or analysis channel the model
// would emit first, so constrainedTemplate switches thinking templates (whether the prompt opens <think> or the model
// opens it at token 0) to their thinking-off rendering, opens Harmony's final channel for structured output while
// leaving Harmony at <|start|>assistant for forced tool calls, and returns non-thinking templates unchanged.
func TestConstrainedTemplate(t *testing.T) {
	nine := templateFromGolden(t, "qwen3.5-9b")
	lm := &loadedModel{modelIdentity: modelIdentity{tmpl: nine.WithThinking(chat.ThinkTemplate)}} // a server whose default opens the block
	user := []chat.Turn{{Role: "user", Content: "Hi"}}
	if !lm.tmpl.PromptOpensThink() {
		t.Fatal("setup: the 9B under ThinkTemplate must open the block")
	}
	ct := lm.constrainedTemplate(thinkSettings{})
	if ct.PromptOpensThink() || ct.ThinkingPossible() || !strings.HasSuffix(ct.Render("", user), "<think>\n\n</think>\n\n") {
		t.Fatalf("constrained render still permits thinking: %q", ct.Render("", user))
	}
	if !lm.templateFor(thinkSettings{}).PromptOpensThink() {
		t.Fatal("an unconstrained request must keep the server's mode")
	}

	// Qwen3 (PromptOpensThink == false, ThinkingPossible == true): structured output writes the closed <think> block
	// so JSON tokens do not collide with <think> at token 0, while forced tool calls keep the bare assistant header so
	// turn-2 tool history reuses turn 1's KV prefix and tool-call tokens without a GenerationTail mismatch.
	q3 := &loadedModel{modelIdentity: modelIdentity{tmpl: templateFromGolden(t, "qwen3-4b").WithThinking(chat.ThinkTemplate)}}
	if q3.tmpl.PromptOpensThink() || !q3.tmpl.ThinkingPossible() {
		t.Fatal("setup: qwen3-4b has ThinkingPossible without PromptOpensThink")
	}
	q3Struct := q3.constrainedTemplate(thinkSettings{})
	if q3Struct.ThinkingPossible() || !strings.HasSuffix(q3Struct.Render("", user), "<think>\n\n</think>\n\n") {
		t.Fatalf("qwen3-4b structured render did not close <think>: %q", q3Struct.Render("", user))
	}
	if q3.constrainedToolTemplate(thinkSettings{}) != q3.tmpl {
		t.Fatal("qwen3-4b tool render must keep bare assistant header for multi-turn tool KV reuse")
	}

	// Harmony (gpt-oss): structured output opens <|channel|>final<|message|>, while forced tool calls keep
	// <|start|>assistant where harmonyCalls.CallsGrammar begins.
	hm := &loadedModel{modelIdentity: modelIdentity{tmpl: chat.Harmony()}}
	hStruct := hm.constrainedTemplate(thinkSettings{})
	if hStruct.ThinkingPossible() || !strings.HasSuffix(hStruct.Render("", user), "<|start|>assistant<|channel|>final<|message|>") {
		t.Fatalf("harmony structured render did not open final channel: %q", hStruct.Render("", user))
	}
	hTool := hm.constrainedToolTemplate(thinkSettings{})
	if !strings.HasSuffix(hTool.Render("", user), "<|start|>assistant") {
		t.Fatalf("harmony tool render altered <|start|>assistant prefix: %q", hTool.Render("", user))
	}

	// Inkling 2: structured output opens <|message_model|><|content_text|> (so token-0 grammars do not collide with
	// the model's message opener) and adds <|end_message|> as a stop, while forced tool calls keep the bare end so
	// <|message_model|>name<|content_invoke_tool_json|> remains valid.
	ik := &loadedModel{modelIdentity: modelIdentity{tmpl: chat.Inkling2()}}
	ikStruct := ik.constrainedTemplate(thinkSettings{})
	if ikStruct.ThinkingPossible() || !strings.HasSuffix(ikStruct.Render("", user), "<|message_model|><|content_text|>") {
		t.Fatalf("inkling2 structured render did not open text message: %q", ikStruct.Render("", user))
	}
	if !slices.Contains(ikStruct.Stops().Strings, "<|end_message|>") {
		t.Fatalf("inkling2 structured stops = %v, want <|end_message|>", ikStruct.Stops().Strings)
	}
	ikTool := ik.constrainedToolTemplate(thinkSettings{})
	if strings.HasSuffix(ikTool.Render("", user), "<|message_model|><|content_text|>") {
		t.Fatalf("inkling2 tool render must not open text message: %q", ikTool.Render("", user))
	}
	// Inkling 2 with server default -thinking off must still get <|end_message|> in Stops for constrained output.
	ikOff := &loadedModel{modelIdentity: modelIdentity{tmpl: chat.Inkling2().WithThinking(chat.ThinkOff)}}
	if !slices.Contains(ikOff.constrainedTemplate(thinkSettings{}).Stops().Strings, "<|end_message|>") {
		t.Fatal("inkling2 -thinking off constrainedTemplate dropped <|end_message|> stop")
	}

	// A non-thinking template passes through unchanged.
	plain := &loadedModel{modelIdentity: modelIdentity{tmpl: chat.ChatML()}}
	if plain.constrainedTemplate(thinkSettings{}) != plain.tmpl || plain.constrainedToolTemplate(thinkSettings{}) != plain.tmpl {
		t.Fatal("a non-thinking template must pass through unchanged")
	}
}

func TestToolsConstrainedFromStart(t *testing.T) {
	tools := []chat.Tool{{Name: "a"}, {Name: "b"}}
	one := tools[:1]
	cases := []struct {
		name   string
		forced *chat.Tool
		named  bool
		union  string
		tools  []chat.Tool
		want   bool
	}{
		{"forced function", &tools[0], true, "", tools, true},
		{"lone tool", &one[0], false, "auto", one, true},
		{"required union", nil, false, "required", tools, true},
		{"auto union is lazy, reasoning before the opener is legal", nil, false, "auto", tools, false},
		{"named tool that matched nothing", nil, true, "", tools, false},
	}
	for _, tc := range cases {
		if got := toolsConstrainedFromStart(tc.forced, tc.named, tc.union, tc.tools); got != tc.want {
			t.Errorf("%s: got %v, want %v", tc.name, got, tc.want)
		}
	}
}

// The default, end to end through the template a server would load: with no -thinking flag each checkpoint renders exactly
// what HuggingFace renders from its own template with enable_thinking unset — 0.8B closed block, 9B open block, Qwen3
// nothing, Gemma 4 its closed scaffold — and `-thinking asis` still renders the pre-thinking bytes (no block at all).
func TestDefaultThinkingIsTheTemplatesOwn(t *testing.T) {
	user := []chat.Turn{{Role: "user", Content: "Hi"}}
	cases := []struct {
		ckpt     string
		wantTail string // the end of the default prompt
	}{
		{"qwen3.5-0.8b", "<|im_start|>assistant\n<think>\n\n</think>\n\n"},
		{"qwen3.5-9b", "<|im_start|>assistant\n<think>\n"},
		{"qwen3-4b", "<|im_start|>assistant\n"},
		{"gemma-4-26b-a4b-it", "<|turn>model\n<|channel>thought\n<channel|>"},
	}
	for _, tc := range cases {
		base := templateFromGolden(t, tc.ckpt)
		def := base.WithThinking((&config{}).thinkDefault()).Render("", user)
		if !strings.HasSuffix(def, tc.wantTail) {
			t.Errorf("%s: default prompt ends %q, want it to end %q", tc.ckpt, def[max(0, len(def)-50):], tc.wantTail)
		}
		asis := base.WithThinking((&config{thinking: "asis"}).thinkDefault()).Render("", user)
		if strings.Contains(asis, "<think>") {
			t.Errorf("%s: -thinking asis must not write a think block, got %q", tc.ckpt, asis[max(0, len(asis)-50):])
		}
	}
}
