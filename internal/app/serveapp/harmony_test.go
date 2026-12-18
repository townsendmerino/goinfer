package serveapp

import (
	"context"
	"encoding/json"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// A real gpt-oss-20b reply (goinfer-chat, temperature 0; the same capture chat/harmony_parse_test.go pins)
// through serve's own reasoning router (newThinkOut is the object streamTokens holds for every route), cut
// into token-sized pieces the way a decode loop delivers it. The client-facing streams must carry the analysis
// as reasoning and the final channel as the answer, and nothing else: no Harmony marker may reach `content`.
const realGptOssReply = "<|channel|>analysis<|message|>The user asks: \"What is 17 times 3? Then write one short sentence about the sea.\"\n\nWe need to answer the multiplication: 17 times 3 equals 51. Then write one short sentence about the sea. Provide short sentence about the sea. Probably something like \"The sea is vast and full of mysteries.\" Provide short sentence. Ensure short.<|end|><|start|>assistant<|channel|>final<|message|>17 × 3 = 51.  \nThe sea stretches endlessly, its waves whispering ancient secrets."

func TestThinkOut_harmonyRealReply(t *testing.T) {
	wantReasoning := realGptOssReply[len("<|channel|>analysis<|message|>"):strings.Index(realGptOssReply, "<|end|>")]
	wantAnswer := realGptOssReply[strings.Index(realGptOssReply, "<|channel|>final<|message|>")+len("<|channel|>final<|message|>"):]

	run := func(ts thinkSettings, pieceLen int) (reasoning, answer string, truncated bool, th *thinkOut) {
		var rb strings.Builder
		th = newThinkOut(chat.Harmony(), nil, ts, func(s string) { rb.WriteString(s) })
		if th == nil {
			return "", realGptOssReply, false, nil
		}
		var ab strings.Builder
		for i := 0; i < len(realGptOssReply); i += pieceLen {
			ab.WriteString(th.Feed(realGptOssReply[i:min(i+pieceLen, len(realGptOssReply))]))
		}
		ab.WriteString(th.Finish())
		return rb.String(), ab.String(), th.EndedInReasoning(), th
	}

	for _, n := range []int{1, 2, 3, 5, 8, 13, 40} {
		r, a, trunc, _ := run(thinkSettings{Mode: chat.ThinkTemplate, Format: rfSplit}, n)
		if r != wantReasoning || a != wantAnswer || trunc {
			t.Errorf("pieces of %d: reasoning=%q answer=%q truncated=%v", n, r, a, trunc)
		}
	}

	// -reasoning-format none restores the old raw output: no router, every marker in content (an operator's escape hatch).
	if _, a, _, th := run(thinkSettings{Mode: chat.ThinkTemplate, Format: rfNone}, 7); th != nil || a != realGptOssReply {
		t.Errorf("-reasoning-format none must leave the reply untouched, got router=%v answer=%q", th != nil, a)
	}

	// Cut off while thinking (max_tokens): no answer, and the router says so, so the route reports finish_reason "length".
	var rb strings.Builder
	th := newThinkOut(chat.Harmony(), nil, thinkSettings{Mode: chat.ThinkTemplate, Format: rfSplit}, func(s string) { rb.WriteString(s) })
	cut := realGptOssReply[:len("<|channel|>analysis<|message|>The user asks: what is")]
	if ans := th.Feed(cut) + th.Finish(); ans != "" || !th.EndedInReasoning() || rb.String() != strings.TrimPrefix(cut, "<|channel|>analysis<|message|>") {
		t.Errorf("cut off in the analysis: answer=%q endedInReasoning=%v reasoning=%q", ans, th.EndedInReasoning(), rb.String())
	}

	// Stop strings are matched on the answer only: a stop string in the analysis does not end the reply.
	th = newThinkOut(chat.Harmony(), nil, thinkSettings{Mode: chat.ThinkTemplate, Format: rfSplit}, func(string) {})
	seen := th.Feed(realGptOssReply)
	if _, _, hit := firstStop(seen, []string{"multiplication"}); hit {
		t.Error("the stop logic was shown the analysis text")
	}
	if _, _, hit := firstStop(seen, []string{"sea stretches"}); !hit {
		t.Error("the stop logic was not shown the answer text")
	}
}

// The load log says what serve does about reasoning for this model: for gpt-oss, that its channel messages are split and that
// -thinking has no off form to apply — otherwise an operator who passes -thinking off sees reasoning_content anyway and has no hint why.
func TestThinkingNote_harmony(t *testing.T) {
	got := thinkingNote(chat.Harmony())
	for _, want := range []string{"analysis channel", "cannot turn it off"} {
		if !strings.Contains(got, want) {
			t.Errorf("thinkingNote(harmony) = %q, want it to say %q", got, want)
		}
	}
	if note := thinkingNote(chat.Llama3()); note != "" {
		t.Errorf("a family with no reasoning at all gets no note, got %q", note)
	}
}

// harmonyTokenizer is a vocab in which the seven words of the gpt-oss channel protocol are single tokens, as they are in the
// real vocabulary (verified in chat's TestHarmonyBudget_realVocabulary).
func harmonyTokenizer(t *testing.T) (*tokenizer.Tokenizer, map[string]int) {
	t.Helper()
	vocab := map[string]int{}
	for _, tok := range []string{"a", "b", "c", "<|channel|>", "analysis", "<|message|>", "<|end|>", "<|start|>", "assistant", "final",
		"o", "m", "e", "n", "t", "r", "y", "Ġ", "=", "f", "u", "i", "s", ".", "ab"} { // then the bytes of "commentary to=functions." and one merge, so it encodes
		vocab[tok] = len(vocab)
	}
	var added []map[string]any
	for _, sp := range []string{"<|channel|>", "<|message|>", "<|end|>", "<|start|>"} {
		added = append(added, map[string]any{"id": vocab[sp], "content": sp, "special": true})
	}
	raw, _ := json.Marshal(map[string]any{
		"model":        map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{"a b"}},
		"decoder":      map[string]any{"type": "ByteLevel"},
		"added_tokens": added,
	})
	tk, err := tokenizer.LoadJSONBytes(raw)
	if err != nil {
		t.Fatal(err)
	}
	return tk, vocab
}

// applyBudget for gpt-oss: installed under every -thinking mode (its prompt has no off form, so it reasons whatever the mode),
// not for a turn with no room, and not where speculative decoding would be silently switched off by a processor.
func TestApplyBudget_harmony(t *testing.T) {
	srv := &server{}
	tk, _ := harmonyTokenizer(t)
	lm := &loadedModel{modelIdentity: modelIdentity{tk: tk}}
	for _, mode := range []chat.ThinkMode{chat.ThinkAsIs, chat.ThinkTemplate, chat.ThinkOn, chat.ThinkOff} {
		gr := genRequest{maxTokens: 160}
		srv.applyBudget(lm, &gr, chat.Harmony().WithThinking(mode), nil, thinkSettings{Mode: mode})
		if gr.sp.LogitProcessor == nil || gr.sp.LogitProcessorGate == nil {
			t.Errorf("mode %v: no gated budget processor for gpt-oss", mode)
		}
	}
	gr := genRequest{maxTokens: 160}
	srv.applyBudget(lm, &gr, chat.Harmony(), nil, thinkSettings{Budget: 40})
	if gr.sp.LogitProcessor == nil {
		t.Error("a request's own thinking_token_budget must still install the budget")
	}
	gr = genRequest{maxTokens: 12} // room 9: header (3) + forced sequence (6) leave no reasoning token
	srv.applyBudget(lm, &gr, chat.Harmony(), nil, thinkSettings{})
	if gr.sp.LogitProcessor != nil {
		t.Error("a turn too short to hold the header and the forced sequence must get no budget")
	}
	gr = genRequest{maxTokens: 160}
	srv.applyBudget(&loadedModel{modelIdentity: modelIdentity{tk: tk}, modelSpecConfig: modelSpecConfig{spec: true}}, &gr, chat.Harmony(), nil, thinkSettings{})
	if gr.sp.LogitProcessor != nil {
		t.Error("speculative decoding on: a processor would silently disable the drafter")
	}
}

// The forced SEQUENCE in the real decode loop, gated and ungated: the stream is untouched up to the trigger, then exactly the six
// forced tokens, whatever the model would have said, and the model is free afterwards. (A gated processor is only as right as its
// first step; the single-token budget has the same test above.)
func TestHarmonyBudget_inTheDecodeLoop(t *testing.T) {
	_, lm := tinyServed(t)
	prompt := []int{3, 9, 27, 81, 5, 11}
	run := func(sp decoder.SamplingParams, n int) []int {
		t.Helper()
		stream, gen := lm.model.Generate(context.Background(), prompt, n, sp)
		var out []int
		for id := range stream {
			out = append(out, id)
		}
		if err := gen.Err(); err != nil {
			t.Fatal(err)
		}
		return out
	}
	base := run(decoder.SamplingParams{}, 24)
	if len(base) < 20 {
		t.Fatalf("baseline produced only %d tokens", len(base))
	}
	vocab := lm.model.Config().VocabSize
	const trigger = 8
	head := base[:3] // the reply "opens with the analysis header"
	endID := 0
	for slices.Contains(base[:trigger], endID) {
		endID++ // an id the model has not written, so the budget sees an analysis it did not close itself
	}
	force := []int{endID, (endID + 1) % vocab, (endID + 2) % vocab, (endID + 3) % vocab, (endID + 4) % vocab, (endID + 5) % vocab}
	for _, gated := range []bool{true, false} {
		b := chat.NewHarmonyBudget(head, endID, force, trigger+len(force))
		sp := decoder.SamplingParams{LogitProcessor: b.Process}
		if gated {
			sp.LogitProcessorGate = b.Gate
		}
		got := run(sp, 24)
		if !slices.Equal(got[:trigger], base[:trigger]) {
			t.Errorf("gated=%v: tokens changed before the trigger: %v vs %v", gated, got[:trigger], base[:trigger])
		}
		if len(got) < trigger+len(force) || !slices.Equal(got[trigger:trigger+len(force)], force) {
			t.Errorf("gated=%v: tokens %d..%d = %v, want the forced sequence %v", gated, trigger, trigger+len(force), got[min(trigger, len(got)):min(trigger+len(force), len(got))], force)
		}
		if len(got) <= trigger+len(force) {
			t.Errorf("gated=%v: the stream ended with the forced sequence (%d tokens): the model must be free after it", gated, len(got))
		}
	}
	// A budget the reply never reaches changes nothing.
	b := chat.NewHarmonyBudget(head, endID, force, 1000)
	if got := run(decoder.SamplingParams{LogitProcessor: b.Process, LogitProcessorGate: b.Gate}, 24); !slices.Equal(got, base) {
		t.Errorf("an unreached budget changed the stream: %v vs %v", got, base)
	}
}

// reasoning_effort low|medium|high is gpt-oss's real knob (its template writes it on the `Reasoning:` line); on every other family
// the field keeps meaning only "none". Both routes that carry it — chat completions' flat reasoning_effort and the Responses API's
// nested reasoning.effort — reach the same resolution.
func TestResolveThink_reasoningEffort(t *testing.T) {
	srv := &server{}
	for in, want := range map[string]string{"low": "low", "HIGH": "high", " medium": "medium", "none": "", "minimal": "", "bogus": "", "": ""} {
		ts, err := srv.resolveThink(thinkRequest{ReasoningEffort: in})
		if err != nil || ts.Effort != want {
			t.Errorf("reasoning_effort %q: effort=%q err=%v, want %q", in, ts.Effort, err, want)
		}
	}
	// "none" is still the off switch of the families that have one, untouched by effort.
	if ts, _ := srv.resolveThink(thinkRequest{ReasoningEffort: "none"}); !ts.Explicit || ts.Mode != chat.ThinkOff || ts.Effort != "" {
		t.Errorf("none must still turn thinking off and set no effort: %+v", ts)
	}
	// An effort does not decide thinking on or off, and an explicit enable_thinking is not disturbed by it.
	ts, _ := srv.resolveThink(thinkRequest{ReasoningEffort: "high"})
	if ts.Explicit {
		t.Errorf("a bare effort must not make the request choose on/off: %+v", ts)
	}
	ts, _ = srv.resolveThink(thinkRequest{ReasoningEffort: "low", Kwargs: map[string]json.RawMessage{"enable_thinking": json.RawMessage("true")}})
	if !ts.Explicit || ts.Mode != chat.ThinkOn || ts.Effort != "low" {
		t.Errorf("enable_thinking and effort are independent: %+v", ts)
	}

	var rr responseReq
	if err := json.Unmarshal([]byte(`{"reasoning":{"effort":"low"}}`), &rr); err != nil {
		t.Fatal(err)
	}
	if ts, _ := srv.resolveThink(rr.ThinkRequest()); ts.Effort != "low" {
		t.Errorf("the Responses API's reasoning.effort did not reach the resolution: %+v", ts)
	}
}

// templateFor: the effort lands in gpt-oss's system block and in no other model's prompt.
func TestTemplateFor_reasoningEffort(t *testing.T) {
	turns := []chat.Turn{{Role: "user", Content: "Hi"}}
	oss := &loadedModel{modelIdentity: modelIdentity{tmpl: chat.Harmony()}}
	if got := oss.templateFor(thinkSettings{Effort: "low"}).Render("", turns); !strings.Contains(got, "Reasoning: low\n\n") {
		t.Errorf("gpt-oss prompt with effort low:\n%s", got)
	}
	if got := oss.templateFor(thinkSettings{}).Render("", turns); !strings.Contains(got, "Reasoning: medium\n\n") {
		t.Errorf("no effort asked for: the template's own default (medium) must stand:\n%s", got)
	}
	// The effort survives -thinking off / on alongside it.
	if got := oss.templateFor(thinkSettings{Effort: "high", Explicit: true, Mode: chat.ThinkOff}).Render("", turns); !strings.Contains(got, "Reasoning: high\n\n") {
		t.Errorf("effort lost when the request also chose a thinking mode:\n%s", got)
	}
	for _, tm := range []*chat.Template{chat.ChatML(), chat.Llama3()} {
		other := &loadedModel{modelIdentity: modelIdentity{tmpl: tm}}
		if a, b := other.templateFor(thinkSettings{Effort: "high"}).Render("", turns), tm.Render("", turns); a != b {
			t.Errorf("%s: a reasoning_effort moved a non-gpt-oss prompt:\n%s\nvs\n%s", tm.Name(), a, b)
		}
	}
	if got := (&loadedModel{}).templateFor(thinkSettings{Effort: "high"}); got != nil {
		t.Error("a model with no template stays template-less")
	}
}

// settleCalls: where a finished turn's tool calls are read from. A gpt-oss call is a message the router takes out of the answer text, so
// it has to be asked; with no router (-reasoning-format none) the buffer is the raw reply and the template's parser reads it; and every
// other family's calls are in the buffer exactly as before.
func TestSettleCalls_harmony(t *testing.T) {
	tools := []chat.Tool{{Name: "get_weather", Parameters: json.RawMessage(`{"type":"object"}`)}}
	call := `<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"city": "Paris"}`
	feed := func(reply string, ts thinkSettings) (raw string, th *thinkOut) {
		th = newThinkOut(chat.Harmony(), nil, ts, func(string) {})
		var b strings.Builder
		for i := 0; i < len(reply); i += 6 { // token-sized pieces
			b.WriteString(th.Feed(reply[i:min(i+6, len(reply))]))
		}
		b.WriteString(th.Finish())
		return b.String(), th
	}
	ts := thinkSettings{Mode: chat.ThinkTemplate, Format: rfSplit}

	// With the router: the buffered text has no call in it, the router does.
	reply := "<|channel|>analysis<|message|>need the weather<|end|><|start|>assistant" + call
	raw, th := feed(reply, ts)
	if raw != "" {
		t.Fatalf("setup: the call leaked into the buffered text: %q", raw)
	}
	calls, lead, _ := settleCalls(chat.Harmony(), raw, tools, th)
	if len(calls) != 1 || calls[0].Name != "get_weather" || string(calls[0].Arguments) != `{"city":"Paris"}` || lead != "" {
		t.Errorf("router path: calls=%+v lead=%q", calls, lead)
	}

	// A preamble before the call is the prose, trimmed as every parser trims it.
	raw, th = feed("<|channel|>commentary<|message|>Let me check.\n<|end|><|start|>assistant"+call, ts)
	if calls, lead, _ = settleCalls(chat.Harmony(), raw, tools, th); len(calls) != 1 || lead != "Let me check." {
		t.Errorf("preamble path: calls=%+v lead=%q", calls, lead)
	}

	// No router (-reasoning-format none): the buffer is the raw reply and the template's own parser reads the call out of it.
	if calls, lead, _ = settleCalls(chat.Harmony(), reply, tools, nil); len(calls) != 1 || calls[0].Name != "get_weather" {
		t.Errorf("raw path: calls=%+v lead=%q", calls, lead)
	}

	// A prose answer: no calls, the text as it is.
	raw, th = feed("<|channel|>analysis<|message|>t<|end|><|start|>assistant<|channel|>final<|message|>It is 18C.", ts)
	if calls, lead, _ = settleCalls(chat.Harmony(), raw, tools, th); len(calls) != 0 || lead != "It is 18C." {
		t.Errorf("prose path: calls=%+v lead=%q", calls, lead)
	}

	// Another family is untouched: its call is in the buffer, and a router (or none) changes nothing.
	chatml := "Sure.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>"
	if calls, lead, _ = settleCalls(chat.ChatML(), chatml, tools, nil); len(calls) != 1 || calls[0].Name != "get_weather" || lead != "Sure." {
		t.Errorf("chatml: calls=%+v lead=%q", calls, lead)
	}
	if (*thinkOut)(nil).ToolCalls() != nil {
		t.Error("a nil router has no calls")
	}
}

// TestApplyBudget_harmonyMustCallOpensTheCall: on a post-checked must-call turn (gpt-oss when its tools do not compile to a grammar), the
// budget's forced close opens a commentary call, exactly the tokenizer's encoding of
// `<|end|><|start|>assistant<|channel|>commentary to=functions.`. The plain budget's close forces the final channel, in which
// no call can be written, so a long reasoning turned every such call into the post-check's error. A turn that may answer in
// prose keeps the final close.
func TestApplyBudget_harmonyMustCallOpensTheCall(t *testing.T) {
	srv := &server{}
	tk, vocab := harmonyTokenizer(t)
	lm := &loadedModel{modelIdentity: modelIdentity{tk: tk}}
	forced := func(gr genRequest) []int {
		t.Helper()
		srv.applyBudget(lm, &gr, chat.Harmony(), nil, thinkSettings{})
		if gr.sp.LogitProcessor == nil {
			t.Fatal("no budget processor")
		}
		g := []int{vocab["<|channel|>"], vocab["analysis"], vocab["<|message|>"]}
		var out []int
		for len(g) < gr.maxTokens {
			logits := make([]float32, len(vocab))
			gr.sp.LogitProcessor(g, logits)
			next, finite := vocab["a"], 0
			for id, v := range logits {
				if v == 0 {
					next, finite = id, finite+1
				}
			}
			if finite == 1 {
				out = append(out, next)
			} else {
				next = vocab["a"]
			}
			g = append(g, next)
		}
		return out
	}
	dec := func(ids []int) string {
		t.Helper()
		s, err := tk.Decode(ids)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	// Checked without the encoder the code uses: the protocol words by their vocabulary ids, the recipient text by decoding it.
	got := forced(genRequest{maxTokens: 160, callPostCheck: true})
	head := []int{vocab["<|end|>"], vocab["<|start|>"], vocab["assistant"], vocab["<|channel|>"]}
	if len(got) <= len(head) || !slices.Equal(got[:len(head)], head) || dec(got[len(head):]) != "commentary to=functions." {
		t.Errorf("a must-call turn's budget forced %v (tail %q), want %v then the text \"commentary to=functions.\"", got, dec(got[min(len(head), len(got)):]), head)
	}
	final := []int{vocab["<|end|>"], vocab["<|start|>"], vocab["assistant"], vocab["<|channel|>"], vocab["final"], vocab["<|message|>"]}
	if got := forced(genRequest{maxTokens: 160}); !slices.Equal(got, final) {
		t.Errorf("a turn that may answer in prose forced %v, want the final close %v", got, final)
	}
}

// TestForcedCall_harmonyBudgetCloseParsesAsACall: what the must-call budget forces, followed by the tool's name and arguments as
// the model writes them, is a tool call to the post-check. The scripted reply opens with an analysis message and continues
// through the budget's own forced text (decoded from its ids, so the two cannot drift apart); the chat route must return the
// call, streamed or not, and not the post-check's error.
func TestForcedCall_harmonyBudgetCloseParsesAsACall(t *testing.T) {
	srv := &server{}
	tk, vocab := harmonyTokenizer(t)
	gr := genRequest{maxTokens: 160, callPostCheck: true}
	srv.applyBudget(&loadedModel{modelIdentity: modelIdentity{tk: tk}}, &gr, chat.Harmony(), nil, thinkSettings{})
	g := []int{vocab["<|channel|>"], vocab["analysis"], vocab["<|message|>"]}
	var forcedIDs []int
	for len(g) < gr.maxTokens {
		logits := make([]float32, len(vocab))
		gr.sp.LogitProcessor(g, logits)
		next, finite := vocab["a"], 0
		for id, v := range logits {
			if v == 0 {
				next, finite = id, finite+1
			}
		}
		if finite != 1 {
			next = vocab["a"]
		} else {
			forcedIDs = append(forcedIDs, next)
		}
		g = append(g, next)
	}
	forced, err := tk.Decode(forcedIDs)
	if err != nil {
		t.Fatal(err)
	}
	if forced != "<|end|><|start|>assistant<|channel|>commentary to=functions." {
		t.Fatalf("the budget forced %q", forced)
	}
	reply := "<|channel|>analysis<|message|>I will read calc.go." + forced + execTool.Name + ` <|constrain|>json<|message|>{"cmd":"cat calc.go"}`
	called := postCheckServer(t, chat.Harmony(), reply)
	for _, stream := range []bool{false, true} {
		code, body := postRaw(t, called.URL+"/v1/chat/completions", mustCallRequest("/v1/chat/completions", stream, true))
		if code != http.StatusOK || !strings.Contains(body, execTool.Name) || !strings.Contains(body, "cat calc.go") || strings.Contains(body, "answered without one") {
			t.Errorf("stream=%v: the budget's close then a call: %d %s; want the exec_command call", stream, code, body)
		}
	}
}
