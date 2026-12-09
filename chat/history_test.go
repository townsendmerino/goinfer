package chat

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type histCase struct {
	Name     string            `json:"name"`
	Tools    bool              `json:"tools"`
	Messages []json.RawMessage `json:"messages"`
	Prompts  map[string]string `json:"prompts"`
}
type histGolden struct {
	Checkpoint   string     `json:"checkpoint"`
	ChatTemplate string     `json:"chat_template"`
	Cases        []histCase `json:"cases"`
}

func loadHistGoldens(t *testing.T) []histGolden {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "chat_think_goldens", "think_history.json"))
	if err != nil {
		t.Fatal(err)
	}
	var gs []histGolden
	if err := json.Unmarshal(raw, &gs); err != nil {
		t.Fatal(err)
	}
	if len(gs) != 4 {
		t.Fatalf("expected the four pinned checkpoints, got %d", len(gs))
	}
	return gs
}

// goldenTurns converts an HF-shaped message list into Turns the way serve does: reasoning from reasoning_content or reasoning,
// tool calls as ToolCalls, a tool message carrying its function name.
func goldenTurns(t *testing.T, msgs []json.RawMessage) []Turn {
	t.Helper()
	var turns []Turn
	for _, raw := range msgs {
		var m struct {
			Role             string `json:"role"`
			Content          string `json:"content"`
			ReasoningContent string `json:"reasoning_content"`
			Reasoning        string `json:"reasoning"`
			Name             string `json:"name"`
			ToolCallID       string `json:"tool_call_id"`
			ToolCalls        []struct {
				ID       string `json:"id"`
				Function struct {
					Name      string          `json:"name"`
					Arguments json.RawMessage `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		}
		if err := json.Unmarshal(raw, &m); err != nil {
			t.Fatal(err)
		}
		tu := Turn{Role: m.Role, Content: m.Content, ToolName: m.Name, ToolCallID: m.ToolCallID}
		tu.Reasoning = m.ReasoningContent
		if tu.Reasoning == "" {
			tu.Reasoning = m.Reasoning
		}
		for _, c := range m.ToolCalls {
			tu.ToolCalls = append(tu.ToolCalls, ToolCall{ID: c.ID, Name: c.Function.Name, Arguments: c.Function.Arguments})
		}
		turns = append(turns, tu)
	}
	return turns
}

// afterSystemTurn drops the system turn (the tools preamble: its JSON key order and spacing are goinfer's own, checked
// structurally elsewhere — TestRenderTools_declarations) and leaves the conversation.
func afterSystemTurn(s string) string {
	if _, after, ok := strings.Cut(s, "<|im_end|>\n"); ok {
		return after
	}
	return s
}

// compactToolCalls rewrites the JSON inside every <tool_call>\n…\n</tool_call> compactly, so a Hermes-JSON call compares
// structurally (goinfer and Jinja's tojson differ in spacing) while everything around it compares byte for byte.
func compactToolCalls(s string) string {
	const open, closing = "<tool_call>\n", "\n</tool_call>"
	var out strings.Builder
	for {
		i := strings.Index(s, open)
		if i < 0 {
			out.WriteString(s)
			return out.String()
		}
		j := strings.Index(s[i:], closing)
		if j < 0 {
			out.WriteString(s)
			return out.String()
		}
		out.WriteString(s[:i+len(open)])
		body := s[i+len(open) : i+j]
		var buf bytes.Buffer
		if json.Compact(&buf, []byte(body)) == nil {
			out.WriteString(buf.String())
		} else {
			out.WriteString(body)
		}
		s = s[i+j:]
	}
}

// assistantThroughFirstCall returns the first assistant turn up to its first <tool_call>, trailing newlines trimmed: the part
// of a Qwen3.5 tool-loop prompt that is comparable with goinfer's (its call syntax is XML there, Hermes JSON here, and the
// newlines before the call differ with it — a separate gap).
func assistantThroughFirstCall(s string) string {
	i := strings.Index(s, "<|im_start|>assistant\n")
	if i < 0 {
		return ""
	}
	j := strings.Index(s[i:], "<tool_call>")
	if j < 0 {
		return s[i:]
	}
	return strings.TrimRight(s[i:i+j], "\n")
}

var histMode = map[string]ThinkMode{"unset": ThinkTemplate, "false": ThinkOff, "true": ThinkOn}

// TestThinkHistory_matchHF pins the HISTORY rule per checkpoint: every conversation the generator made, in every thinking mode
// (the rule does not depend on it), renders byte for byte what HuggingFace renders from the real template — assistant turns
// before the last user query stripped of reasoning, those after it carrying it, tags in content extracted the way the template
// does. Qwen3.5 tool loops are compared through the first call only; Gemma 4's consecutive-assistant-turn and text-with-call
// case is not modelled by goinfer's Gemma tool renderer (pre-existing, unrelated to reasoning) and is skipped, named.
func TestThinkHistory_matchHF(t *testing.T) {
	ran, skipped := 0, 0
	for _, g := range loadHistGoldens(t) {
		tmpl, err := Detect(Meta{ChatTemplate: g.ChatTemplate})
		if err != nil {
			t.Fatal(err)
		}
		if tmpl.Reasoning() == nil || tmpl.Reasoning().Hist == histNone {
			t.Fatalf("%s: the history rule was not recognised from its real template", g.Checkpoint)
		}
		for _, c := range g.Cases {
			turns := goldenTurns(t, c.Messages)
			gemma := strings.HasPrefix(g.Checkpoint, "gemma-4")
			for mode, want := range c.Prompts {
				// The default format (auto), which for canonical Gemma 4 IS the template's own order (adopted: docs/measurements/gemma4-tool-
				// text-order-2026-09-30/), so every case matches; then — for Gemma 4 with tools — an explicit `template` (the same) and an
				// explicit `hermes` (goinfer's earlier order, which differs from the template's on the cases in gemmaOwnOrderDiffers).
				formats := []ToolFormat{ToolFormatAuto}
				if gemma && c.Tools {
					formats = append(formats, ToolFormatHermes, ToolFormatTemplate)
				}
				for _, f := range formats {
					if f == ToolFormatHermes && gemma && c.Tools && gemmaOwnOrderDiffers[c.Name] {
						skipped++
						continue
					}
					if strings.HasPrefix(g.Checkpoint, "qwen3") && qwenPrefixStableDiffers[c.Name] {
						skipped++
						continue
					}
					tm := tmpl.WithToolFormat(f).WithThinking(histMode[mode])
					var got string
					if c.Tools {
						got = tm.RenderTools("", turns, goldenTools)
					} else {
						got = tm.Render("", turns)
					}
					w := want
					switch {
					case c.Tools && strings.HasPrefix(g.Checkpoint, "qwen3.5"):
						// Qwen3.5's calls are XML in its template and JSON here (compared through the first call only); the run of tool-result
						// blocks after a call is the same text in both, including how consecutive results are grouped.
						if gr, wr := toolResponseRun(got), toolResponseRun(w); gr != wr {
							t.Errorf("%s / %s / enable_thinking=%s: tool results differ:\n got %q\nwant %q", g.Checkpoint, c.Name, mode, gr, wr)
						}
						got, w = assistantThroughFirstCall(got), assistantThroughFirstCall(w)
					case c.Tools && strings.HasPrefix(g.Checkpoint, "qwen3"):
						got, w = compactToolCalls(afterSystemTurn(got)), compactToolCalls(afterSystemTurn(w))
					}
					ran++
					if got != w {
						t.Errorf("%s / %s / enable_thinking=%s / tool format %v:\n got %q\nwant %q", g.Checkpoint, c.Name, mode, f, got, w)
					}
				}
			}
		}
	}
	t.Logf("%d prompts compared against HF (%d skipped: `-tool-format hermes` on the Gemma cases where its earlier order differs from the template's)", ran, skipped)
	if ran < 100 {
		t.Fatalf("only %d prompts compared; the gate is not covering the goldens", ran)
	}
}

// gemmaOwnOrderDiffers names the Gemma 4 tool conversations on which goinfer's earlier rendering (`-tool-format hermes`) is not the
// template's — the default (auto) is the template's: it writes an assistant message's text BEFORE its calls and leaves the turn open for the model to continue, where the canonical
// template writes the text after the results and closes the turn, and it does not append `<|tool_response>` to a call with no result yet.
// The template format (`-tool-format template`) matches every one of them, which is what this list is the exception to.
var gemmaOwnOrderDiffers = map[string]bool{
	"tool_loop_text": true, "text_then_user": true, "text_then_answer": true, "text_parallel": true,
	"text_noreason": true, "text_sequential": true, "call_pending": true, "call_unanswered_then_assistant": true,
}

// withQwenHistoryBlocks is an HF-rendered Qwen3 / Qwen3.5 prompt with the empty think block added to every history assistant
// turn that has none, as goinfer renders it when the generation prompt writes the block (chatcore.QwenAssistant; see
// qwenPromptWritesBlock). The generation prompt at the end is left as it is.
func withQwenHistoryBlocks(s string) string {
	const head, block = "<|im_start|>assistant\n", "<think>\n\n</think>\n\n"
	end := strings.LastIndex(s, head)
	if end < 0 {
		return s
	}
	var b strings.Builder
	rest := s[:end]
	for {
		i := strings.Index(rest, head)
		if i < 0 {
			b.WriteString(rest)
			break
		}
		b.WriteString(rest[:i+len(head)])
		rest = rest[i+len(head):]
		if !strings.HasPrefix(rest, "<think>") {
			b.WriteString(block)
		}
	}
	return b.String() + s[end:]
}

// qwenPromptWritesBlock reports whether ckpt's generation prompt in mode m writes the think block, so goinfer's history keeps
// an empty one on every assistant turn: always on Qwen3.5, with thinking off on Qwen3.
func qwenPromptWritesBlock(tm *Template, ckpt string) bool {
	on, _ := tm.Reasoning().EffectiveOn(tm.ThinkMode())
	return strings.HasPrefix(ckpt, "qwen3.5") || (strings.HasPrefix(ckpt, "qwen3") && !on)
}

// qwenPrefixStableDiffers names the Qwen3 / Qwen3.5 history cases where goinfer deliberately diverges from HF's
// idx > LastQueryIndex(turns) rule so that appending a new user turn never mutates earlier turns and breaks KV
// prefix reuse (for both thinking-off empty blocks and thinking-on non-empty reasoning). TestQwen35AndQwen3_prefixStableAcrossNewUserTurn
// pins the prefix-stability invariant on these shapes directly.
var qwenPrefixStableDiffers = map[string]bool{
	"old_turn": true, "tags_old": true, "text_then_user": true, "tool_loop_old": true,
	"after_query_noreason": true, "call_unanswered_then_assistant": true, "text_noreason": true, "two_after_first_noreason": true,
}

// ThinkAsIs is the pre-thinking bytes: replayed reasoning must change nothing under it, for every case, text and tool paths.
func TestThinkHistory_asIsIgnoresReasoning(t *testing.T) {
	for _, g := range loadHistGoldens(t) {
		tmpl, _ := Detect(Meta{ChatTemplate: g.ChatTemplate})
		for _, c := range g.Cases {
			turns := goldenTurns(t, c.Messages)
			bare := make([]Turn, len(turns))
			copy(bare, turns)
			for i := range bare {
				bare[i].Reasoning = ""
			}
			asis := tmpl.WithThinking(ThinkAsIs)
			var with, without string
			if c.Tools {
				with, without = asis.RenderTools("", turns, goldenTools), asis.RenderTools("", bare, goldenTools)
			} else {
				with, without = asis.Render("", turns), asis.Render("", bare)
			}
			if with != without {
				t.Errorf("%s / %s: -thinking asis changed with replayed reasoning:\n with    %q\n without %q", g.Checkpoint, c.Name, with, without)
			}
		}
	}
}

// The ToolLoop marker: a user turn that only accompanies tool results (an Anthropic client's reminder text in the same message
// as a tool_result) is not a new query, so the turns before it keep their reasoning; without the marker they would lose it on
// the very turn after the first tool result — exactly the turns the rule exists to keep.
func TestThinkHistory_toolLoopUserTurnIsNotAQuery(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "testdata", "chat_think_goldens", "mellum21_think_history.json"))
	if err != nil {
		t.Fatalf("read mellum21 golden: %v", err)
	}
	var gs []histGolden
	if err := json.Unmarshal(raw, &gs); err != nil || len(gs) == 0 {
		t.Fatalf("parse mellum21 golden: %v", err)
	}
	tmpl, err := Detect(Meta{ChatTemplate: gs[0].ChatTemplate})
	if err != nil {
		t.Fatalf("detect mellum21: %v", err)
	}
	turns := []Turn{
		{Role: "user", Content: "Weather?"},
		{Role: "assistant", Content: "", Reasoning: "need the weather", ToolCalls: []ToolCall{{Name: "get_weather", Arguments: json.RawMessage(`{"city":"Paris"}`)}}},
		{Role: "tool", Content: "18C", ToolName: "get_weather"},
		{Role: "user", Content: "<system-reminder>stay brief</system-reminder>"},
	}
	plain := tmpl.WithThinking(ThinkTemplate).RenderTools("", turns, goldenTools)
	if strings.Contains(plain, "need the weather") {
		t.Fatal("setup: without the marker the trailing user turn is a query, so the earlier reasoning must be stripped")
	}
	turns[3].ToolLoop = true
	marked := tmpl.WithThinking(ThinkTemplate).RenderTools("", turns, goldenTools)
	if !strings.Contains(marked, "<think>\nneed the weather\n</think>") {
		t.Fatalf("with the marker the reasoning must be kept, got %q", marked)
	}
	if !strings.Contains(marked, "<|im_start|>user\n<system-reminder>stay brief</system-reminder>") {
		t.Fatalf("the reminder text itself must still be rendered as a user turn, got %q", marked)
	}
}

// TestQwenHistory_eachRequestExtendsThePrevious pins G10 on Qwen3 and Qwen3.5: a request extends the previous one's prompt
// plus the reply the model generated after it, minus nothing, inside a tool loop and at a new user question, in both thinking
// modes. For each consecutive pair it checks that the history before the reply is unchanged, that the reply renders with the
// think block the model generated ("<think>\n" + reasoning + "\n</think>\n\n"; with no reasoning, the empty block when the
// generation prompt writes the block and none when it leaves it to the model, as Qwen3's thinking-on prompt does), and that
// the previous generation prompt's own tail is the start of that block, so the KV holding prompt and reply is a prefix of the
// next prompt. A thinking-on reply whose reasoning the client does not send back keeps the whole prompt, losing only the reply.
func TestQwenHistory_eachRequestExtendsThePrevious(t *testing.T) {
	call := func(city string) []ToolCall {
		return []ToolCall{{Name: "get_weather", Arguments: json.RawMessage(`{"city":"` + city + `"}`)}}
	}
	for _, ckpt := range []string{"qwen3.5-0.8b", "qwen3.5-9b", "qwen3-4b"} {
		var tmpl *Template
		for _, g := range loadHistGoldens(t) {
			if g.Checkpoint == ckpt {
				tmpl, _ = Detect(Meta{ChatTemplate: g.ChatTemplate})
			}
		}
		if tmpl == nil {
			t.Fatalf("golden %s not found", ckpt)
		}
		for _, tc := range []struct {
			name     string
			mode     ThinkMode
			think    func(i int) string // the reasoning the model generated for reply i
			sentBack bool
		}{
			{"off", ThinkOff, func(int) string { return "" }, true},
			{"on", ThinkOn, func(i int) string { return fmt.Sprintf("step %d: decide what to do", i) }, true},
			{"on, empty reasoning", ThinkOn, func(int) string { return "" }, true},
			{"on, newline-only reasoning", ThinkOn, func(int) string { return "\n" }, true},
			{"on, reasoning not sent back", ThinkOn, func(i int) string { return fmt.Sprintf("step %d", i) }, false},
		} {
			for _, tf := range []ToolFormat{ToolFormatAuto, ToolFormatTemplate} {
				tm := tmpl.WithToolFormat(tf).WithThinking(tc.mode)
				replies := []Turn{
					{Role: "assistant", ToolCalls: call("Paris")},
					{Role: "assistant", ToolCalls: call("Rome")},
					{Role: "assistant", Content: "Paris 18C, Rome 24C."},
					{Role: "assistant", Content: "Rome is warmer."},
				}
				after := []Turn{{Role: "tool", Content: "18C", ToolName: "get_weather"}, {Role: "tool", Content: "24C", ToolName: "get_weather"},
					{Role: "user", Content: "Which is warmer?"}, {Role: "user", Content: "And Oslo?"}}
				turns := []Turn{{Role: "user", Content: "Weather in Paris and Rome?"}}
				for i, r := range replies {
					prev := tm.RenderTools("Be concise.", turns, goldenTools)
					start := strings.LastIndex(prev, "<|im_start|>assistant\n") + len("<|im_start|>assistant\n")
					genTail := prev[start:]
					if tc.sentBack {
						r.Reasoning = tc.think(i)
					}
					turns = append(turns, r, after[i])
					next := tm.RenderTools("Be concise.", turns, goldenTools)
					where := fmt.Sprintf("%s / %s / tool format %v / request %d", ckpt, tc.name, tf, i+2)
					if !strings.HasPrefix(next, prev[:start]) {
						t.Errorf("%s: the history before the reply changed", where)
						continue
					}
					reasoning := strings.TrimSpace(r.Reasoning)
					block := "<think>\n" + reasoning + "\n</think>\n\n"
					if reasoning == "" && !strings.HasPrefix(genTail, "<think>") {
						block = ""
					}
					if !strings.HasPrefix(block, genTail) {
						t.Errorf("%s: the generation prompt's tail %q is not the start of the reply's think block %q", where, genTail, block)
					}
					if block == "" && strings.HasPrefix(next[start:], "<think>") {
						t.Errorf("%s: the generation prompt leaves the block to the model and the reply has no reasoning, but it renders %q", where, next[start:min(len(next), start+40)])
					}
					if tc.sentBack && !strings.HasPrefix(next[start:], block) {
						t.Errorf("%s: the reply renders as %q, want it to start with the block the model generated, %q", where, next[start:min(len(next), start+60)], block)
					}
					if !tc.sentBack && !strings.HasPrefix(next, prev) {
						t.Errorf("%s: without its reasoning the reply must still keep the whole previous prompt", where)
					}
				}
			}
		}
	}
}

func TestSplitTagged(t *testing.T) {
	cases := []struct {
		in, wantR, wantC string
		ok               bool
	}{
		{"<think>\nplan\n</think>\n\nHello", "plan", "Hello", true},
		{"no tags here", "", "no tags here", false},
		{"plan only\n</think>\n\nHello", "plan only", "Hello", true},            // template opened the block in the prompt
		{"a<think>b</think>\nc</think>\n\nd", "b", "d", true},                   // first </think> ends the reasoning, the LAST one starts the content
		{"<think>\n\nspaced\n\n</think>\n\n\nAnswer", "spaced", "Answer", true}, // newlines around the reasoning are stripped
		{"<think>x</think>", "x", "", true},
	}
	for _, tc := range cases {
		r, c, ok := splitTagged(tc.in)
		if r != tc.wantR || c != tc.wantC || ok != tc.ok {
			t.Errorf("splitTagged(%q) = (%q, %q, %v), want (%q, %q, %v)", tc.in, r, c, ok, tc.wantR, tc.wantC, tc.ok)
		}
	}
}

func TestStripChannels(t *testing.T) {
	cases := map[string]string{
		"plain":                                  "plain",
		"<|channel>thought\nX\n<channel|>Final":  "Final",
		"  a <|channel>thought\nX<channel|> b  ": "a  b",
		"<|channel>thought\nX<channel|>One<|channel>thought\nY<channel|>Two": "OneTwo",
	}
	for in, want := range cases {
		if got := stripChannels(in); got != want {
			t.Errorf("stripChannels(%q) = %q, want %q", in, got, want)
		}
	}
}

// The generic Gemma 4 rendering — a template whose history handling goinfer did not recognise, or Gemma4() built bare — keeps a model turn
// per message, byte for byte as before the template's merge rule was followed. Only the managed path merges consecutive assistant
// messages; this pins that the other did not move.
func TestGemma4_genericPathKeepsATurnPerMessage(t *testing.T) {
	turns := []Turn{{Role: "user", Content: "Hi"}, {Role: "assistant", Content: "A"}, {Role: "assistant", Content: "B"}}
	got := Gemma4().Render("", turns)
	const want = "<bos><|turn>user\nHi<turn|>\n<|turn>model\nA<turn|>\n<|turn>model\nB<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
	if got != want {
		t.Errorf("generic rendering moved:\n got  %q\n want %q", got, want)
	}
}

// toolResponseRun returns the first run of tool-result blocks in a ChatML prompt: from the `<|im_start|>user` that opens it to the `<|im_end|>`
// that closes it — one turn holding every consecutive result — or "" when the prompt has none.
func toolResponseRun(s string) string {
	const open, end = "<|im_start|>user\n<tool_response>", "<|im_end|>\n"
	i := strings.Index(s, open)
	if i < 0 {
		return ""
	}
	j := strings.Index(s[i:], end)
	if j < 0 {
		return s[i:]
	}
	return s[i : i+j+len(end)]
}
