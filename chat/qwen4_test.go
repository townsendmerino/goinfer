package chat

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/tokenizer"
)

type qwen4ChatGolden struct {
	Cases []struct {
		Name     string `json:"name"`
		System   string `json:"system"`
		Effort   string `json:"effort"`
		ThinkOff bool   `json:"think_off"`
		Turns    []struct {
			Role       string `json:"role"`
			Content    string `json:"content"`
			Reasoning  string `json:"reasoning"`
			ToolCallID string `json:"tool_call_id"`
			ToolCalls  []struct {
				ID        string `json:"id"`
				Name      string `json:"name"`
				Arguments string `json:"arguments"`
			} `json:"tool_calls"`
		} `json:"turns"`
		Tools []struct {
			Function json.RawMessage `json:"function"`
		} `json:"tools"`
		// Error is the reference's refusal; such a case has no rendering.
		Error    string    `json:"error"`
		Rendered string    `json:"rendered"`
		Segments []Segment `json:"segments"`
		IDs      []int     `json:"ids"`
	} `json:"cases"`
}

// The golden and chat/testdata/qwen4_tokenizer_subset are written by chat/testdata/qwen4_chat_golden_gen.py from the
// checkpoint's encoding_qwen4.py and tiktoken.model; its docstring has the command. A new case goes in its CASES list.

func loadQwen4ChatGolden(t *testing.T) qwen4ChatGolden {
	t.Helper()
	raw, err := os.ReadFile("testdata/qwen4_chat_golden.json")
	if err != nil {
		t.Fatal(err)
	}
	var g qwen4ChatGolden
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	if len(g.Cases) == 0 {
		t.Fatal("qwen4_chat_golden.json has no cases")
	}
	return g
}

func (g qwen4ChatGolden) caseInputs(i int) (tmpl *Template, system string, turns []Turn, tools []Tool) {
	c := g.Cases[i]
	tmpl = Qwen4()
	if c.Effort != "" {
		tmpl = tmpl.WithReasoningEffort(c.Effort)
	}
	if c.ThinkOff {
		tmpl = tmpl.WithThinking(ThinkOff)
	}
	for _, tr := range c.Turns {
		turn := Turn{
			Role:       tr.Role,
			Content:    tr.Content,
			Reasoning:  tr.Reasoning,
			ToolCallID: tr.ToolCallID,
		}
		for _, tc := range tr.ToolCalls {
			turn.ToolCalls = append(turn.ToolCalls, ToolCall{
				ID:        tc.ID,
				Name:      tc.Name,
				Arguments: json.RawMessage(tc.Arguments),
			})
		}
		turns = append(turns, turn)
	}
	for _, tl := range c.Tools {
		var f struct {
			Name        string          `json:"name"`
			Description string          `json:"description"`
			Parameters  json.RawMessage `json:"parameters"`
		}
		if err := json.Unmarshal(tl.Function, &f); err != nil {
			panic(err)
		}
		tools = append(tools, Tool{Name: f.Name, Description: f.Description, Parameters: f.Parameters, Definition: tl.Function})
	}
	return tmpl, c.System, turns, tools
}

// render is what the encode path does with a golden case: CheckTurns, then the segments.
func (g qwen4ChatGolden) render(tm *Template, i int) ([]Segment, error) {
	_, sys, turns, tools := g.caseInputs(i)
	if err := tm.CheckTurns(turns); err != nil {
		return nil, err
	}
	if len(tools) > 0 {
		return tm.RenderToolsSegments(sys, turns, tools), nil
	}
	return tm.RenderSegments(sys, turns), nil
}

// checkRefusal reports whether case c is one the reference refuses, failing t unless err agrees.
func checkRefusal(t *testing.T, wantErr string, err error) bool {
	t.Helper()
	switch {
	case wantErr != "" && err == nil:
		t.Errorf("rendered a conversation the reference refuses (%s)", wantErr)
	case wantErr == "" && err != nil:
		t.Errorf("CheckTurns: %v", err)
	case err != nil && !errors.Is(err, ErrRefused):
		t.Errorf("CheckTurns error %v does not wrap ErrRefused", err)
	}
	return wantErr != "" || err != nil
}

// coalesceSpecial merges adjacent Special:true segments (which tokenize identically under
// allow_special=true) while keeping every Special:false data segment boundary intact.
func coalesceSpecial(segs []Segment) []Segment {
	var out []Segment
	for _, s := range segs {
		if s.Text == "" {
			continue
		}
		if len(out) > 0 && s.Special && out[len(out)-1].Special {
			out[len(out)-1].Text += s.Text
			continue
		}
		out = append(out, s)
	}
	return out
}

// TestQwen4Chat_matchesReferenceSegments verifies Qwen4()'s rendered text and segment boundaries
// (Special vs data, including anti-injection control-token spans) match encoding_qwen4.py on every
// golden case. Runs unconditionally in CI without external model files.
func TestQwen4Chat_matchesReferenceSegments(t *testing.T) {
	g := loadQwen4ChatGolden(t)
	for i, c := range g.Cases {
		t.Run(c.Name, func(t *testing.T) {
			tmpl, _, _, _ := g.caseInputs(i)
			gotSegs, err := g.render(tmpl, i)
			if checkRefusal(t, c.Error, err) {
				return
			}
			var rendered strings.Builder
			for _, s := range gotSegs {
				rendered.WriteString(s.Text)
			}
			if rendered.String() != c.Rendered {
				t.Errorf("rendered mismatch:\ngot : %q\nwant: %q", rendered.String(), c.Rendered)
			}
			gotC := coalesceSpecial(gotSegs)
			wantC := coalesceSpecial(c.Segments)
			if !slices.Equal(gotC, wantC) {
				t.Errorf("segments mismatch:\ngot : %#v\nwant: %#v", gotC, wantC)
			}
		})
	}
}

// TestQwen4Chat_detect verifies Qwen 4 is detected on compat Jinja and TokenizerClass (including
// when TokenizerClass is paired with a generic ChatTemplate) without stealing plain ChatML.
func TestQwen4Chat_detect(t *testing.T) {
	cases := []struct {
		name string
		meta Meta
		want string
	}{
		{
			name: "compat_jinja",
			meta: Meta{ChatTemplate: "{{- '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort + '.' -}}"},
			want: "qwen4",
		},
		{
			name: "qwen4_double_quotes",
			meta: Meta{ChatTemplate: `{{- "<|im_start|>system\n" + "Reasoning effort is set to " + effort + "." -}}`},
			want: "qwen4",
		},
		{
			name: "qwen4_tilde_other_variable",
			meta: Meta{ChatTemplate: `{{- '<|im_start|>system\n' ~ 'Reasoning effort is set to '~reasoning_effort~'.' -}}`},
			want: "qwen4",
		},
		{
			name: "qwen4_inline_expression",
			meta: Meta{ChatTemplate: "<|im_start|>system\nReasoning effort is set to {{ effort }}.<|im_end|>"},
			want: "qwen4",
		},
		{
			name: "qwen4_efforts_spelled_out",
			meta: Meta{ChatTemplate: "<|im_start|>system\n{% if e == 'low' %}Reasoning effort is set to low.{% else %}Reasoning effort is set to xhigh.{% endif %}<|im_end|>"},
			want: "qwen4",
		},
		{
			name: "qwen38_xhigh_sentence",
			meta: Meta{ChatTemplate: `{% set r = "Reasoning effort is set to xhigh. Please think carefully through the task." %}{{ "<|im_start|>system\n" ~ r }}`},
			want: "chatml",
		},
		{
			name: "qwen38_low_sentence",
			meta: Meta{ChatTemplate: `{% set r = 'Reasoning effort is set to low. Keep your thinking brief and focused.' %}{{ '<|im_start|>system\n' + r }}`},
			want: "chatml",
		},
		{
			name: "tokenizer_class_only",
			meta: Meta{TokenizerClass: "Qwen4Tokenizer"},
			want: "qwen4",
		},
		{
			name: "tokenizer_class_with_generic_template",
			meta: Meta{
				TokenizerClass: "Qwen4Tokenizer",
				ChatTemplate:   "{{- '<|im_start|>user\\n' + m.content + '<|im_end|>\\n' -}}",
			},
			want: "qwen4",
		},
		{
			name: "plain_chatml_stays_chatml",
			meta: Meta{ChatTemplate: "{{- '<|im_start|>user\\n' + m.content + '<|im_end|>\\n' -}}"},
			want: "chatml",
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			tm, err := Detect(c.meta)
			if err != nil {
				t.Fatalf("Detect error: %v", err)
			}
			if tm.Name() != c.want {
				t.Errorf("Detect().Name() = %q, want %q", tm.Name(), c.want)
			}
		})
	}
}

// TestQwen4Chat_detectReleasedTemplates separates released templates that both write "Reasoning effort is set to":
// Qwen3.8-27B's is ChatML and Qwen4-35B-A3B's is Qwen 4. The fixtures are the checkpoints' own files, line endings
// normalized to LF: Qwen/Qwen3.8-27B's chat_template.jinja, the template inside Unsloth's Qwen3.8-27B
// UD-Q4_K_M GGUF, and Qwen/Qwen4-35B-A3B's tokenizer-compat/chat_template.jinja.
func TestQwen4Chat_detectReleasedTemplates(t *testing.T) {
	for _, c := range []struct {
		file, want     string
		mediumRefused  bool
		systemsInPlace bool
	}{
		{file: "qwen38_27b_template.jinja", want: "chatml"},
		{file: "qwen38_27b_gguf_template.jinja", want: "chatml"},
		{file: "qwen4_35b_a3b_template.jinja", want: "qwen4", mediumRefused: true, systemsInPlace: true},
	} {
		t.Run(c.file, func(t *testing.T) {
			raw, err := os.ReadFile(filepath.Join("testdata", c.file))
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(string(raw), "Reasoning effort is set to ") {
				t.Fatal("the fixture no longer carries the phrase the two families share")
			}
			tm, err := Detect(Meta{ChatTemplate: string(raw)})
			if err != nil {
				t.Fatal(err)
			}
			if tm.Name() != c.want {
				t.Fatalf("Detect().Name() = %q, want %q", tm.Name(), c.want)
			}
			if err := tm.CheckReasoningEffort("medium"); (err != nil) != c.mediumRefused {
				t.Errorf("CheckReasoningEffort(medium) = %v, want refused %v", err, c.mediumRefused)
			}
			if got := tm.SystemTurnsInPlace(); got != c.systemsInPlace {
				t.Errorf("SystemTurnsInPlace() = %v, want %v", got, c.systemsInPlace)
			}
		})
	}
}

// TestQwen38Chat_rendersChatML holds Qwen3.8's prompts, for both released templates, to testdata/qwen38_chatml_golden.json:
// the ChatML text goinfer v0.27.0 wrote, by thinking mode. No reasoning effort changes it.
func TestQwen38Chat_rendersChatML(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("testdata", "qwen38_chatml_golden.json"))
	if err != nil {
		t.Fatal(err)
	}
	var golden map[string]struct {
		Render           string `json:"render"`
		RenderTools      string `json:"render_tools"`
		ThinkingPossible bool   `json:"thinking_possible"`
	}
	if err := json.Unmarshal(raw, &golden); err != nil {
		t.Fatal(err)
	}
	tools := []Tool{{Name: "w", Description: "d", Parameters: json.RawMessage(`{"type":"object","properties":{"a":{"type":"string"}}}`)}}
	turns := []Turn{
		{Role: "user", Content: "u"},
		{Role: "assistant", Content: "a", Reasoning: "r"},
		{Role: "system", Content: "late"},
		{Role: "user", Content: "v"},
	}
	for _, file := range []string{"qwen38_27b_template.jinja", "qwen38_27b_gguf_template.jinja"} {
		src, err := os.ReadFile(filepath.Join("testdata", file))
		if err != nil {
			t.Fatal(err)
		}
		tm, err := Detect(Meta{ChatTemplate: string(src)})
		if err != nil {
			t.Fatal(err)
		}
		for _, mode := range []ThinkMode{ThinkTemplate, ThinkOn, ThinkOff} {
			want, ok := golden[mode.String()]
			if !ok {
				t.Fatalf("no golden for thinking mode %v", mode)
			}
			for _, effort := range []string{"", "low", "medium", "high", "xhigh", "off"} {
				x := tm.WithReasoningEffort(effort).WithThinking(mode)
				if got := x.Render("s", turns); got != want.Render {
					t.Errorf("%s effort %q thinking %v: Render\n got %q\nwant %q", file, effort, mode, got, want.Render)
				}
				if got := x.RenderTools("s", turns, tools); got != want.RenderTools {
					t.Errorf("%s effort %q thinking %v: RenderTools\n got %q\nwant %q", file, effort, mode, got, want.RenderTools)
				}
				if got := x.ThinkingPossible(); got != want.ThinkingPossible {
					t.Errorf("%s effort %q thinking %v: ThinkingPossible = %v", file, effort, mode, got)
				}
			}
		}
	}
}

// TestQwen4Chat_thinkingToolsAndPrefixStability verifies thinking/effort conflict policy,
// SplitThink, schema-typed and truncated XML tool parsing, and prefix stability across turns.
func TestQwen4Chat_thinkingToolsAndPrefixStability(t *testing.T) {
	tm := Qwen4()
	if !tm.SupportsTools() || !tm.ThinkingPossible() || !tm.PromptOpensThink() {
		t.Fatalf("default Qwen4: SupportsTools=%v ThinkingPossible=%v PromptOpensThink=%v, want all true",
			tm.SupportsTools(), tm.ThinkingPossible(), tm.PromptOpensThink())
	}
	if opener, ok := tm.ToolCallOpener(); !ok || opener != "<tool_call>" {
		t.Errorf("ToolCallOpener() = %q, %v; want <tool_call>, true", opener, ok)
	}

	// Conflict policy: ThinkOff overrides any explicit effort; ThinkOn overrides effort "off" to "high".
	off := tm.WithReasoningEffort("low").WithThinking(ThinkOff)
	if off.ThinkingPossible() || off.PromptOpensThink() {
		t.Errorf("low+ThinkOff: ThinkingPossible=%v PromptOpensThink=%v, want false", off.ThinkingPossible(), off.PromptOpensThink())
	}
	effOff := tm.WithReasoningEffort("off")
	if effOff.ThinkingPossible() || effOff.PromptOpensThink() {
		t.Errorf("effort=off: ThinkingPossible=%v PromptOpensThink=%v, want false", effOff.ThinkingPossible(), effOff.PromptOpensThink())
	}
	if backOn := effOff.WithThinking(ThinkOn); !backOn.ThinkingPossible() || !backOn.PromptOpensThink() {
		t.Errorf("effort=off then ThinkOn: want thinking re-enabled")
	}
	// Unknown effort is ignored without changing the template.
	if got := tm.WithReasoningEffort("medium"); got != tm {
		t.Errorf("WithReasoningEffort(medium) changed Qwen4 template")
	}

	// SplitThink: default prompt opens <think>, so reply starts inside reasoning.
	r, c := tm.SplitThink("checking weather</think>It is sunny.")
	if r != "checking weather" || c != "It is sunny." {
		t.Errorf("SplitThink(on) = (%q, %q), want (checking weather, It is sunny.)", r, c)
	}
	rOff, cOff := off.SplitThink("Direct answer.")
	if rOff != "" || cOff != "Direct answer." {
		t.Errorf("SplitThink(off) = (%q, %q), want ('', Direct answer.)", rOff, cOff)
	}

	// ParseToolCallsFor preserves string schema types like "75001" while parsing integers/booleans.
	tools := []Tool{
		{
			Name:       "lookup",
			Parameters: json.RawMessage(`{"type":"object","properties":{"zip":{"type":"string"},"limit":{"type":"integer"}}}`),
		},
	}
	reply := "Looking up.\n<tool_call>\n<function=lookup>\n<parameter=zip>\n75001\n</parameter>\n<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call>"
	calls, lead := tm.ParseToolCallsFor(reply, tools)
	if lead != "Looking up." || len(calls) != 1 || calls[0].Name != "lookup" {
		t.Fatalf("ParseToolCallsFor = calls=%+v lead=%q", calls, lead)
	}
	if got, want := string(calls[0].Arguments), `{"zip":"75001","limit":5}`; got != want {
		t.Errorf("Arguments = %s, want %s", got, want)
	}

	// Truncated tool call missing </tool_call> must not be returned as a valid call.
	truncated := "Lead\n<tool_call>\n<function=lookup>\n<parameter=zip>\n75001\n</parameter>\n</function>\n"
	if tCalls, tLead := tm.ParseToolCallsFor(truncated, tools); len(tCalls) != 0 || tLead != "Lead" {
		t.Errorf("truncated call = calls=%+v lead=%q, want 0 calls and lead=Lead", tCalls, tLead)
	}

	// Prefix stability: Render(turns) is a strict string prefix of Render(turns + assistant reply),
	// and GenerationTail is empty, for both thinking on and thinking off.
	turns := []Turn{{Role: "user", Content: "Hi"}}
	nextOn := append(slices.Clone(turns), Turn{Role: "assistant", Reasoning: "plan", Content: "hello"}, Turn{Role: "user", Content: "next"})
	if p1, p2 := tm.Render("Sys", turns), tm.Render("Sys", nextOn); !strings.HasPrefix(p2, p1) {
		t.Errorf("thinking-on prompt is not a prefix of the next turn:\np1=%q\np2=%q", p1, p2)
	}
	if tail := tm.GenerationTail("Sys", turns); tail != "" {
		t.Errorf("GenerationTail(on) = %q, want empty", tail)
	}
	nextOff := append(slices.Clone(turns), Turn{Role: "assistant", Content: "hello"}, Turn{Role: "user", Content: "next"})
	if p1, p2 := off.Render("Sys", turns), off.Render("Sys", nextOff); !strings.HasPrefix(p2, p1) {
		t.Errorf("thinking-off prompt is not a prefix of the next turn:\np1=%q\np2=%q", p1, p2)
	}
	if tail := off.GenerationTail("Sys", turns); tail != "" {
		t.Errorf("GenerationTail(off) = %q, want empty", tail)
	}
}

func firstDiffInt(a, b []int) int {
	n := min(len(a), len(b))
	for i := range n {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}

func testQwen4ChatTokenIDs(t *testing.T, label, path string) {
	t.Helper()
	if _, err := os.Stat(path); errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no Qwen 4 %s at %s (set GOINFER_MODELS_DIR)", label, path)
	}
	tk, err := tokenizer.Load(path)
	if err != nil {
		t.Fatalf("tokenizer.Load(%s): %v", path, err)
	}
	detected, err := DetectFor(tk)
	if err != nil {
		t.Fatalf("DetectFor(%s): %v", label, err)
	}
	if detected.Name() != "qwen4" {
		t.Fatalf("DetectFor(%s).Name() = %q, want qwen4", label, detected.Name())
	}
	g := loadQwen4ChatGolden(t)
	checkQwen4GoldenIDs(t, tk, detected, g)
}

// checkQwen4GoldenIDs encodes every golden case rendered from base (with the case's effort and thinking mode) with tk and
// compares the token ids to encoding_qwen4.py's.
func checkQwen4GoldenIDs(t *testing.T, tk *tokenizer.Tokenizer, base *Template, g qwen4ChatGolden) {
	t.Helper()
	for i, c := range g.Cases {
		t.Run(c.Name, func(t *testing.T) {
			tm := base
			if c.Effort != "" {
				tm = tm.WithReasoningEffort(c.Effort)
			}
			if c.ThinkOff {
				tm = tm.WithThinking(ThinkOff)
			}
			segs, err := g.render(tm, i)
			if checkRefusal(t, c.Error, err) {
				return
			}
			got, err := tk.EncodeSegments(segs, false)
			if err != nil {
				t.Fatalf("EncodeSegments: %v", err)
			}
			if !slices.Equal(got, c.IDs) {
				idx := firstDiffInt(got, c.IDs)
				t.Errorf("token IDs differ at index %d (got %d tokens, want %d)", idx, len(got), len(c.IDs))
			}
		})
	}
}

// TestQwen4Chat_subsetTokenIDs checks the golden's token ids in CI, with no model: the tokenizer is the checkpoint's
// tiktoken.model cut to the ranks the golden's text can reach (qwen4_chat_golden_gen.py), loaded through tokenizer.Load
// and prepared by Qwen4() as DetectFor prepares a full one. The cut drops tokenizer_class, so detection is
// TestQwen4Chat_detect's and the real-model tests' to check.
func TestQwen4Chat_subsetTokenIDs(t *testing.T) {
	tk, err := tokenizer.Load("testdata/qwen4_tokenizer_subset")
	if err != nil {
		t.Fatal(err)
	}
	tm := Qwen4()
	tm.PrepareTokenizer(tk)
	checkQwen4GoldenIDs(t, tk, tm, loadQwen4ChatGolden(t))
}

// TestQwen4Chat_realGGUF_tokenIDs verifies DetectFor on Qwen 4 GGUF shard 1 produces token IDs
// identical to encoding_qwen4.py + tiktoken on every golden case.
func TestQwen4Chat_realGGUF_tokenIDs(t *testing.T) {
	testQwen4ChatTokenIDs(t, "GGUF", modelPath("qwen4-35b-a3b-q4_k_m-gguf/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"))
}

// TestQwen4Chat_realSafetensors_tokenIDs verifies DetectFor on Qwen 4 safetensors (tiktoken.model)
// produces token IDs identical to encoding_qwen4.py + tiktoken on every golden case.
func TestQwen4Chat_realSafetensors_tokenIDs(t *testing.T) {
	testQwen4ChatTokenIDs(t, "safetensors", modelPath("qwen4-35b-a3b"))
}
