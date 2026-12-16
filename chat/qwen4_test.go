package chat

import (
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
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
			Function struct {
				Name        string          `json:"name"`
				Description string          `json:"description"`
				Parameters  json.RawMessage `json:"parameters"`
			} `json:"function"`
		} `json:"tools"`
		Rendered string `json:"rendered"`
		IDs      []int  `json:"ids"`
	} `json:"cases"`
}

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
		tools = append(tools, Tool{
			Name:        tl.Function.Name,
			Description: tl.Function.Description,
			Parameters:  tl.Function.Parameters,
		})
	}
	return tmpl, c.System, turns, tools
}

// TestQwen4Chat_matchesReferenceRendered verifies Qwen4()'s rendered prompt matches
// encoding_qwen4.py byte for byte across all 7 golden cases.
func TestQwen4Chat_matchesReferenceRendered(t *testing.T) {
	g := loadQwen4ChatGolden(t)
	for i, c := range g.Cases {
		tmpl, sys, turns, tools := g.caseInputs(i)
		var got string
		if len(tools) > 0 {
			got = tmpl.RenderTools(sys, turns, tools)
		} else {
			got = tmpl.Render(sys, turns)
		}
		if got != c.Rendered {
			t.Errorf("[%s] rendered mismatch:\ngot : %q\nwant: %q", c.Name, got, c.Rendered)
		}
	}
}

// TestQwen4Chat_detect verifies Qwen 4 is detected on compat Jinja, TokenizerClass, and bare
// vocab without stealing plain ChatML checkpoints.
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
			name: "tokenizer_class",
			meta: Meta{TokenizerClass: "Qwen4Tokenizer"},
			want: "qwen4",
		},
		{
			name: "plain_chatml_stays_chatml",
			meta: Meta{ChatTemplate: "{{- '<|im_start|>user\\n' + m.content + '<|im_end|>\\n' -}}"},
			want: "chatml",
		},
	}
	for _, c := range cases {
		tm, err := Detect(c.meta)
		if err != nil {
			t.Fatalf("%s: Detect error: %v", c.name, err)
		}
		if tm.Name() != c.want {
			t.Errorf("%s: Detect().Name() = %q, want %q", c.name, tm.Name(), c.want)
		}
	}
}

// TestQwen4Chat_thinkingToolsAndPrefixStability verifies thinking controls, SplitThink,
// schema-typed XML tool parsing, and zero GenerationTail.
func TestQwen4Chat_thinkingToolsAndPrefixStability(t *testing.T) {
	tm := Qwen4()
	if !tm.SupportsTools() || !tm.ThinkingPossible() || !tm.PromptOpensThink() {
		t.Fatalf("default Qwen4: SupportsTools=%v ThinkingPossible=%v PromptOpensThink=%v, want all true",
			tm.SupportsTools(), tm.ThinkingPossible(), tm.PromptOpensThink())
	}
	if opener, ok := tm.ToolCallOpener(); !ok || opener != "<tool_call>" {
		t.Errorf("ToolCallOpener() = %q, %v; want <tool_call>, true", opener, ok)
	}

	off := tm.WithThinking(ThinkOff)
	if off.ThinkingPossible() || off.PromptOpensThink() {
		t.Errorf("ThinkOff: ThinkingPossible=%v PromptOpensThink=%v, want false", off.ThinkingPossible(), off.PromptOpensThink())
	}
	effOff := tm.WithReasoningEffort("off")
	if effOff.ThinkingPossible() || effOff.PromptOpensThink() {
		t.Errorf("effort=off: ThinkingPossible=%v PromptOpensThink=%v, want false", effOff.ThinkingPossible(), effOff.PromptOpensThink())
	}
	if backOn := effOff.WithThinking(ThinkOn); !backOn.ThinkingPossible() || !backOn.PromptOpensThink() {
		t.Errorf("effort=off then ThinkOn: want thinking re-enabled")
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

	// Prefix stability: GenerationTail is empty for both thinking on and thinking off.
	turns := []Turn{{Role: "user", Content: "Hi"}}
	if tail := tm.GenerationTail("Sys", turns); tail != "" {
		t.Errorf("GenerationTail(on) = %q, want empty", tail)
	}
	if tail := off.GenerationTail("Sys", turns); tail != "" {
		t.Errorf("GenerationTail(off) = %q, want empty", tail)
	}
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
	for i, c := range g.Cases {
		_, sys, turns, tools := g.caseInputs(i)
		tm := detected
		if c.Effort != "" {
			tm = tm.WithReasoningEffort(c.Effort)
		}
		if c.ThinkOff {
			tm = tm.WithThinking(ThinkOff)
		}
		var segs []Segment
		if len(tools) > 0 {
			segs = tm.RenderToolsSegments(sys, turns, tools)
		} else {
			segs = tm.RenderSegments(sys, turns)
		}
		got, err := tk.EncodeSegments(segs, false)
		if err != nil {
			t.Fatalf("[%s/%s] EncodeSegments: %v", label, c.Name, err)
		}
		if !slices.Equal(got, c.IDs) {
			t.Errorf("[%s/%s] token IDs differ: got %d tokens, want %d", label, c.Name, len(got), len(c.IDs))
		}
	}
}

// TestQwen4Chat_realGGUF_tokenIDs verifies DetectFor on Qwen 4 GGUF shard 1 produces token IDs
// identical to encoding_qwen4.py + tiktoken on every golden case.
func TestQwen4Chat_realGGUF_tokenIDs(t *testing.T) {
	testQwen4ChatTokenIDs(t, "GGUF", modelPath("qwen4-35b-a3b-q4_k_m-gguf/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"))
}

// TestQwen4Chat_realSafetensors_tokenIDs verifies DetectFor on Qwen 4 safetensors (tiktoken.model)
// produces token IDs identical to encoding_qwen4.py + tiktoken on every golden case.
func TestQwen4Chat_realSafetensors_tokenIDs(t *testing.T) {
	testQwen4ChatTokenIDs(t, "safetensors", filepath.Join(modelPath("qwen4-35b-a3b")))
}
