package chat

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestDetect_lfm2DoesNotAdvertiseHermesTools: LFM2.5's released template has ChatML turns but writes its tool calls
// as <|tool_call_start|>[pythonic calls]<|tool_call_end|>. The native renderer still takes its turns, and reports no
// tool support, so serve neither prompts nor parses nor constrains Hermes <tool_call> JSON the model was not trained
// to write.
func TestDetect_lfm2DoesNotAdvertiseHermesTools(t *testing.T) {
	src := releasedTemplate(t, "lfm25")
	tm, err := Detect(Meta{ChatTemplate: src})
	if err != nil {
		t.Fatal(err)
	}
	if tm.Name() != "chatml" {
		t.Fatalf("Name %q, want chatml", tm.Name())
	}
	if tm.SupportsTools() {
		t.Error("SupportsTools: true")
	}
	if _, _, _, _, ok := tm.ToolCallWrapper(); ok {
		t.Error("ToolCallWrapper: a Hermes JSON form")
	}
	if o, ok := tm.ToolCallOpener(); ok {
		t.Errorf("ToolCallOpener: %q", o)
	}
	tools := []Tool{{Name: "get_weather"}}
	if got := tm.RenderTools("", []Turn{{Role: "user", Content: "u"}}, tools); strings.Contains(got, "<tools>") {
		t.Errorf("tools rendered in the Hermes form: %q", got)
	}
	if calls, _ := tm.ParseToolCalls(`<tool_call>{"name":"get_weather","arguments":{}}</tool_call>`); len(calls) != 0 {
		t.Errorf("parsed a Hermes call: %+v", calls)
	}
	// A plain ChatML template keeps its tools.
	plain, err := Detect(Meta{ChatTemplate: "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"})
	if err != nil || !plain.SupportsTools() {
		t.Fatalf("plain chatml: %v, SupportsTools %v", err, plain != nil && plain.SupportsTools())
	}
}

// releasedTemplate reads a released chat template the Jinja engine's goldens are rendered from.
func releasedTemplate(t *testing.T, name string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("..", "internal", "chat", "jinja", "testdata", "upstream", name+".jinja"))
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// resolveTokenizer is a byte-level tokenizer whose checkpoint carries chatTemplate ("" for none).
func resolveTokenizer(t *testing.T, chatTemplate string) *tokenizer.Tokenizer {
	t.Helper()
	dir := t.TempDir()
	blob := `{"model":{"type":"BPE","vocab":{"<s>":0,"a":1},"merges":[]},"decoder":{"type":"ByteLevel"},"pre_tokenizer":{"type":"ByteLevel"}}`
	files := map[string]string{"tokenizer.json": blob, "tokenizer_config.json": `{"bos_token":"<s>"}`}
	if chatTemplate != "" {
		files["chat_template.jinja"] = chatTemplate
	}
	for name, body := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	tk, err := tokenizer.Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	return tk
}

// TestResolveTemplate_modes: each chat template mode resolves to the renderer it names, auto falls back to the Jinja
// engine only where no native renderer matches, and a mode that cannot be honored is an error that is not the raw
// fallback.
func TestResolveTemplate_modes(t *testing.T) {
	const chatml = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
	const custom = "{% for m in messages %}[{{ m.role | upper }}] {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}[ASSISTANT]{% endif %}"
	const thinking = "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}<assistant>{% if enable_thinking is defined and not enable_thinking %}<think></think>{% else %}<think>{% endif %}"
	turns := []Turn{{Role: "user", Content: "hi"}}
	file := filepath.Join(t.TempDir(), "mine.jinja")
	if err := os.WriteFile(file, []byte(custom), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name, template, mode string
		wantName, wantText   string // wantText "" skips the render check
		wantErr              error  // errors.Is target; errAny for any error that is not ErrUnknownTemplate
	}{
		{"auto, native match", chatml, "auto", "chatml", "", nil},
		{"auto (empty), native match", chatml, "", "chatml", "", nil},
		{"auto, no native match", custom, "auto", "jinja", "[USER] hi\n[ASSISTANT]", nil},
		{"auto, no template", "", "auto", "", "", ErrUnknownTemplate},
		{"native, no native match", custom, "native", "", "", ErrUnknownTemplate},
		{"native, match", chatml, "native", "chatml", "", nil},
		{"jinja over a native match", chatml, "jinja", "jinja", "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", nil},
		{"jinja, no template", "", "jinja", "", "", errAny},
		{"family", chatml, "gemma3", "gemma3", "", nil},
		{"family, no template", "", "llama3", "llama3", "", nil},
		{"file", chatml, "@" + file, "jinja", "[USER] hi\n[ASSISTANT]", nil},
		{"missing file", chatml, "@" + file + ".nope", "", "", errAny},
		{"raw", chatml, "raw", "", "", ErrRawMode},
		{"unknown mode", chatml, "chatm1", "", "", errAny},
		{"jinja that does not parse", "{% for %}", "jinja", "", "", errAny},
	} {
		tm, err := ResolveTemplate(resolveTokenizer(t, c.template), c.mode)
		switch {
		case c.wantErr == errAny:
			if err == nil || errors.Is(err, ErrUnknownTemplate) {
				t.Errorf("%s: err %v, want an error that is not the raw fallback", c.name, err)
			}
		case c.wantErr != nil:
			if !errors.Is(err, c.wantErr) {
				t.Errorf("%s: err %v, want %v", c.name, err, c.wantErr)
			}
		case err != nil:
			t.Errorf("%s: %v", c.name, err)
		case tm.Name() != c.wantName:
			t.Errorf("%s: Name %q, want %q", c.name, tm.Name(), c.wantName)
		case c.wantText != "" && tm.Render("", turns) != c.wantText:
			t.Errorf("%s: rendered %q, want %q", c.name, tm.Render("", turns), c.wantText)
		}
		if err := ValidTemplateMode(c.mode); (err != nil) != (c.mode == "chatm1") {
			t.Errorf("%s: ValidTemplateMode(%q) = %v", c.name, c.mode, err)
		}
	}
	if errors.Is(ErrRawMode, ErrUnknownTemplate) == false {
		t.Error("ErrRawMode does not wrap ErrUnknownTemplate")
	}

	// A Jinja template that reads enable_thinking takes it from the thinking mode, and its <think> blocks split.
	tm, err := ResolveTemplate(resolveTokenizer(t, thinking), "jinja")
	if err != nil {
		t.Fatal(err)
	}
	for mode, want := range map[ThinkMode]string{ThinkOn: "<user>hi<assistant><think>", ThinkOff: "<user>hi<assistant><think></think>", ThinkTemplate: "<user>hi<assistant><think>"} {
		if got := tm.WithThinking(mode).Render("", turns); got != want {
			t.Errorf("thinking %v: %q, want %q", mode, got, want)
		}
	}
	if !tm.WithThinking(ThinkOn).PromptOpensThink() || tm.WithThinking(ThinkOff).PromptOpensThink() {
		t.Error("PromptOpensThink does not follow the rendered prompt")
	}
	if tm.WithThinking(ThinkOff).ThinkingPossible() {
		t.Error("ThinkingPossible with thinking off on a template that reads enable_thinking")
	}
	if r, c := tm.SplitThink("weigh</think>answer"); r != "weigh" || c != "answer" {
		t.Errorf("SplitThink: %q %q", r, c)
	}
}

var errAny = errors.New("any error")
