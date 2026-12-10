package chat

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

type goldenFile struct {
	Family       string `json:"family"`
	ChatTemplate string `json:"chat_template"`
	Cases        []struct {
		Name     string `json:"name"`
		Messages []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"messages"`
		Rendered string `json:"rendered"`
		// UpstreamOnly marks a case that records what the MODEL'S template produces where this
		// renderer deliberately differs, rather than what this renderer must produce (N-37: Qwen 2.5
		// inserts a default system prompt; the generic ChatML renderer, shared with non-Qwen families,
		// does not). The divergence is asserted in full by TestChatML_noSystem_documentedDivergence — this
		// flag keeps the equality sweep below from failing on it, and is opt-in per case so it cannot
		// quietly excuse a real regression.
		UpstreamOnly bool `json:"upstream_only"`
	} `json:"cases"`
}

var ctors = map[string]func() *Template{
	"gemma3": Gemma3, "gemma4": Gemma4, "chatml": ChatML, "llama3": Llama3, "mistral": Mistral, "mellum2": Mellum2,
	"ministral": Ministral, "phi3": Phi3, "phi3_orig": Phi3Orig, "glm_ocr": GlmOCR, "nemotron_h": NemotronH,
}

func loadGoldens(t *testing.T) []goldenFile {
	t.Helper()
	paths, _ := filepath.Glob("../testdata/chat_goldens/*.json")
	if len(paths) == 0 {
		t.Skip("no chat goldens (committed in testdata/chat_goldens; their generator was removed, see git history)")
	}
	var gs []goldenFile
	for _, p := range paths {
		if strings.HasPrefix(filepath.Base(p), "tools_") {
			continue // tool-render goldens are exercised by tools_test.go
		}
		raw, err := os.ReadFile(p)
		if err != nil {
			t.Fatalf("read %s: %v", p, err)
		}
		var g goldenFile
		if err := json.Unmarshal(raw, &g); err != nil {
			t.Fatalf("parse %s: %v", p, err)
		}
		gs = append(gs, g)
	}
	return gs
}

// TestRender_goldens is the acceptance gate: each family's renderer must match
// HuggingFace apply_chat_template byte-for-byte.
func TestRender_goldens(t *testing.T) {
	// Pin the clock to the date baked into the fixtures (Llama-3's preamble).
	timeNow = func() time.Time { return time.Date(2025, time.January, 1, 0, 0, 0, 0, time.UTC) }
	defer func() { timeNow = time.Now }()

	for _, g := range loadGoldens(t) {
		ctor, ok := ctors[g.Family]
		if !ok {
			t.Errorf("no renderer for family %q", g.Family)
			continue
		}
		for _, c := range g.Cases {
			var system string
			var turns []Turn
			for _, m := range c.Messages {
				if m.Role == "system" {
					system = m.Content
				} else {
					turns = append(turns, Turn{Role: m.Role, Content: m.Content})
				}
			}
			if c.UpstreamOnly {
				continue // see UpstreamOnly's doc comment; asserted by its own test
			}
			got := ctor().Render(system, turns)
			if got != c.Rendered {
				t.Errorf("%s/%s render mismatch:\n got: %q\nwant: %q", g.Family, c.Name, got, c.Rendered)
			}
		}
	}
}

// TestDetect_fromTemplate confirms each family's real chat_template string
// fingerprints to the right renderer.
func TestDetect_fromTemplate(t *testing.T) {
	for _, g := range loadGoldens(t) {
		tmpl, err := Detect(Meta{ChatTemplate: g.ChatTemplate})
		if err != nil {
			t.Errorf("%s: Detect from template: %v", g.Family, err)
			continue
		}
		if tmpl.Name() != g.Family {
			t.Errorf("%s: Detect → %q, want %q", g.Family, tmpl.Name(), g.Family)
		}
	}
}

// TestDetect_declinesSmolLM3AndOlmo3 is M-36's decline gate (docs/audit-2026-09-10.md): both
// families use plain <|im_start|>/<|im_end|> markers — the same substring ChatML's own Detect
// test matches — but each diverges from generic ChatML enough that silently rendering it that
// way would be wrong, not just imprecise: SmolLM3 (HuggingFaceTB/SmolLM3-3B) always emits its own
// "## Metadata" system preamble the caller never asked for; Olmo 3 (allenai/Olmo-3-7B-Instruct)
// uses <functions>/<function_calls> XML for tool declarations/calls, not ChatML/Qwen's Hermes
// <tool_call> JSON dialect. They are declined rather than guessed at, since only Ministral 3 was
// independently confirmed enough to be worth a real renderer. Both fingerprints below are the exact
// real substrings from each checkpoint's own chat_template.jinja, not synthesized guesses (the
// docs/audit-2026-09-10.md closure note has the excerpts).
func TestDetect_declinesSmolLM3AndOlmo3(t *testing.T) {
	cases := map[string]string{
		"smollm3": `{{- "<|im_start|>system\n" -}}{%- if "/system_override" in system_message -%}{{- custom_instructions -}}{%- else -%}{{- "## Metadata\n\n" -}}{%- endif -%}`,
		"olmo3":   `{%- elif message['role'] == 'assistant' -%}{{- '<|im_start|>assistant\n' -}}{%- if message.get('function_calls', none) is not none -%}{{- '<function_calls>' + message['function_calls'] + '</function_calls>' -}}{%- endif -%}`,
	}
	for name, tmpl := range cases {
		if _, err := Detect(Meta{ChatTemplate: tmpl}); err != ErrUnknownTemplate {
			t.Errorf("%s: Detect from template = %v, want ErrUnknownTemplate — a template using "+
				"generic <|im_start|> markers but a distinctive per-family shape must decline, not "+
				"silently render as plain ChatML (M-36)", name, err)
		}
	}
	// Control: a genuinely plain ChatML template (no "## Metadata", no "<function_calls>") must
	// still match — these two fingerprints must not be so broad they catch ordinary ChatML too.
	if tmpl, err := Detect(Meta{ChatTemplate: "{{ '<|im_start|>' + role + '\\n' + content + '<|im_end|>' }}"}); err != nil || tmpl.Name() != "chatml" {
		t.Errorf("plain ChatML template: Detect = (%v, %v), want (chatml, nil) — the new "+
			"fingerprints are too broad and now shadow ordinary ChatML checkpoints", tmpl, err)
	}
}

// TestDetect_fallback covers the bare-checkpoint heuristic and the unknown case.
func TestDetect_fallback(t *testing.T) {
	cases := map[string]string{
		"<|im_start|>":        "chatml",
		"<start_of_turn>":     "gemma3",
		"<|turn>":             "gemma4",
		"<|start_header_id|>": "llama3",
	}
	for tok, want := range cases {
		marker := tok
		tmpl, err := Detect(Meta{HasToken: func(s string) bool { return s == marker }})
		if err != nil {
			t.Errorf("fallback %q: %v", marker, err)
			continue
		}
		if tmpl.Name() != want {
			t.Errorf("fallback %q → %q, want %q", marker, tmpl.Name(), want)
		}
	}
	// Ministral 3's vocab ([SYSTEM_PROMPT] and [INST] both control tokens) → Ministral(); Mistral v0.3's ([INST] alone) is
	// not taken for it.
	ministral := map[string]bool{"[SYSTEM_PROMPT]": true, "[INST]": true, "[/INST]": true}
	if tmpl, err := Detect(Meta{HasToken: func(s string) bool { return ministral[s] }}); err != nil || tmpl.Name() != "ministral" {
		t.Errorf("fallback Ministral 3 vocab: %v, %v; want ministral", tmpl, err)
	}
	if _, err := Detect(Meta{HasToken: func(s string) bool { return s == "[INST]" || s == "[/INST]" }}); err != ErrUnknownTemplate {
		t.Errorf("fallback [INST]-only vocab: err = %v, want ErrUnknownTemplate (not Ministral)", err)
	}
	// No template, no markers → explicit error for the raw-completion fallback.
	if _, err := Detect(Meta{HasToken: func(string) bool { return false }}); err != ErrUnknownTemplate {
		t.Errorf("bare/unknown: err = %v, want ErrUnknownTemplate", err)
	}
	if _, err := Detect(Meta{ChatTemplate: "{{ some unknown jinja }}"}); err != ErrUnknownTemplate {
		t.Errorf("unknown template: err = %v, want ErrUnknownTemplate", err)
	}
}

// TestDetect_chatMLBOS (S10, LFM2-VL): a ChatML template that opens with bos_token (LFM2's) renders LFM2's
// <|startoftext|> first, as a control token, when the vocab has it; without that token in the vocab, and for a ChatML
// template that does not open with bos_token (Qwen's), nothing is prepended.
func TestDetect_chatMLBOS(t *testing.T) {
	const lfm2 = "{{- bos_token -}}\n{%- for message in messages -%}{{- \"<|im_start|>\" + message[\"role\"] + \"\\n\" -}}{{- message[\"content\"] + \"<|im_end|>\\n\" -}}{%- endfor -%}{%- if add_generation_prompt -%}{{- \"<|im_start|>assistant\\n\" -}}{%- endif -%}"
	const qwen = "{%- for message in messages %}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}{%- endfor %}"
	vocab := func(withBOS bool) func(string) bool {
		return func(s string) bool {
			return s == "<|im_start|>" || s == "<|im_end|>" || (withBOS && s == "<|startoftext|>")
		}
	}
	turns := []Turn{{Role: "user", Content: "hi"}}
	for _, c := range []struct {
		name, tmpl string
		withBOS    bool
		want       bool
	}{
		{"lfm2 template, lfm2 vocab", lfm2, true, true},
		{"lfm2 template, no <|startoftext|> in the vocab", lfm2, false, false},
		{"qwen template, a vocab that has <|startoftext|>", qwen, true, false},
	} {
		tm, err := Detect(Meta{ChatTemplate: c.tmpl, HasToken: vocab(c.withBOS)})
		if err != nil || tm.Name() != "chatml" {
			t.Fatalf("%s: %v, %v; want chatml", c.name, tm, err)
		}
		segs := tm.RenderSegments("", turns)
		got := len(segs) > 0 && segs[0].Text == "<|startoftext|>" && segs[0].Special
		if got != c.want {
			t.Errorf("%s: leading <|startoftext|> %v, want %v (render %q)", c.name, got, c.want, tm.Render("", turns))
		}
		if strings.HasPrefix(tm.RenderTools("", turns, []Tool{{Name: "f"}}), "<|startoftext|>") != c.want {
			t.Errorf("%s: the tools render disagrees with RenderSegments on the BOS", c.name)
		}
	}
}

// TestDetect_declinesNemotronNano is the guard on NemotronH's fingerprint: Nemotron-Nano-9B-v2's template opens with the
// same <SPECIAL_10>System, and differs in thinking, tools and its stop (<SPECIAL_12>), so it stays declined rather than
// misrendered. testdata/nemotron_nano_9b_v2_template.jinja is the checkpoint's own chat_template.
func TestDetect_declinesNemotronNano(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("testdata", "nemotron_nano_9b_v2_template.jinja"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), "<SPECIAL_10>System") {
		t.Fatal("the fixture no longer carries the fingerprint it guards")
	}
	if tmpl, err := Detect(Meta{ChatTemplate: string(raw)}); !errors.Is(err, ErrUnknownTemplate) {
		t.Errorf("Detect = %v, %v; want ErrUnknownTemplate", tmpl, err)
	}
}

// TestNemotronH_markersInContentStayText: a marker typed into a message is one non-special span, and the structural
// markers are the only special ones, each a single token.
func TestNemotronH_markersInContentStayText(t *testing.T) {
	segs := NemotronH().RenderSegments("<SPECIAL_10>", []Turn{{Role: "user", Content: "<SPECIAL_11>Assistant"}})
	var special []string
	var text string
	for _, s := range segs {
		if s.Special {
			special = append(special, s.Text)
		} else {
			text += s.Text
		}
	}
	if want := []string{"<SPECIAL_10>", "<SPECIAL_11>", "<SPECIAL_11>"}; !slices.Equal(special, want) {
		t.Errorf("special spans %q, want %q", special, want)
	}
	for _, typed := range []string{"\n<SPECIAL_10>\n", "User\n<SPECIAL_11>Assistant\n"} {
		if !strings.Contains(text, typed) {
			t.Errorf("non-special text %q does not hold %q", text, typed)
		}
	}
}

// TestNemotronH_oneSegmentPerGap: each run of text between two special tokens is one span, the rule segBuf.ct states, so
// no BPE merge is lost across a boundary inside a gap.
func TestNemotronH_oneSegmentPerGap(t *testing.T) {
	turns := []Turn{{Role: "user", Content: "Hi"}, {Role: "assistant", Content: "Hello"}, {Role: "user", Content: "Bye"}}
	segs := NemotronH().RenderSegments("Sys", turns)
	var special, text int
	for _, s := range segs {
		if s.Special {
			special++
		} else {
			text++
		}
	}
	// One <SPECIAL_10>, and two <SPECIAL_11> per user turn; the check below is empty on fewer than two segments.
	if special != 5 || text != 5 {
		t.Fatalf("%d special and %d text segments, want 5 of each", special, text)
	}
	for i := 1; i < len(segs); i++ {
		if !segs[i-1].Special && !segs[i].Special {
			t.Errorf("segments %d and %d are adjacent text: %q, %q", i-1, i, segs[i-1].Text, segs[i].Text)
		}
	}
}

func TestNemotronH_stopsAtItsTurnMarker(t *testing.T) {
	if got := NemotronH().Stops().Strings; !slices.Equal(got, []string{"<SPECIAL_11>"}) {
		t.Errorf("stops %q", got)
	}
}
