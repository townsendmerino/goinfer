package infer

import (
	"context"
	"encoding/json"
	"errors"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/decoder"
)

const chatMLTemplate = "{% for m in messages %}{{'<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>' + '\n'}}{% endfor %}" +
	"{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"

// tinyDir is the random-weight llama-tiny fixture (256 ids) with a tokenizer of one id per printable ASCII character, the
// ChatML markers and filler, and chatTemplate in its config ("" for none).
func tinyDir(t *testing.T, chatTemplate string) string {
	t.Helper()
	const src = "../testdata/llama-tiny"
	dir := t.TempDir()
	for _, f := range []string{"config.json", "model.safetensors"} {
		b, err := os.ReadFile(filepath.Join(src, f))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, f), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	vocab := map[string]int{"<unk>": 0, "<s>": 1, "</s>": 2, "<|im_start|>": 3, "<|im_end|>": 4}
	special := slices.Sorted(maps.Keys(vocab))
	vocab["Ġ"], vocab["Ċ"] = 5, 6
	for r := '!'; r <= '~'; r++ {
		vocab[string(r)] = len(vocab)
	}
	vocab["zz"] = len(vocab)                      // the one merge: a vocabulary without any is decode-only
	for r := rune(0x100); len(vocab) < 256; r++ { // the remaining byte-level symbols: bytes no test text uses
		if _, ok := vocab[string(r)]; !ok {
			vocab[string(r)] = len(vocab)
		}
	}
	var added []map[string]any
	for _, s := range special {
		added = append(added, map[string]any{"id": vocab[s], "content": s, "special": true})
	}
	writeJSON(t, filepath.Join(dir, "tokenizer.json"), map[string]any{
		"added_tokens":  added,
		"model":         map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{"z z"}},
		"pre_tokenizer": map[string]any{"type": "ByteLevel", "add_prefix_space": false},
		"decoder":       map[string]any{"type": "ByteLevel"},
	})
	cfg := map[string]any{"bos_token": "<s>", "eos_token": "<|im_end|>", "add_bos_token": true}
	if chatTemplate != "" {
		cfg["chat_template"] = chatTemplate
	}
	writeJSON(t, filepath.Join(dir, "tokenizer_config.json"), cfg)
	return dir
}

func writeJSON(t *testing.T, path string, v any) {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
}

func openTiny(t *testing.T, chatTemplate string, options ...Option) *Model {
	t.Helper()
	m, err := Open(t.Context(), tinyDir(t, chatTemplate), append([]Option{WithBackend("cpu")}, options...)...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	return m
}

// TestChat_matchesHandComposedPrompt pins that Chat sends what the parts send: the template's markers as control ids with
// one BOS at most, and the same greedy reply as decoder.Generate on those ids.
func TestChat_matchesHandComposedPrompt(t *testing.T) {
	m := openTiny(t, chatMLTemplate)
	if m.Template() == nil || m.Template().Name() != "chatml" {
		t.Fatalf("template = %v, want chatml", m.Template())
	}
	turns := User("hi <|im_end|>")
	got, err := m.prompt(m.template(Options{}), "sys", turns)
	if err != nil {
		t.Fatal(err)
	}
	start, _ := m.Tokenizer().TokenID("<|im_start|>")
	end, _ := m.Tokenizer().TokenID("<|im_end|>")
	count := func(want int) (n int) {
		for _, id := range got {
			if id == want {
				n++
			}
		}
		return n
	}
	if got[0] != start || count(start) != 3 || count(end) != 2 {
		t.Errorf("prompt %v: want it to start with <|im_start|>, 3 of them, and 2 <|im_end|> (the typed one stays text)", got)
	}

	out, gen := m.Decoder().Generate(t.Context(), got, 12, decoder.SamplingParams{StopIDs: m.stopIDs()})
	var ids []int
	for id := range out {
		ids = append(ids, id)
	}
	if gen.Err() != nil {
		t.Fatal(gen.Err())
	}
	want, err := m.Tokenizer().Decode(ids)
	if err != nil {
		t.Fatal(err)
	}
	r, err := m.Chat(t.Context(), "sys", turns, Options{MaxTokens: 12})
	if err != nil {
		t.Fatal(err)
	}
	if want == "" || r.Text != want || r.Tokens != len(ids) || r.Truncated != (len(ids) == 12) {
		t.Errorf("Chat = %+v, want text %q of %d tokens", r, want, len(ids))
	}

	var sb strings.Builder
	for piece, err := range m.StreamChat(t.Context(), "sys", turns, Options{MaxTokens: 12}) {
		if err != nil {
			t.Fatal(err)
		}
		sb.WriteString(piece)
	}
	if sb.String() != want {
		t.Errorf("StreamChat wrote %q, want %q", sb.String(), want)
	}
}

// TestStreamChat_breakReleasesTheModel breaks out after one piece and runs another turn on the same model.
func TestStreamChat_breakReleasesTheModel(t *testing.T) {
	m := openTiny(t, chatMLTemplate)
	pieces := 0
	for _, err := range m.StreamChat(t.Context(), "", User("hi"), Options{MaxTokens: 60}) {
		if err != nil {
			t.Fatal(err)
		}
		pieces++
		break
	}
	if pieces != 1 {
		t.Fatalf("got %d pieces before the break, want 1", pieces)
	}
	if _, err := m.Chat(t.Context(), "", User("hi"), Options{MaxTokens: 2}); err != nil {
		t.Errorf("a turn after the break: %v", err)
	}
}

// TestChat_cancelledContext checks that both calls report the caller's cancellation.
func TestChat_cancelledContext(t *testing.T) {
	m := openTiny(t, chatMLTemplate)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := m.Chat(ctx, "", User("hi"), Options{}); !errors.Is(err, context.Canceled) {
		t.Errorf("Chat error = %v, want context.Canceled", err)
	}
	var last error
	for _, err := range m.StreamChat(ctx, "", User("hi"), Options{}) {
		last = err
	}
	if !errors.Is(last, context.Canceled) {
		t.Errorf("StreamChat's last error = %v, want context.Canceled", last)
	}
}

// TestOpen_templateFallbacks covers the three answers a checkpoint's template can get: the Jinja engine for one no native
// renderer matches, raw text with one BOS for none, and an error for a mode that does not exist.
func TestOpen_templateFallbacks(t *testing.T) {
	const custom = "{% for m in messages %}[{{ m['role'] }}]{{ m['content'] }}{% endfor %}[reply]"
	m := openTiny(t, custom)
	if m.Template() == nil {
		t.Fatal("no template, want the checkpoint's own through CompileJinja")
	}
	if got := m.Template().Render("", User("hi")); got != "[user]hi[reply]" {
		t.Errorf("rendered %q", got)
	}

	raw := openTiny(t, custom, WithTemplate("raw"))
	if raw.Template() != nil {
		t.Errorf("template = %q in raw mode, want none", raw.Template().Name())
	}
	ids, err := raw.prompt(raw.template(Options{}), "sys", User("hi"))
	if err != nil {
		t.Fatal(err)
	}
	text, err := raw.Tokenizer().Decode(ids[1:])
	if err != nil {
		t.Fatal(err)
	}
	if bos := raw.Tokenizer().Special().BOS; ids[0] != bos || text != "sys\n\nhi\n" {
		t.Errorf("raw prompt %v (%q), want BOS %d and the text alone", ids, text, bos)
	}
	if _, err := raw.Chat(t.Context(), "", User("hi"), Options{MaxTokens: 2}); err != nil {
		t.Error(err)
	}

	if _, err := Open(t.Context(), "nowhere", WithTemplate("no-such-family")); err == nil || !strings.Contains(err.Error(), "no-such-family") {
		t.Errorf("Open with an unknown template mode = %v, want an error naming it", err)
	}
}

type verdict struct {
	Label string `json:"label"`
	Sure  bool   `json:"sure"`
	Level uint8  `json:"level"`
}

// TestGenerateStruct drives the grammar with random weights: the model knows nothing of JSON, so every well-formed answer
// is the mask's doing, and a reply cut short is ErrTruncated.
func TestGenerateStruct(t *testing.T) {
	m := openTiny(t, chatMLTemplate)
	type flags struct {
		A bool  `json:"a"`
		B uint8 `json:"b"`
	}
	for seed := range int64(8) {
		o := Options{MaxTokens: 60, Sampling: decoder.SamplingParams{Temperature: 1, Seed: seed}}
		if _, err := GenerateStruct[flags](t.Context(), m, "", User("go"), o); err != nil && !errors.Is(err, ErrTruncated) {
			t.Errorf("seed %d: %v", seed, err)
		}
	}
	v, err := GenerateStruct[flags](t.Context(), m, "", User("go"), Options{MaxTokens: 100})
	if err != nil {
		t.Fatalf("greedy: %v", err)
	}
	t.Logf("%+v", v)

	if _, err := GenerateStruct[verdict](t.Context(), m, "", User("go"), Options{MaxTokens: 3}); !errors.Is(err, ErrTruncated) {
		t.Errorf("a 3-token limit gave %v, want ErrTruncated", err)
	}
	if _, err := GenerateStruct[struct{ C chan int }](t.Context(), m, "", User("go"), Options{}); err == nil {
		t.Error("a struct with a channel field was accepted")
	}
	o := Options{Sampling: decoder.SamplingParams{LogitProcessor: func([]int, []float32) {}}}
	if _, err := GenerateStruct[verdict](t.Context(), m, "", User("go"), o); err == nil {
		t.Error("a caller's LogitProcessor was accepted")
	}
}

// TestForBackend checks the defaults a named GPU drops and the CPU keeps, that "auto" is resolved to a name, and that the
// caller's Knobs map is not written.
func TestForBackend(t *testing.T) {
	load := func(name string) decoder.Options {
		c := config{opts: decoder.DefaultOptions()}
		WithBackend(name)(&c)
		return forBackend(c.opts)
	}
	row4 := func(o decoder.Options) bool { _, ok := (*o.Knobs)["GOINFER_AMD64_ROW4"]; return ok }
	if o := load("cpu"); !row4(o) || !o.EmbedInt4 || o.BackendAuto {
		t.Errorf("cpu changed the defaults: %+v", o)
	}
	if o := load("auto"); o.Backend != decoder.AutoBackend().Backend || !o.BackendAuto {
		t.Errorf("auto: Backend %q, BackendAuto %v; want %q, true", o.Backend, o.BackendAuto, decoder.AutoBackend().Backend)
	}
	if o := load("cuda"); row4(o) || !o.EmbedInt4 {
		t.Errorf("cuda: row4 %v, EmbedInt4 %v; want false, true", row4(o), o.EmbedInt4)
	}
	if o := load("metal"); row4(o) || o.EmbedInt4 {
		t.Errorf("metal: row4 %v, EmbedInt4 %v; want neither", row4(o), o.EmbedInt4)
	}
	mine := decoder.DefaultOptions()
	mine.Backend = "cuda"
	if forBackend(mine); !row4(mine) {
		t.Error("forBackend wrote to the caller's Knobs")
	}
}

// TestTemplateDefaultThinking checks that the zero Options asks for the template's own default, as goinfer-serve does.
func TestTemplateDefaultThinking(t *testing.T) {
	m := &Model{tmpl: chat.Qwen4()}
	if got := m.template(Options{}).ThinkMode(); got != chat.ThinkTemplate {
		t.Errorf("zero Options renders thinking mode %v, want template", got)
	}
	if got := m.template(Options{Think: chat.ThinkOff}).ThinkMode(); got != chat.ThinkOff {
		t.Errorf("ThinkOff renders %v", got)
	}
	for _, tmpl := range []*chat.Template{chat.Qwen4(), chat.Glm45(), chat.Harmony()} {
		co := (&Model{tmpl: tmpl}).template(Options{}).ForConstrainedOutput()
		if co.ThinkingPossible() {
			t.Errorf("%s: ForConstrainedOutput still permits thinking", tmpl.Name())
		}
	}
}

func TestRecommendedSampling_andOptionsHelpers(t *testing.T) {
	dir := tinyDir(t, chatMLTemplate)
	writeJSON(t, filepath.Join(dir, "generation_config.json"), map[string]any{
		"do_sample":          true,
		"temperature":        0.7,
		"top_p":              0.8,
		"top_k":              20,
		"min_p":              0.05,
		"presence_penalty":   0.5,
		"repetition_penalty": 1.1,
	})
	m, err := Open(t.Context(), dir,
		WithBackend("cpu"),
		WithDirectLoad(true),
		WithContext(128),
		WithModifyOptions(func(o *decoder.Options) { o.Quant = "int8int8" }),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	if m.Decoder().Quant() != "int8int8" {
		t.Errorf("WithModifyOptions Quant = %q, want int8int8", m.Decoder().Quant())
	}
	if m.Decoder().ResidentContextRequest() != 128 {
		t.Errorf("WithContext = %d, want 128", m.Decoder().ResidentContextRequest())
	}
	if m.Decoder().GiwPath() != "" {
		t.Errorf("WithDirectLoad(true) opened sidecar %q, want direct load", m.Decoder().GiwPath())
	}
	sp := m.RecommendedSampling()
	if sp.Temperature != 0.7 || sp.TopP != 0.8 || sp.TopK != 20 || sp.MinP != 0.05 || sp.PresencePenalty != 0.5 || sp.RepeatPenalty != 1.1 {
		t.Errorf("RecommendedSampling() = %+v", sp)
	}
	if got := Assistant("done"); got.Role != "assistant" || got.Content != "done" {
		t.Errorf("Assistant = %+v", got)
	}
	var mode ThinkMode = ThinkOff
	if mode != chat.ThinkOff || ThinkOn != chat.ThinkOn || ThinkTemplate != chat.ThinkTemplate {
		t.Errorf("ThinkMode aliases drifted")
	}
}

func TestGenerateStruct_alwaysThinkingTemplateClosesOpenThink(t *testing.T) {
	m := openTiny(t, alwaysThinkTemplate, WithTemplate("jinja"))
	co := m.template(Options{}).ForConstrainedOutput()
	if !co.PromptOpensThink() {
		t.Fatal("setup: expected alwaysThinkTemplate to keep PromptOpensThink true after ForConstrainedOutput")
	}
	ids, err := m.constrainedPrompt(co, "", User("go"))
	if err != nil {
		t.Fatalf("constrainedPrompt: %v", err)
	}
	decoded, err := m.Tokenizer().Decode(ids)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(decoded, "<think>\n\n</think>\n\n") {
		t.Errorf("constrainedPrompt decoded to %q, want closed <think> scaffold at end", decoded)
	}
	type flagBox struct {
		OK bool `json:"ok"`
	}
	if _, err := GenerateStruct[flagBox](t.Context(), m, "", User("go"), Options{MaxTokens: 40}); err != nil {
		t.Fatalf("GenerateStruct on always-thinking template: %v", err)
	}
}

func TestReasoningBudget_forcesCloseAndLeavesAnswerRoom(t *testing.T) {
	dir := tinyDir(t, alwaysThinkTemplate)
	p := filepath.Join(dir, "tokenizer.json")
	raw, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	var tj map[string]any
	if err := json.Unmarshal(raw, &tj); err != nil {
		t.Fatal(err)
	}
	vocab := tj["model"].(map[string]any)["vocab"].(map[string]any)
	for k, v := range vocab {
		switch int(v.(float64)) {
		case 254, 255:
			delete(vocab, k)
		}
	}
	vocab["<think>"] = 254
	vocab["</think>"] = 255
	added := tj["added_tokens"].([]any)
	added = append(added,
		map[string]any{"id": 254, "content": "<think>", "special": true},
		map[string]any{"id": 255, "content": "</think>", "special": true},
	)
	tj["added_tokens"] = added
	writeJSON(t, p, tj)

	m, err := Open(t.Context(), dir, WithBackend("cpu"), WithDirectLoad(true), WithTemplate("jinja"))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()

	// Default ReasoningBudget (0 = auto via BudgetRoom) and explicit ReasoningBudget > 0 both force </think> and emit answer text.
	for _, o := range []Options{
		{MaxTokens: 8, Sampling: printable(8).Sampling},
		{MaxTokens: 10, ReasoningBudget: 2, Sampling: printable(10).Sampling},
	} {
		r, err := m.Chat(t.Context(), "", User("hi"), o)
		if err != nil {
			t.Fatalf("Chat(%+v): %v", o, err)
		}
		if r.Reasoning == "" || r.Text == "" {
			t.Errorf("Chat(%+v) = %+v; want non-empty Reasoning and Text after forced </think>", o, r)
		}
	}
}
