package chat

import (
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/townsendmerino/goinfer/internal/chat/jinja"
	"github.com/townsendmerino/goinfer/internal/chat/reasoning"
)

// JinjaConfig is what CompileJinja needs beside the template text: the values a checkpoint's tokenizer config passes
// Hugging Face's apply_chat_template.
type JinjaConfig struct {
	BOSToken string // bos_token; "" leaves it empty
	EOSToken string // eos_token; also a stop string
	// HasToken reports whether a string is one token of the vocabulary (tokenizer.Tokenizer.Has). A marker-shaped literal
	// the template writes (<|...|>, <｜...｜>, <...>, [...]) is a Special segment only when it is one; nil takes every such
	// literal as one.
	HasToken func(string) bool
	// Stops are the strings that end a model turn. nil is EOSToken and every common turn-end marker the template writes
	// that HasToken accepts.
	Stops []string
	// Vars are extra template variables, such as enable_thinking or reasoning_effort, as jinja.Template.Render takes
	// them: a plain string is caller data.
	Vars map[string]any
	// Now is strftime_now's clock; nil is time.Now.
	Now func() time.Time
}

// CompileJinja parses a Hugging Face Jinja chat template into a Template, for a checkpoint whose template no native
// renderer matches. Its RenderSegments marks only the vocabulary's control tokens the template writes as Special: the
// caller's text (system prompt, messages, tool declarations) is never Special, so a marker string a user typed cannot
// become a control token in Tokenizer.EncodeSegments.
//
// A template that raises (raise_exception) or exceeds the evaluator's limits renders nothing: CheckTurns reports the
// error for the conversation, wrapping ErrRefused when the template refused it. The Template names itself "jinja", and
// ParseToolCalls finds no calls: the generic template carries no tool-call syntax goinfer can parse.
func CompileJinja(source string, cfg JinjaConfig) (*Template, error) {
	tmpl, err := jinja.Parse(source)
	if err != nil {
		return nil, err
	}
	enc := &jinjaEncoding{tmpl: tmpl, cfg: cfg, markers: jinjaMarkers(source, cfg),
		thinks:        strings.Contains(source, "<think>") && strings.Contains(source, "</think>"),
		bindsThinking: strings.Contains(source, "enable_thinking")}
	enc.stops = cfg.Stops
	if enc.stops == nil {
		enc.stops = jinjaStops(source, cfg)
	}
	t := templateFromEncoding(enc)
	t.has = cfg.HasToken
	return t, nil
}

type jinjaEncoding struct {
	tmpl    *jinja.Template
	cfg     JinjaConfig
	markers []string // longest first
	stops   []string
	// thinks: the template writes <think>…</think> blocks, which a reply's reasoning is split on. bindsThinking: it
	// reads enable_thinking, which WithThinking(ThinkOn / ThinkOff) sets unless cfg.Vars does.
	thinks, bindsThinking bool
}

func (e *jinjaEncoding) Name() string    { return "jinja" }
func (e *jinjaEncoding) Stops() []string { return slices.Clone(e.stops) }

// Render is the template's output for the conversation as segments, or nil when the template raises or exceeds a limit.
func (e *jinjaEncoding) Render(opts encodingOpts, system string, turns []Turn, tools []Tool) []Segment {
	segs, _ := e.render(opts, system, turns, tools)
	return segs
}

func (e *jinjaEncoding) Reasoning(encodingOpts) *Reasoning {
	if !e.thinks {
		return nil
	}
	return wrapReasoning(&reasoning.Spec{OpenText: "<think>", CloseText: "</think>", OpenTok: "<think>", CloseTok: "</think>",
		DefaultIsOn: true})
}

// ThinkingPossible: a <think> template thinks unless thinking is off and the template reads enable_thinking.
func (e *jinjaEncoding) ThinkingPossible(opts encodingOpts) bool {
	return e.thinks && (opts.think != ThinkOff || !e.bindsThinking)
}

// PromptOpensThink reports whether the generation prompt the template writes ends in an open <think>.
func (e *jinjaEncoding) PromptOpensThink(opts encodingOpts) bool {
	if !e.thinks {
		return false
	}
	segs, err := e.render(opts, "", []Turn{{Role: "user", Content: "u"}}, nil)
	if err != nil {
		return false
	}
	var b strings.Builder
	for _, s := range segs {
		b.WriteString(s.Text)
	}
	return strings.HasSuffix(strings.TrimRight(b.String(), " \n"), "<think>")
}

// CheckTurns renders the conversation and reports why the template would not.
func (e *jinjaEncoding) CheckTurns(turns []Turn) error {
	_, err := e.render(encodingOpts{}, "", turns, nil)
	if re, ok := errors.AsType[*jinja.RaiseError](err); ok {
		return fmt.Errorf("%w (%s)", ErrRefused, re.Message)
	}
	return err
}

func (e *jinjaEncoding) render(opts encodingOpts, system string, turns []Turn, tools []Tool) ([]Segment, error) {
	vars := map[string]any{}
	if opts.think == ThinkOn || opts.think == ThinkOff {
		vars["enable_thinking"] = opts.think == ThinkOn
	}
	for k, v := range e.cfg.Vars {
		vars[k] = v
	}
	vars["messages"] = jinjaMessages(system, turns)
	vars["add_generation_prompt"] = true
	vars["bos_token"] = jinja.Trusted(e.cfg.BOSToken)
	vars["eos_token"] = jinja.Trusted(e.cfg.EOSToken)
	vars["tools"], vars["documents"] = nil, nil // apply_chat_template passes both, None when absent
	if len(tools) > 0 {
		vars["tools"] = jinjaTools(tools)
	}
	now := e.cfg.Now
	if now == nil {
		now = timeNow
	}
	runs, err := e.tmpl.Render(vars, jinja.Options{Now: now})
	if err != nil {
		return nil, err
	}
	return segmentRuns(runs, e.markers), nil
}

// jinjaMessages is the conversation as apply_chat_template's messages: the system prompt first when given, then each
// turn with the keys Hugging Face templates read (tool_calls with parsed arguments, reasoning_content, tool_call_id).
func jinjaMessages(system string, turns []Turn) []any {
	var out []any
	if system != "" {
		d := jinja.NewDict()
		d.Set("role", "system")
		d.Set("content", system)
		out = append(out, d)
	}
	for _, t := range turns {
		d := jinja.NewDict()
		d.Set("role", t.Role)
		d.Set("content", t.Content)
		if t.Reasoning != "" {
			d.Set("reasoning_content", t.Reasoning)
		}
		if len(t.ToolCalls) > 0 {
			calls := make([]any, len(t.ToolCalls))
			for i, c := range t.ToolCalls {
				fn := jinja.NewDict()
				fn.Set("name", c.Name)
				fn.Set("arguments", jsonArg(c.Arguments))
				call := jinja.NewDict()
				if c.ID != "" {
					call.Set("id", c.ID)
				}
				call.Set("type", "function")
				call.Set("function", fn)
				calls[i] = call
			}
			d.Set("tool_calls", calls)
		}
		if t.ToolCallID != "" {
			d.Set("tool_call_id", t.ToolCallID)
		}
		if t.ToolName != "" {
			d.Set("name", t.ToolName)
		}
		out = append(out, d)
	}
	return out
}

// jsonArg is a tool call's arguments as the template sees them: the decoded JSON, or the text when it is not JSON.
func jsonArg(raw json.RawMessage) any {
	if len(raw) == 0 {
		return jinja.NewDict()
	}
	if v, err := jinja.FromJSON(raw); err == nil {
		return v
	}
	return string(raw)
}

// jinjaTools is the tool list as the OpenAI wire sends it: {"type": "function", "function": {...}}.
func jinjaTools(tools []Tool) []any {
	out := make([]any, len(tools))
	for i, t := range tools {
		var fn any
		if len(t.Definition) > 0 {
			fn = jsonArg(t.Definition)
		} else {
			d := jinja.NewDict()
			d.Set("name", t.Name)
			if t.Description != "" {
				d.Set("description", t.Description)
			}
			if len(t.Parameters) > 0 {
				d.Set("parameters", jsonArg(t.Parameters))
			}
			fn = d
		}
		w := jinja.NewDict()
		w.Set("type", "function")
		w.Set("function", fn)
		out[i] = w
	}
	return out
}

// markerShape matches the literals a chat template writes as control tokens.
var markerShape = regexp.MustCompile(`<\|[^|<>\s]{1,48}\|>|<｜[^｜<>\n]{1,48}｜>|</?[A-Za-z_][A-Za-z0-9_:.\-]{0,40}>|\[/?[A-Z][A-Z0-9_]{1,40}\]|<[A-Za-z_]+\|>|<\|[A-Za-z_]+>`)

// jinjaMarkers is the control tokens source can write: its marker-shaped text that HasToken accepts, plus the BOS and
// EOS, longest first so a marker is matched whole before any marker inside it.
func jinjaMarkers(source string, cfg JinjaConfig) []string {
	seen := map[string]bool{}
	var out []string
	add := func(m string) {
		if m != "" && !seen[m] && (cfg.HasToken == nil || cfg.HasToken(m)) {
			seen[m] = true
			out = append(out, m)
		}
	}
	add(cfg.BOSToken)
	add(cfg.EOSToken)
	for _, m := range markerShape.FindAllString(source, -1) {
		add(m)
	}
	slices.SortStableFunc(out, func(a, b string) int { return len(b) - len(a) })
	return out
}

// commonTurnEnds are turn-end markers of the template families goinfer knows, a stop when a template writes one.
var commonTurnEnds = []string{"<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<|end|>", "<end_of_turn>", "<|endoftext|>", "<turn|>", "<|end_of_text|>", "<｜end▁of▁sentence｜>", "<|user|>", "<|observation|>", "<|return|>", "<|call|>", "<|END_OF_TURN_TOKEN|>", "<|eot|>"}

func jinjaStops(source string, cfg JinjaConfig) []string {
	var out []string
	if cfg.EOSToken != "" {
		out = append(out, cfg.EOSToken)
	}
	for _, s := range commonTurnEnds {
		if strings.Contains(source, s) && !slices.Contains(out, s) && (cfg.HasToken == nil || cfg.HasToken(s)) {
			out = append(out, s)
		}
	}
	return out
}

// segmentRuns turns the evaluator's runs into segments: each marker inside the template's own text is a Special
// segment, and everything else (the template's other text and every byte of the caller's data) joins the non-special
// segment between two markers, the whole gap the tokenizer would have formed from the joined string.
func segmentRuns(runs []jinja.Run, markers []string) []Segment {
	var segs []Segment
	var gap strings.Builder
	flush := func() {
		if gap.Len() > 0 {
			segs = append(segs, Segment{Text: gap.String()})
			gap.Reset()
		}
	}
	for _, r := range runs {
		if !r.Trusted {
			gap.WriteString(r.Text)
			continue
		}
		text := r.Text
		for text != "" {
			i, m := nextMarker(text, markers)
			if i < 0 {
				gap.WriteString(text)
				break
			}
			gap.WriteString(text[:i])
			flush()
			segs = append(segs, Segment{Text: m, Special: true})
			text = text[i+len(m):]
		}
	}
	flush()
	return segs
}

// nextMarker is the first marker in text and its offset, the longest at that offset; -1 when there is none.
func nextMarker(text string, markers []string) (int, string) {
	best, bestM := -1, ""
	for _, m := range markers {
		if i := strings.Index(text, m); i >= 0 && (best < 0 || i < best || (i == best && len(m) > len(bestM))) {
			best, bestM = i, m
		}
	}
	return best, bestM
}
