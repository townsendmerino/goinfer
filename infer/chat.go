package infer

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"slices"
	"strings"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/constrain"
	"github.com/townsendmerino/goinfer/decoder"
)

// DefaultMaxTokens is the reply length limit when Options.MaxTokens is 0.
const DefaultMaxTokens = 1024

// ErrTruncated reports a GenerateStruct whose output reached the token limit before the document was complete.
var ErrTruncated = errors.New("infer: the reply reached its token limit before the document was complete")

// Turn is one message in a conversation (chat.Turn), re-exported so callers of infer need not import chat for multi-turn
// histories.
type Turn = chat.Turn

// ThinkMode controls per-turn thinking scaffold rendering (chat.ThinkMode).
type ThinkMode = chat.ThinkMode

// ConfidenceOptions configures constrained field or tool-vote confidence recording (constrain.ConfidenceOptions).
type ConfidenceOptions = constrain.ConfidenceOptions

// Thinking modes for Options.Think.
const (
	ThinkTemplate = chat.ThinkTemplate
	ThinkOn       = chat.ThinkOn
	ThinkOff      = chat.ThinkOff
)

// Options is how one reply is generated. The zero value is greedy, at most DefaultMaxTokens tokens, in the template's
// default thinking mode with an automatic reasoning budget.
type Options struct {
	// MaxTokens limits the reply, reasoning included; 0 is DefaultMaxTokens.
	MaxTokens int
	// Sampling is passed to decoder.Model.Generate. Its StopIDs add to the template's.
	Sampling decoder.SamplingParams
	// Think is the thinking mode, for a template that has one. The zero value is ThinkTemplate, what the checkpoint's own
	// template does when a request does not say, as goinfer-serve defaults to.
	Think ThinkMode
	// ReasoningBudget caps how many tokens a thinking model may spend inside its reasoning block before the closing
	// delimiter or channel transition is forced, leaving room inside MaxTokens for the answer. 0 (the default) uses
	// chat.BudgetRoom(MaxTokens), as goinfer-serve and goinfer-chat do; a positive value caps reasoning at
	// min(ReasoningBudget, BudgetRoom); a negative value leaves reasoning uncapped.
	ReasoningBudget int
	// CaptureConfidence opts in to per-field confidence (on GenerateStructWithConfidence) or tool-vote confidence
	// (on ConstrainedToolVotes) for this call only. Nil leaves confidence recording off with zero overhead.
	CaptureConfidence *ConfidenceOptions
}

// Reply is a finished turn.
type Reply struct {
	Text      string // the answer
	Reasoning string // what a thinking model wrote before it, "" for any other
	Tokens    int    // generated tokens, reasoning included
	Reused    int    // prompt tokens whose KV an earlier turn left, so they were not run again (Session)
	Truncated bool   // the reply stopped at its token limit or at the end of the context, not by itself
}

// User is a conversation of one user message.
func User(text string) []Turn { return []Turn{{Role: "user", Content: text}} }

// Assistant returns an assistant Turn with Content set to text, for appending to a conversation history.
func Assistant(text string) Turn { return Turn{Role: "assistant", Content: text} }

// Chat answers the conversation and returns the whole reply. system may be "". An error can come with the part of the
// reply generated before it.
func (m *Model) Chat(ctx context.Context, system string, turns []chat.Turn, o Options) (Reply, error) {
	return m.chat(ctx, m.generator(), system, turns, o)
}

func (m *Model) chat(ctx context.Context, run generateFunc, system string, turns []chat.Turn, o Options) (Reply, error) {
	var text, reasoning strings.Builder
	r, err := m.generate(ctx, run, m.template(o), system, turns, o, func(think, answer string) bool {
		reasoning.WriteString(think)
		text.WriteString(answer)
		return true
	})
	r.Text, r.Reasoning = text.String(), reasoning.String()
	return r, err
}

// StreamChat answers the conversation and yields the answer's text as it is generated, in pieces that never split a
// character. Reasoning is left out; Chat returns it. A failure is yielded once, last, with an empty piece. Breaking out of
// the loop stops the generation.
func (m *Model) StreamChat(ctx context.Context, system string, turns []chat.Turn, o Options) iter.Seq2[string, error] {
	return m.stream(ctx, m.generator(), system, turns, o, nil)
}

// stream is StreamChat on run. done, if set, is given the whole reply, reasoning included, of a turn that ended by itself.
func (m *Model) stream(ctx context.Context, run generateFunc, system string, turns []chat.Turn, o Options, done func(Reply)) iter.Seq2[string, error] {
	return func(yield func(string, error) bool) {
		var text, reasoning strings.Builder
		stopped := false
		r, err := m.generate(ctx, run, m.template(o), system, turns, o, func(think, answer string) bool {
			reasoning.WriteString(think)
			text.WriteString(answer)
			stopped = answer != "" && !yield(answer, nil)
			return !stopped
		})
		switch {
		case stopped:
		case err != nil:
			yield("", err)
		case done != nil:
			r.Text, r.Reasoning = text.String(), reasoning.String()
			done(r)
		}
	}
}

// GenerateStruct answers the conversation with a T. Generation is constrained to the JSON Schema derived from T's json
// tags (constrain.GrammarFromStruct, whose doc comment lists the types it refuses), so the reply has T's shape; its
// values can still be wrong. It returns an error wrapping ErrTruncated when the token limit cut the document short. A
// thinking model answers without its reasoning where its template can turn that off.
//
// The schema is not added to the prompt: say in the conversation what each field should hold.
func GenerateStruct[T any](ctx context.Context, m *Model, system string, turns []chat.Turn, o Options) (T, error) {
	var zero, v T
	if m.enc != nil {
		return zero, ErrEmbeddingOnly
	}
	if o.Sampling.LogitProcessor != nil {
		return zero, errors.New("infer: GenerateStruct sets Sampling.LogitProcessor, so the caller cannot")
	}
	g, err := constrain.GrammarFromStruct(zero)
	if err != nil {
		return zero, fmt.Errorf("infer: %w", err)
	}
	raw, _, err := m.constrained(ctx, g, system, turns, o)
	if err != nil {
		return zero, err
	}
	if err := json.Unmarshal([]byte(raw), &v); err != nil {
		return zero, fmt.Errorf("infer: decoding the reply %q: %w", raw, err)
	}
	return v, nil
}

// GenerateStructWithConfidence is GenerateStruct returning per-field confidence scores alongside T.
// If o.CaptureConfidence is nil, default ConfidenceOptions are used for this call.
func GenerateStructWithConfidence[T any](ctx context.Context, m *Model, system string, turns []chat.Turn, o Options) (T, []constrain.FieldConfidence, error) {
	var zero, v T
	if m.enc != nil {
		return zero, nil, ErrEmbeddingOnly
	}
	if o.Sampling.LogitProcessor != nil {
		return zero, nil, errors.New("infer: GenerateStructWithConfidence sets Sampling.LogitProcessor, so the caller cannot")
	}
	g, err := constrain.GrammarFromStruct(zero)
	if err != nil {
		return zero, nil, fmt.Errorf("infer: %w", err)
	}
	if o.CaptureConfidence == nil {
		o.CaptureConfidence = &constrain.ConfidenceOptions{}
	}
	raw, mask, err := m.constrained(ctx, g, system, turns, o)
	if err != nil {
		return zero, nil, err
	}
	if err := json.Unmarshal([]byte(raw), &v); err != nil {
		return zero, nil, fmt.Errorf("infer: decoding the reply %q: %w", raw, err)
	}
	var fields []constrain.FieldConfidence
	if mask != nil {
		fields, err = mask.FieldConfidence(mask.lastIDs)
		if err != nil {
			return zero, nil, fmt.Errorf("infer: %w", err)
		}
	}
	return v, fields, nil
}

// ConstrainedToolVotes runs one turn constrained from token 0 to tools (must-call mode) and returns
// the parsed tool calls alongside per-call ToolVote probability distributions over the offered tools.
func (m *Model) ConstrainedToolVotes(ctx context.Context, system string, turns []chat.Turn, tools []chat.Tool, o Options) (Reply, []chat.ToolCall, []constrain.ToolVote, error) {
	if m.enc != nil {
		return Reply{}, nil, nil, ErrEmbeddingOnly
	}
	if o.Sampling.LogitProcessor != nil {
		return Reply{}, nil, nil, errors.New("infer: ConstrainedToolVotes sets Sampling.LogitProcessor, so the caller cannot")
	}
	if len(tools) == 0 {
		return Reply{}, nil, nil, errors.New("infer: ConstrainedToolVotes requires at least one tool")
	}
	tmpl := m.template(o)
	if tmpl == nil || !tmpl.SupportsTools() {
		return Reply{}, nil, nil, errors.New("infer: model has no tool-calling template")
	}
	ct := tmpl
	if ct.PromptOpensThink() {
		ct = ct.WithThinking(chat.ThinkOff)
	}
	g, own, err := ct.CallsGrammar(tools)
	if !own {
		prefix, suffix, argsKey, array, ok := ct.ToolCallWrapper()
		if !ok {
			return Reply{}, nil, nil, errors.New("infer: model template has no constrainable tool-call form")
		}
		specs := make([]constrain.ToolSpec, len(tools))
		for i, tl := range tools {
			specs[i] = constrain.ToolSpec{Name: tl.Name, Parameters: tl.Parameters}
		}
		g, err = constrain.ToolCallsGrammar(prefix, suffix, argsKey, array, specs)
	}
	if err != nil {
		return Reply{}, nil, nil, fmt.Errorf("infer: %w", err)
	}
	if err := ct.CheckTurns(turns); err != nil {
		return Reply{}, nil, nil, fmt.Errorf("infer: prompt: %w", err)
	}
	segs := ct.RenderToolsSegments(system, turns, tools)
	ids, err := m.tok.EncodeSegments(segs, false)
	if err != nil {
		return Reply{}, nil, nil, fmt.Errorf("infer: prompt: %w", err)
	}
	copts := constrain.ConfidenceOptions{}
	if o.CaptureConfidence != nil {
		copts = *o.CaptureConfidence
	}
	stop := m.stopIDs()
	for _, id := range ct.StopIDs(m.tok) {
		if !slices.Contains(stop, id) {
			stop = append(slices.Clone(stop), id)
		}
	}
	stop = slices.Concat(stop, o.Sampling.StopIDs)
	mask := constrain.NewMasker(g, m.tokenBytes(), stop).StopWhenComplete().CaptureConfidence(copts)
	o.Sampling.LogitProcessor, o.Sampling.LogitProcessorGate = mask.Process, nil
	o.Sampling.StopIDs = stop
	o.ReasoningBudget = -1
	var outIDs []int
	r, err := m.tokensIDs(ctx, m.generator(), ct, turns, ids, o, func(id int) (bool, error) {
		outIDs = append(outIDs, id)
		return true, nil
	})
	if err != nil {
		return r, nil, nil, err
	}
	raw, err := m.tok.Decode(outIDs)
	if err != nil {
		return r, nil, nil, fmt.Errorf("infer: %w", err)
	}
	r.Text = raw
	calls, _ := ct.ParseToolCallsFor(raw, tools)
	votes, verr := mask.ToolVotes(outIDs)
	if verr != nil {
		return r, calls, nil, fmt.Errorf("infer: %w", verr)
	}
	if r.Truncated && len(calls) == 0 {
		return r, nil, votes, fmt.Errorf("%w (%d tokens)", ErrTruncated, r.Tokens)
	}
	return r, calls, votes, nil
}

type capturedMasker struct {
	*constrain.Masker
	lastIDs []int
}

// constrained is the reply held to g, as one complete document.
func (m *Model) constrained(ctx context.Context, g constrain.Grammar, system string, turns []chat.Turn, o Options) (string, *capturedMasker, error) {
	// The grammar governs the first token, so render thinking-off (or open Harmony's/Inkling 2's final text channel);
	// if an always-thinking template still leaves an open reasoning block, close it in the prompt first.
	tmpl := m.template(o).ForConstrainedOutput()
	ids, err := m.constrainedPrompt(tmpl, system, turns)
	if err != nil {
		return "", nil, fmt.Errorf("infer: prompt: %w", err)
	}
	stop := m.stopIDs()
	if tmpl != nil {
		for _, id := range tmpl.StopIDs(m.tok) {
			if !slices.Contains(stop, id) {
				stop = append(slices.Clone(stop), id)
			}
		}
	}
	stop = slices.Concat(stop, o.Sampling.StopIDs)
	mask := constrain.NewMasker(g, m.tokenBytes(), stop).StopWhenComplete()
	var capMask *capturedMasker
	if o.CaptureConfidence != nil {
		mask.CaptureConfidence(*o.CaptureConfidence)
		capMask = &capturedMasker{Masker: mask}
	}
	o.Sampling.LogitProcessor, o.Sampling.LogitProcessorGate = mask.Process, nil
	o.Sampling.StopIDs = stop
	o.ReasoningBudget = -1
	var outIDs []int
	r, err := m.tokensIDs(ctx, m.generator(), tmpl, turns, ids, o, func(id int) (bool, error) {
		outIDs = append(outIDs, id)
		return true, nil
	})
	if err != nil {
		return "", nil, err
	}
	if capMask != nil {
		capMask.lastIDs = outIDs
	}
	raw, err := m.tok.Decode(outIDs)
	if err != nil {
		return "", nil, fmt.Errorf("infer: %w", err)
	}
	if r.Truncated && !json.Valid([]byte(raw)) {
		return "", nil, fmt.Errorf("%w (%d tokens)", ErrTruncated, r.Tokens)
	}
	return raw, capMask, nil
}

// constrainedPrompt encodes the prompt for token-0 constrained output. If tmpl still ends inside an open reasoning
// block (an always-thinking template that does not read enable_thinking), it appends the template's closing delimiter so
// the JSON grammar governs the answer outside the reasoning block.
func (m *Model) constrainedPrompt(tmpl *chat.Template, system string, turns []chat.Turn) ([]int, error) {
	if tmpl == nil || !tmpl.PromptOpensThinkFor(turns) {
		return m.prompt(tmpl, system, turns)
	}
	r := tmpl.Reasoning()
	if r == nil || r.Close() == "" {
		return nil, errors.New("template opens a reasoning block with no closing delimiter for constrained output")
	}
	if err := tmpl.CheckTurns(turns); err != nil {
		return nil, err
	}
	segs := slices.Clone(tmpl.RenderSegments(system, turns))
	if len(segs) == 0 || !strings.HasSuffix(segs[len(segs)-1].Text, "\n") {
		segs = append(segs, chat.Segment{Text: "\n"})
	}
	segs = append(segs, chat.Segment{Text: "\n"}, chat.Segment{Text: r.Close(), Special: true}, chat.Segment{Text: "\n\n"})
	return m.tok.EncodeSegments(segs, false)
}

// template is the model's template in o's thinking mode, nil when it has none.
func (m *Model) template(o Options) *chat.Template {
	if m.tmpl == nil {
		return nil
	}
	if o.Think == chat.ThinkAsIs {
		o.Think = chat.ThinkTemplate
	}
	return m.tmpl.WithThinking(o.Think)
}

// generateFunc is decoder.Model.Generate or decoder.Session.Generate.
type generateFunc func(ctx context.Context, prompt []int, maxTokens int, sp decoder.SamplingParams) (<-chan int, *decoder.Generation)

// generator is the model's own Generate, nil on an embedding encoder.
func (m *Model) generator() generateFunc {
	if m.enc != nil {
		return nil
	}
	return m.dec.Generate
}

// generate runs one turn on run and hands emit each piece of text, split into reasoning and answer, until emit returns false.
// Reply's Text and Reasoning are left for the caller.
func (m *Model) generate(ctx context.Context, run generateFunc, tmpl *chat.Template, system string, turns []chat.Turn, o Options, emit func(reasoning, answer string) bool) (Reply, error) {
	if m.enc != nil {
		return Reply{}, ErrEmbeddingOnly
	}
	split := tmpl.NewReplySplitter(turns) // nil for a template with no reasoning
	stream := m.tok.NewStream()
	push := func(piece string) bool {
		if split == nil {
			return emit("", piece)
		}
		return emit(split.Push(piece))
	}
	more := true
	r, err := m.tokens(ctx, run, tmpl, system, turns, o, func(id int) (bool, error) {
		piece, err := stream.Write(id)
		if err != nil {
			return false, fmt.Errorf("infer: %w", err)
		}
		more = push(piece)
		return more, nil
	})
	if more {
		more = push(stream.Flush())
	}
	if more && split != nil {
		think, answer, _ := split.Finish()
		emit(think, answer)
	}
	return r, err
}

// tokens runs one turn on run and calls each with every generated id until it returns false or an error, then stops the
// generation and waits for it to end.
func (m *Model) tokens(ctx context.Context, run generateFunc, tmpl *chat.Template, system string, turns []chat.Turn, o Options, each func(id int) (bool, error)) (Reply, error) {
	ids, err := m.prompt(tmpl, system, turns)
	if err != nil {
		return Reply{}, fmt.Errorf("infer: prompt: %w", err)
	}
	return m.tokensIDs(ctx, run, tmpl, turns, ids, o, each)
}

func (m *Model) tokensIDs(ctx context.Context, run generateFunc, tmpl *chat.Template, turns []chat.Turn, ids []int, o Options, each func(id int) (bool, error)) (Reply, error) {
	limit := o.MaxTokens
	if limit <= 0 {
		limit = DefaultMaxTokens
	}
	sp := o.Sampling
	sp.StopIDs = slices.Concat(m.stopIDs(), sp.StopIDs)
	m.applyReasoningBudget(&sp, tmpl, turns, limit, o.ReasoningBudget)

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	out, gen := run(ctx, ids, limit, sp)
	var r Reply
	for id := range out {
		r.Tokens++
		more, err := each(id)
		if err != nil || !more {
			cancel()
			for range out { // the generation has ended, and released the model, once the channel closes
			}
			return r, err
		}
	}
	r.Reused = gen.PrefillReused
	if gen.BudgetClamped {
		limit = gen.Budget
	}
	r.Truncated = r.Tokens >= limit
	if err := gen.Err(); err != nil {
		return r, fmt.Errorf("infer: %w", err)
	}
	return r, nil
}

func (m *Model) applyReasoningBudget(sp *decoder.SamplingParams, tmpl *chat.Template, turns []chat.Turn, maxTokens, budget int) {
	if budget < 0 || tmpl == nil || !tmpl.ThinkingPossible() || m.tok == nil {
		return
	}
	room, ok := chat.BudgetRoom(maxTokens)
	if !ok {
		return
	}
	if budget > 0 {
		room = min(budget, room)
	}
	b := tmpl.NewReasoningBudgetFor(m.tok, turns, room)
	if b == nil {
		return
	}
	prev, prevGate := sp.LogitProcessor, sp.LogitProcessorGate
	switch {
	case prev == nil:
		sp.LogitProcessor, sp.LogitProcessorGate = b.Process, b.Gate
	case prevGate != nil:
		sp.LogitProcessor = func(g []int, l []float32) { prev(g, l); b.Process(g, l) }
		sp.LogitProcessorGate = func(g []int) bool { return prevGate(g) || b.Gate(g) }
	default:
		sp.LogitProcessor = func(g []int, l []float32) { prev(g, l); b.Process(g, l) }
	}
}
