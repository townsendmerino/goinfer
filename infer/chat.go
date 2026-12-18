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

// Options is how one reply is generated. The zero value is greedy, at most DefaultMaxTokens tokens, in the template's
// default thinking mode.
type Options struct {
	// MaxTokens limits the reply, reasoning included; 0 is DefaultMaxTokens.
	MaxTokens int
	// Sampling is passed to decoder.Model.Generate. Its StopIDs add to the template's.
	Sampling decoder.SamplingParams
	// Think is the thinking mode, for a template that has one. The zero value is chat.ThinkTemplate, what the checkpoint's
	// own template does when a request does not say, as goinfer-serve defaults to.
	Think chat.ThinkMode
}

// Reply is a finished turn.
type Reply struct {
	Text      string // the answer
	Reasoning string // what a thinking model wrote before it, "" for any other
	Tokens    int    // generated tokens, reasoning included
	Truncated bool   // the reply stopped at its token limit or at the end of the context, not by itself
}

// User is a conversation of one user message.
func User(text string) []chat.Turn { return []chat.Turn{{Role: "user", Content: text}} }

// Chat answers the conversation and returns the whole reply. system may be "". An error can come with the part of the
// reply generated before it.
func (m *Model) Chat(ctx context.Context, system string, turns []chat.Turn, o Options) (Reply, error) {
	var text, reasoning strings.Builder
	r, err := m.generate(ctx, m.template(o), system, turns, o, func(think, answer string) bool {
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
	return func(yield func(string, error) bool) {
		stopped := false
		_, err := m.generate(ctx, m.template(o), system, turns, o, func(_, answer string) bool {
			stopped = answer != "" && !yield(answer, nil)
			return !stopped
		})
		if err != nil && !stopped {
			yield("", err)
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
	if o.Sampling.LogitProcessor != nil {
		return zero, errors.New("infer: GenerateStruct sets Sampling.LogitProcessor, so the caller cannot")
	}
	g, err := constrain.GrammarFromStruct(zero)
	if err != nil {
		return zero, fmt.Errorf("infer: %w", err)
	}
	raw, err := m.constrained(ctx, g, system, turns, o)
	if err != nil {
		return zero, err
	}
	if err := json.Unmarshal([]byte(raw), &v); err != nil {
		return zero, fmt.Errorf("infer: decoding the reply %q: %w", raw, err)
	}
	return v, nil
}

// constrained is the reply held to g, as one complete document.
func (m *Model) constrained(ctx context.Context, g constrain.Grammar, system string, turns []chat.Turn, o Options) (string, error) {
	stop := slices.Concat(m.stopIDs(), o.Sampling.StopIDs)
	mask := constrain.NewMasker(g, m.tokenBytes(), stop).StopWhenComplete()
	o.Sampling.LogitProcessor, o.Sampling.LogitProcessorGate = mask.Process, nil
	// The grammar governs the first token, so the prompt must not end inside an open think block.
	tmpl := m.template(o)
	if tmpl != nil && tmpl.PromptOpensThinkFor(turns) {
		tmpl = tmpl.WithThinking(chat.ThinkOff)
	}
	var ids []int
	r, err := m.tokens(ctx, tmpl, system, turns, o, func(id int) (bool, error) {
		ids = append(ids, id)
		return true, nil
	})
	if err != nil {
		return "", err
	}
	raw, err := m.tok.Decode(ids)
	if err != nil {
		return "", fmt.Errorf("infer: %w", err)
	}
	if r.Truncated && !json.Valid([]byte(raw)) {
		return "", fmt.Errorf("%w (%d tokens)", ErrTruncated, r.Tokens)
	}
	return raw, nil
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

// generate runs one turn and hands emit each piece of text, split into reasoning and answer, until emit returns false.
// Reply's Text and Reasoning are left for the caller.
func (m *Model) generate(ctx context.Context, tmpl *chat.Template, system string, turns []chat.Turn, o Options, emit func(reasoning, answer string) bool) (Reply, error) {
	split := tmpl.NewReplySplitter(turns) // nil for a template with no reasoning
	stream := m.tok.NewStream()
	push := func(piece string) bool {
		if split == nil {
			return emit("", piece)
		}
		return emit(split.Push(piece))
	}
	more := true
	r, err := m.tokens(ctx, tmpl, system, turns, o, func(id int) (bool, error) {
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

// tokens runs one turn and calls each with every generated id until it returns false or an error, then stops the
// generation and waits for it to end.
func (m *Model) tokens(ctx context.Context, tmpl *chat.Template, system string, turns []chat.Turn, o Options, each func(id int) (bool, error)) (Reply, error) {
	ids, err := m.prompt(tmpl, system, turns)
	if err != nil {
		return Reply{}, fmt.Errorf("infer: prompt: %w", err)
	}
	limit := o.MaxTokens
	if limit <= 0 {
		limit = DefaultMaxTokens
	}
	sp := o.Sampling
	sp.StopIDs = slices.Concat(m.stopIDs(), sp.StopIDs)

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	out, gen := m.dec.Generate(ctx, ids, limit, sp)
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
	if gen.BudgetClamped {
		limit = gen.Budget
	}
	r.Truncated = r.Tokens >= limit
	if err := gen.Err(); err != nil {
		return r, fmt.Errorf("infer: %w", err)
	}
	return r, nil
}
