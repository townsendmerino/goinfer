package infer

import (
	"context"
	"iter"
	"slices"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/decoder"
)

// Session is one conversation: it keeps the turns, and the KV they left, so each turn runs only the tokens that are new.
// The replies are the ones Model.Chat gives for the same turns (Reply.Reused counts what was not run again).
//
// On the CPU a Session holds KV of its own, released with the Session. On a GPU-resident model the KV is the device's,
// shared by all the model's sessions, so a turn after another session's may reuse less. A Session runs one turn at a time:
// it is not safe for concurrent use.
type Session struct {
	m      *Model
	kv     *decoder.Session // nil until the first turn on the CPU
	system string
	turns  []chat.Turn
}

// NewSession starts a conversation, with turns as its history so far. system may be "".
func (m *Model) NewSession(system string, turns ...chat.Turn) *Session {
	return &Session{m: m, system: system, turns: slices.Clone(turns)}
}

// Turns is a copy of the conversation so far.
func (s *Session) Turns() []chat.Turn { return slices.Clone(s.turns) }

// Chat sends text as the next user message and returns the reply, as Model.Chat does. The message and the reply join the
// conversation when the turn succeeds, a Truncated one included; after an error the conversation is as it was.
func (s *Session) Chat(ctx context.Context, text string, o Options) (Reply, error) {
	turns := s.next(text)
	r, err := s.m.chat(ctx, s.generator(), s.system, turns, o)
	if err == nil {
		s.keep(turns, r)
	}
	return r, err
}

// StreamChat is Chat yielding the answer as Model.StreamChat does. The message and the reply join the conversation when
// the loop runs to its end with an answer; after an error, a break out of the loop, or a turn that hit its token limit
// inside reasoning before producing any answer text, the conversation is as it was.
func (s *Session) StreamChat(ctx context.Context, text string, o Options) iter.Seq2[string, error] {
	return func(yield func(string, error) bool) {
		turns := s.next(text)
		s.m.stream(ctx, s.generator(), s.system, turns, o, func(r Reply) {
			if r.Truncated && r.Text == "" && r.Reasoning != "" {
				return
			}
			s.keep(turns, r)
		})(yield)
	}
}

func (s *Session) next(text string) []chat.Turn {
	return append(slices.Clone(s.turns), chat.Turn{Role: "user", Content: text})
}

func (s *Session) keep(turns []chat.Turn, r Reply) {
	s.turns = append(turns, chat.Turn{Role: "assistant", Content: r.Text, Reasoning: r.Reasoning})
}

// generator is the generation that reuses this conversation's KV: the resident model's own, which matches a prompt to its
// KV slots, or the CPU session's.
func (s *Session) generator() generateFunc {
	if s.m.enc != nil || s.m.dec.ResidentActive() {
		return s.m.generator()
	}
	if s.kv == nil {
		s.kv = s.m.dec.NewSession(0)
	}
	return s.kv.Generate
}
