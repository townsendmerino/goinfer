package infer

import (
	"context"
	"errors"
	"math"
	"reflect"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/decoder"
)

// printable keeps a random-weight reply to bytes tinyDir's tokenizer can encode again.
func printable(limit int) Options {
	return Options{MaxTokens: limit, Sampling: decoder.SamplingParams{LogitProcessor: func(_ []int, logits []float32) {
		for id := range logits {
			if id < 5 || id > 100 {
				logits[id] = float32(math.Inf(-1))
			}
		}
	}}}
}

// TestSession_reusesKVAndMatchesChat runs a conversation through a Session and checks every reply against a stateless
// Chat on the same turns: same text, with the earlier turns' prompt not run again.
func TestSession_reusesKVAndMatchesChat(t *testing.T) {
	m := openTiny(t, chatMLTemplate)
	s := m.NewSession("sys")
	var turns []chat.Turn
	for i, text := range []string{"hello there", "and?", "ok"} {
		turns = append(turns, chat.Turn{Role: "user", Content: text})
		want, err := m.Chat(t.Context(), "sys", turns, printable(5))
		if err != nil {
			t.Fatal(err)
		}
		if want.Reused != 0 {
			t.Errorf("turn %d: Model.Chat reused %d tokens, want none", i, want.Reused)
		}
		var got Reply
		if i == 1 { // the streamed turn keeps the conversation too
			for piece, err := range s.StreamChat(t.Context(), text, printable(5)) {
				if err != nil {
					t.Fatal(err)
				}
				got.Text += piece
			}
		} else if got, err = s.Chat(t.Context(), text, printable(5)); err != nil {
			t.Fatal(err)
		}
		if got.Text != want.Text {
			t.Errorf("turn %d: session wrote %q, Chat %q", i, got.Text, want.Text)
		}
		// Everything before the last message was in the previous turn's prompt.
		if i == 2 {
			prev, err := m.prompt(m.template(Options{}), "sys", turns[:len(turns)-2])
			if err != nil {
				t.Fatal(err)
			}
			if got.Reused < len(prev) {
				t.Errorf("turn %d reused %d prompt tokens, want at least the previous prompt's %d", i, got.Reused, len(prev))
			}
		}
		turns = append(turns, chat.Turn{Role: "assistant", Content: want.Text})
		if !reflect.DeepEqual(s.Turns(), turns) {
			t.Fatalf("turn %d: conversation %+v, want %+v", i, s.Turns(), turns)
		}
	}
}

// TestSession_failedTurnLeavesTheConversation covers the three ways a turn does not finish, and the turn after them.
func TestSession_failedTurnLeavesTheConversation(t *testing.T) {
	m := openTiny(t, chatMLTemplate)
	history := []chat.Turn{{Role: "user", Content: "a"}, {Role: "assistant", Content: "b"}}
	s := m.NewSession("", history...)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := s.Chat(ctx, "c", printable(4)); !errors.Is(err, context.Canceled) {
		t.Errorf("Chat error = %v, want context.Canceled", err)
	}
	var last error
	for _, err := range s.StreamChat(ctx, "c", printable(4)) {
		last = err
	}
	if !errors.Is(last, context.Canceled) {
		t.Errorf("StreamChat's last error = %v, want context.Canceled", last)
	}
	for range s.StreamChat(t.Context(), "c", Options{MaxTokens: 20}) {
		break
	}
	if !reflect.DeepEqual(s.Turns(), history) {
		t.Fatalf("conversation %+v after failed turns, want %+v", s.Turns(), history)
	}
	want, err := m.Chat(t.Context(), "", append(s.Turns(), chat.Turn{Role: "user", Content: "d"}), printable(4))
	if err != nil {
		t.Fatal(err)
	}
	got, err := s.Chat(t.Context(), "d", printable(4))
	if err != nil || got.Text != want.Text {
		t.Errorf("the next turn wrote %q, %v; want %q", got.Text, err, want.Text)
	}
}

const alwaysThinkTemplate = "{% for m in messages %}{{'<|im_start|>' + m['role'] + '\n'}}" +
	"{% if m['reasoning_content'] %}{{'<think>\n' + m['reasoning_content'] + '\n</think>\n'}}{% endif %}" +
	"{{m['content'] + '<|im_end|>\n'}}{% endfor %}" +
	"{% if add_generation_prompt %}{{'<|im_start|>assistant\n<think>\n'}}{% endif %}"

// TestSession_streamChatTruncatedInReasoningDoesNotCommitEmptyTurn checks that when a thinking turn hits its token
// limit while still inside <think> and produces no answer text, StreamChat does not commit an empty-answer turn to
// the session history.
func TestSession_streamChatTruncatedInReasoningDoesNotCommitEmptyTurn(t *testing.T) {
	m := openTiny(t, alwaysThinkTemplate, WithTemplate("jinja"))
	s := m.NewSession("")
	for piece, err := range s.StreamChat(t.Context(), "think forever", printable(3)) {
		if err != nil {
			t.Fatal(err)
		}
		t.Fatalf("unexpected answer piece %q within 3 printable tokens inside <think>", piece)
	}
	if len(s.Turns()) != 0 {
		t.Fatalf("StreamChat committed an empty-answer truncated reasoning turn to history: %+v", s.Turns())
	}
}
