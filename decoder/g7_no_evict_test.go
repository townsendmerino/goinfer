package decoder

import (
	"context"
	"errors"
	"slices"
	"testing"
)

func TestG7_ResidentNoEvict_OneSlotAndBatchedTwoSlot(t *testing.T) {
	t.Run("1-slot declines NoEvict and preserves main slot reuse", func(t *testing.T) {
		m, _ := loadWithCopyFake(t, 1, "")
		_, _, _, _, _, _, vocab := m.Dims()

		mainT1 := snapToks(256, 11, vocab)
		r1, _ := genWithScope(t, m, KVScope{}, mainT1, 6)

		// Both short (<2K) and longer distinct prompts must decline with ErrKVNoEvictDeclined without touching slot 0.
		for _, n := range []int{96, 512} {
			ch, gen := m.Generate(WithKVScope(context.Background(), KVScope{ReadOnly: true, NoEvict: true}), snapToks(n, 21+n, vocab), 6, SamplingParams{})
			var emitted []int
			for tok := range ch {
				emitted = append(emitted, tok)
			}
			if len(emitted) != 0 || !errors.Is(gen.Err(), ErrKVNoEvictDeclined) {
				t.Fatalf("n=%d: emitted=%d err=%v, want 0 tokens and ErrKVNoEvictDeclined", n, len(emitted), gen.Err())
			}
		}

		// Main Turn 2 keeps 100% cached prefix reuse.
		mainT2 := append(append(slices.Clone(mainT1), r1...), snapToks(32, 12, vocab)...)
		_, g2 := genWithScope(t, m, KVScope{}, mainT2, 6)
		if want := len(mainT1) + len(r1); g2.PrefillReused != want {
			t.Fatalf("main turn 2 reused %d after declined NoEvict calls, want %d", g2.PrefillReused, want)
		}

		// Non-NoEvict subagent succeeds normally on 1-slot (no deadlock).
		_, _ = genWithScope(t, m, KVScope{}, snapToks(96, 99, vocab), 4)
	})

	t.Run("2-slot batched decode declines NoEvict when both slots hold main sessions", func(t *testing.T) {
		m, _ := loadWithCopyFake(t, 2, "")
		if n := m.EnableResidentConcurrency(2); n < 2 {
			t.Skipf("batched concurrency = %d, want 2", n)
		}
		_, _, _, _, _, _, vocab := m.Dims()

		convA1 := snapToks(256, 31, vocab)
		rA1, _ := genWithScope(t, m, KVScope{}, convA1, 6)
		convB1 := snapToks(256, 41, vocab)
		rB1, _ := genWithScope(t, m, KVScope{}, convB1, 6)

		ch, gen := m.Generate(WithKVScope(context.Background(), KVScope{ReadOnly: true, NoEvict: true}), snapToks(128, 51, vocab), 6, SamplingParams{})
		var emitted []int
		for tok := range ch {
			emitted = append(emitted, tok)
		}
		if len(emitted) != 0 || !errors.Is(gen.Err(), ErrKVNoEvictDeclined) {
			t.Fatalf("2-slot batched full of mains: emitted=%d err=%v, want 0 tokens and ErrKVNoEvictDeclined", len(emitted), gen.Err())
		}

		// Both A and B retain 100% prefix reuse.
		convA2 := append(append(slices.Clone(convA1), rA1...), snapToks(24, 32, vocab)...)
		if _, gA2 := genWithScope(t, m, KVScope{}, convA2, 4); gA2.PrefillReused != len(convA1)+len(rA1) {
			t.Fatalf("conv A turn 2 reused %d, want %d", gA2.PrefillReused, len(convA1)+len(rA1))
		}
		convB2 := append(append(slices.Clone(convB1), rB1...), snapToks(24, 42, vocab)...)
		if _, gB2 := genWithScope(t, m, KVScope{}, convB2, 4); gB2.PrefillReused != len(convB1)+len(rB1) {
			t.Fatalf("conv B turn 2 reused %d, want %d", gB2.PrefillReused, len(convB1)+len(rB1))
		}
	})
}
