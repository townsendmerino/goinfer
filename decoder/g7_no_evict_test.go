package decoder

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync/atomic"
	"testing"
)

type noEvictTrackResident struct {
	*fakeResident
	noEvict             [1]bool
	ephem               [1]bool
	failPrefillPoolFull bool
	failDecodeAfter     int
	decodeCalls         int
}

func (f *noEvictTrackResident) ResidentSubsystems() ResidentSubsystems { return selfSubsystems(f) }
func (f *noEvictTrackResident) SetKVSlotNoEvict(slot int, on bool) {
	if slot == 0 {
		f.noEvict[0] = on
	}
}
func (f *noEvictTrackResident) SetKVSlotEphemeral(slot int, ephemeral bool) {
	if slot == 0 {
		f.ephem[0] = ephemeral
	}
}
func (f *noEvictTrackResident) PrefillLastAvailable() bool { return f.failPrefillPoolFull }
func (f *noEvictTrackResident) PrefillLast(_ context.Context, _ [][]float32, _ int) ([]float32, error) {
	if f.failPrefillPoolFull {
		return nil, ErrKVPoolFull
	}
	return nil, errors.New("unused")
}
func (f *noEvictTrackResident) Forward(embedding []float32, pos int) ([]float32, error) {
	if f.failPrefillPoolFull {
		return nil, ErrKVPoolFull
	}
	if f.failDecodeAfter > 0 {
		f.decodeCalls++
		if f.decodeCalls > f.failDecodeAfter {
			return nil, ErrKVPoolFull
		}
	}
	return f.fakeResident.Forward(embedding, pos)
}
func (f *noEvictTrackResident) ForwardMRoPE(embedding []float32, pos, ropePos int) ([]float32, error) {
	f.lastRopePos = ropePos
	return f.Forward(embedding, pos)
}

type noEvictTrackBackend struct {
	Backend
	rf *noEvictTrackResident
}

func (b *noEvictTrackBackend) BuildResident(m *Model) (ResidentForward, bool, error) {
	_, _, _, _, _, _, vocab := m.Dims()
	b.rf = &noEvictTrackResident{fakeResident: &fakeResident{vocab: vocab}}
	return b.rf, true, nil
}
func (b *noEvictTrackBackend) Close() error { return nil }

func loadWithNoEvictTrackResident(t *testing.T) (*Model, *noEvictTrackResident) {
	t.Helper()
	be := &noEvictTrackBackend{}
	name := fmt.Sprintf("fake-noevict-track-%d", mc3FakeBackends.Add(1))
	RegisterBackend(name, func() (Backend, error) {
		cpu, err := NewBackend("cpu")
		if err != nil {
			return nil, err
		}
		be.Backend = cpu
		return be, nil
	})
	m, err := Load(tinyFixture(t), Options{Backend: name})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	return m, be.rf
}

func TestG7_ResidentNoEvict_PrefillPoolFullVsDecodePoolFull(t *testing.T) {
	t.Run("prefill ErrKVPoolFull under NoEvict returns ErrKVNoEvictDeclined", func(t *testing.T) {
		m, rf := loadWithNoEvictTrackResident(t)
		rf.failPrefillPoolFull = true
		_, _, _, _, _, _, vocab := m.Dims()

		ch, gen := m.Generate(WithKVScope(context.Background(), KVScope{ReadOnly: true, NoEvict: true}), snapToks(32, 1, vocab), 8, SamplingParams{})
		var emitted []int
		for tok := range ch {
			emitted = append(emitted, tok)
		}
		if len(emitted) != 0 || !errors.Is(gen.Err(), ErrKVNoEvictDeclined) || gen.BudgetClamped {
			t.Fatalf("prefill pool full under NoEvict: emitted=%d err=%v clamped=%v, want 0 tokens + ErrKVNoEvictDeclined + !clamped",
				len(emitted), gen.Err(), gen.BudgetClamped)
		}
		if rf.noEvict[0] {
			t.Fatalf("noEvict leaked true after prefill ErrKVPoolFull")
		}
	})

	t.Run("decode ErrKVPoolFull after tokens emitted clamps cleanly to length", func(t *testing.T) {
		m, rf := loadWithNoEvictTrackResident(t)
		prompt := snapToks(8, 2, m.w.Arch.VocabSize)
		// 8 prefill Forward calls + 2 decode Forward calls before ErrKVPoolFull.
		rf.failDecodeAfter = len(prompt) + 2

		ch, gen := m.Generate(WithKVScope(context.Background(), KVScope{ReadOnly: true, NoEvict: true}), prompt, 8, SamplingParams{})
		var emitted []int
		for tok := range ch {
			emitted = append(emitted, tok)
		}
		if len(emitted) < 2 || gen.Err() != nil || !gen.BudgetClamped {
			t.Fatalf("decode pool full under NoEvict: emitted=%d err=%v clamped=%v, want >=2 tokens + nil err + clamped",
				len(emitted), gen.Err(), gen.BudgetClamped)
		}
		if rf.noEvict[0] {
			t.Fatalf("noEvict leaked true after decode ErrKVPoolFull")
		}
	})
}

func TestG7_ResidentNoEvict_MultimodalPaths(t *testing.T) {
	noEvictCtx := WithKVScope(context.Background(), KVScope{ReadOnly: true, NoEvict: true})

	t.Run("GenerateVL declines when main slot present and clears noEvict when admitted", func(t *testing.T) {
		m, g := loadGemma3VLTiny(t)
		rf := &noEvictTrackResident{fakeResident: &fakeResident{vocab: m.w.Arch.VocabSize}}
		m.resident = rf
		mainSeq := []int{1, 2, 3, 4}
		m.setBoundSeqForTest(mainSeq, nil, nil)

		features := func() ([]float32, error) { return g.ImageFeatures, nil }
		ch, gen := m.GenerateVL(noEvictCtx, g.InputIDs, g.ImageTokenStart, g.MMTokens, 0, features, 4, SamplingParams{Temperature: 0})
		var emitted []int
		for id := range ch {
			emitted = append(emitted, id)
		}
		if len(emitted) != 0 || !errors.Is(gen.Err(), ErrKVNoEvictDeclined) {
			t.Fatalf("GenerateVL NoEvict with main slot: emitted=%d err=%v, want 0 + ErrKVNoEvictDeclined", len(emitted), gen.Err())
		}
		if !slices.Equal(m.boundIDsForTest(), mainSeq) {
			t.Fatalf("slot 0 mutated: got %v, want %v", m.boundIDsForTest(), mainSeq)
		}
		if len(rf.uploadKVs) != 0 || rf.forwards != 0 || rf.noEvict[0] || atomic.LoadInt32(&m.resBusy) != 0 {
			t.Fatalf("resident touched or leaked: uploads=%d forwards=%d noEvict=%v busy=%d",
				len(rf.uploadKVs), rf.forwards, rf.noEvict[0], atomic.LoadInt32(&m.resBusy))
		}

		// Empty slot 0: NoEvict is admitted and clears noEvict on exit.
		m.resHost().ForgetIDs()
		ch2, gen2 := m.GenerateVL(noEvictCtx, g.InputIDs, g.ImageTokenStart, g.MMTokens, 0, features, 3, SamplingParams{Temperature: 0})
		var emitted2 []int
		for id := range ch2 {
			emitted2 = append(emitted2, id)
		}
		if gen2.Err() != nil || len(emitted2) == 0 || rf.noEvict[0] || atomic.LoadInt32(&m.resBusy) != 0 {
			t.Fatalf("GenerateVL NoEvict on empty slot: emitted=%d err=%v noEvict=%v busy=%d",
				len(emitted2), gen2.Err(), rf.noEvict[0], atomic.LoadInt32(&m.resBusy))
		}
	})

	t.Run("GenerateQwenVL declines when main slot present and clears noEvict when admitted", func(t *testing.T) {
		m, g := loadQwen25VLTiny(t)
		rf := &noEvictTrackResident{fakeResident: &fakeResident{vocab: m.w.Arch.VocabSize}}
		m.resident = rf
		mainSeq := []int{5, 6, 7, 8}
		m.setBoundSeqForTest(mainSeq, nil, nil)

		features := func() ([]float32, error) { return g.ImageFeatures, nil }
		ch, gen := m.GenerateQwenVL(noEvictCtx, g.InputIDs, g.ImageStart, g.NImageTokens, 0, features, g.GridTHW, 2, g.ImageToken, 3, SamplingParams{Temperature: 0})
		var emitted []int
		for id := range ch {
			emitted = append(emitted, id)
		}
		if len(emitted) != 0 || !errors.Is(gen.Err(), ErrKVNoEvictDeclined) {
			t.Fatalf("GenerateQwenVL NoEvict with main slot: emitted=%d err=%v, want 0 + ErrKVNoEvictDeclined", len(emitted), gen.Err())
		}
		if !slices.Equal(m.boundIDsForTest(), mainSeq) || len(rf.uploadKVs) != 0 || rf.forwards != 0 || rf.noEvict[0] || atomic.LoadInt32(&m.resBusy) != 0 {
			t.Fatalf("QwenVL mutated slot or leaked state: ids=%v uploads=%d forwards=%d noEvict=%v busy=%d",
				m.boundIDsForTest(), len(rf.uploadKVs), rf.forwards, rf.noEvict[0], atomic.LoadInt32(&m.resBusy))
		}

		m.resHost().ForgetIDs()
		ch2, gen2 := m.GenerateQwenVL(noEvictCtx, g.InputIDs, g.ImageStart, g.NImageTokens, 0, features, g.GridTHW, 2, g.ImageToken, 3, SamplingParams{Temperature: 0})
		var emitted2 []int
		for id := range ch2 {
			emitted2 = append(emitted2, id)
		}
		if gen2.Err() != nil || len(emitted2) == 0 || rf.noEvict[0] || atomic.LoadInt32(&m.resBusy) != 0 {
			t.Fatalf("GenerateQwenVL NoEvict on empty slot: emitted=%d err=%v noEvict=%v busy=%d",
				len(emitted2), gen2.Err(), rf.noEvict[0], atomic.LoadInt32(&m.resBusy))
		}
	})

	t.Run("GenerateGemma4VL declines when main slot present and clears noEvict when admitted", func(t *testing.T) {
		m, err := Load("../testdata/gemma4-moe-kv-tiny", Options{})
		if err != nil {
			t.Fatalf("Load gemma4-moe-kv-tiny: %v", err)
		}
		t.Cleanup(func() { _ = m.Close() })
		m.w.Cfg.UseBidirectionalAttention = "vision"
		rf := &noEvictTrackResident{fakeResident: &fakeResident{vocab: m.w.Arch.VocabSize}}
		m.resident = rf
		mainSeq := []int{9, 10, 11, 12}
		m.setBoundSeqForTest(mainSeq, nil, nil)

		ids, pos, n, features := syntheticGemma4Image(m)
		ch, gen := m.GenerateGemma4VL(noEvictCtx, ids, pos, n, 0, features, 3, SamplingParams{Temperature: 0})
		var emitted []int
		for id := range ch {
			emitted = append(emitted, id)
		}
		if len(emitted) != 0 || !errors.Is(gen.Err(), ErrKVNoEvictDeclined) {
			t.Fatalf("GenerateGemma4VL NoEvict with main slot: emitted=%d err=%v, want 0 + ErrKVNoEvictDeclined", len(emitted), gen.Err())
		}
		if !slices.Equal(m.boundIDsForTest(), mainSeq) || len(rf.uploadKVs) != 0 || rf.forwards != 0 || rf.noEvict[0] || atomic.LoadInt32(&m.resBusy) != 0 {
			t.Fatalf("Gemma4VL mutated slot or leaked state: ids=%v uploads=%d forwards=%d noEvict=%v busy=%d",
				m.boundIDsForTest(), len(rf.uploadKVs), rf.forwards, rf.noEvict[0], atomic.LoadInt32(&m.resBusy))
		}

		m.resHost().ForgetIDs()
		ch2, gen2 := m.GenerateGemma4VL(noEvictCtx, ids, pos, n, 0, features, 3, SamplingParams{Temperature: 0})
		var emitted2 []int
		for id := range ch2 {
			emitted2 = append(emitted2, id)
		}
		if gen2.Err() != nil || len(emitted2) == 0 || rf.noEvict[0] || atomic.LoadInt32(&m.resBusy) != 0 {
			t.Fatalf("GenerateGemma4VL NoEvict on empty slot: emitted=%d err=%v noEvict=%v busy=%d",
				len(emitted2), gen2.Err(), rf.noEvict[0], atomic.LoadInt32(&m.resBusy))
		}
	})
}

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
