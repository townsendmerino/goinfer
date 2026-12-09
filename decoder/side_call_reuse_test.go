package decoder

import (
	"context"
	"fmt"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
)

// windowCopyFake is copyFake with a per-slot sliding-window horizon: slot s can serve prefix only when
// len(hist[s])-prefix <= rollback (448 rows, RollbackFloor).
type windowCopyFake struct {
	*copyFake
	rollback int
}

func (f *windowCopyFake) ResidentSubsystems() ResidentSubsystems { return selfSubsystems(f) }
func (f *windowCopyFake) ReusableKVSlotAvailable() bool          { return true }

func (f *windowCopyFake) ReusableKV(prefix int) int {
	return f.ReusableKVSlot(f.bound, prefix)
}

func (f *windowCopyFake) ReusableKVSlot(slot, prefix int) int {
	f.enter()
	defer f.leave()
	if prefix <= 0 || slot < 0 || slot >= len(f.hist) || prefix > len(f.hist[slot]) {
		return 0
	}
	if f.rollback > 0 && len(f.hist[slot])-prefix > f.rollback {
		return 0
	}
	return prefix
}

type windowCopyBackend struct {
	Backend
	rf       *windowCopyFake
	slots    int
	rollback int
}

func (b *windowCopyBackend) BuildResident(m *Model) (ResidentForward, bool, error) {
	_, _, _, _, _, _, vocab := m.Dims()
	cf := &copyFake{mc3Fake: newMC3Fake(vocab, b.slots)}
	b.rf = &windowCopyFake{copyFake: cf, rollback: b.rollback}
	return b.rf, true, nil
}

func (b *windowCopyBackend) Close() error { return nil }

func loadWithWindowCopyFake(t *testing.T, slots, rollback int) (*Model, *windowCopyFake) {
	t.Helper()
	be := &windowCopyBackend{slots: slots, rollback: rollback}
	name := fmt.Sprintf("fake-wincopy-%d", mc3FakeBackends.Add(1))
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
		t.Fatalf("Load with windowCopyFake: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	if !m.ResidentActive() {
		t.Skip("fixture is not resident-eligible")
	}
	m.w.Arch.SlidingWindow = 512
	return m, be.rf
}

func genWithScope(t *testing.T, m *Model, sc KVScope, prompt []int, maxTok int) ([]int, *Generation) {
	t.Helper()
	ch, gen := m.Generate(WithKVScope(context.Background(), sc), prompt, maxTok, SamplingParams{})
	var out []int
	for id := range ch {
		out = append(out, id)
	}
	if err := gen.Err(); err != nil {
		t.Fatalf("generate: %v", err)
	}
	return out, gen
}

func TestSideCall_ephemeralSlotsEvictedBeforeMainConversation(t *testing.T) {
	t.Run("multiple side calls leave active conversation intact", func(t *testing.T) {
		m, _ := loadWithCopyFake(t, 2, "")
		_, _, _, _, _, _, vocab := m.Dims()

		mainT1 := snapToks(320, 11, vocab)
		r1, _ := genWithScope(t, m, KVScope{}, mainT1, 8)

		// Two consecutive unrelated ReadOnly side-calls must share the ephemeral slot, never evicting mainT1's slot.
		genWithScope(t, m, KVScope{ReadOnly: true}, snapToks(96, 21, vocab), 6)
		genWithScope(t, m, KVScope{ReadOnly: true}, snapToks(112, 22, vocab), 6)

		mainT2 := append(append(slices.Clone(mainT1), r1...), snapToks(48, 12, vocab)...)
		got, g2 := genWithScope(t, m, KVScope{}, mainT2, 8)
		wantReuse := len(mainT1) + len(r1)
		if g2.PrefillReused != wantReuse {
			t.Fatalf("main turn 2 reused %d tokens after two side-calls, want %d", g2.PrefillReused, wantReuse)
		}

		mc, _ := loadWithCopyFake(t, 1, "")
		want, _ := genWithScope(t, mc, KVScope{}, mainT2, 8)
		if !slices.Equal(got, want) {
			t.Fatalf("main turn 2 reply %v differs from cold %v", got, want)
		}
	})

	t.Run("new main conversation evicts ephemeral side call before older main conversation", func(t *testing.T) {
		m, _ := loadWithCopyFake(t, 2, "")
		_, _, _, _, _, _, vocab := m.Dims()

		convA1 := snapToks(320, 31, vocab)
		rA1, _ := genWithScope(t, m, KVScope{}, convA1, 8)

		// Side-call takes slot 1 at a newer tick than convA1.
		genWithScope(t, m, KVScope{ReadOnly: true}, snapToks(96, 41, vocab), 6)

		// New main conversation B must evict the ephemeral side-call in slot 1, keeping convA1 in slot 0.
		convB1 := snapToks(256, 51, vocab)
		rB1, _ := genWithScope(t, m, KVScope{}, convB1, 8)

		convA2 := append(append(slices.Clone(convA1), rA1...), snapToks(32, 32, vocab)...)
		_, gA2 := genWithScope(t, m, KVScope{}, convA2, 6)
		if want := len(convA1) + len(rA1); gA2.PrefillReused != want {
			t.Fatalf("conv A turn 2 reused %d, want %d", gA2.PrefillReused, want)
		}

		convB2 := append(append(slices.Clone(convB1), rB1...), snapToks(32, 52, vocab)...)
		_, gB2 := genWithScope(t, m, KVScope{}, convB2, 6)
		if want := len(convB1) + len(rB1); gB2.PrefillReused != want {
			t.Fatalf("conv B turn 2 reused %d, want %d", gB2.PrefillReused, want)
		}
	})

	t.Run("cascading side calls on full pool displace at most one main conversation", func(t *testing.T) {
		m, _ := loadWithCopyFake(t, 2, "")
		_, _, _, _, _, _, vocab := m.Dims()

		convA1 := snapToks(320, 61, vocab)
		genWithScope(t, m, KVScope{}, convA1, 8)
		convB1 := snapToks(320, 71, vocab)
		rB1, _ := genWithScope(t, m, KVScope{}, convB1, 8)

		// Three unrelated side-calls arrive: the first has to take the oldest slot (convA1),
		// and the remaining side-calls must reuse that ephemeral slot without touching convB1.
		for i := range 3 {
			genWithScope(t, m, KVScope{ReadOnly: true}, snapToks(80+i*16, 80+i, vocab), 6)
		}

		convB2 := append(append(slices.Clone(convB1), rB1...), snapToks(32, 72, vocab)...)
		_, gB2 := genWithScope(t, m, KVScope{}, convB2, 6)
		if want := len(convB1) + len(rB1); gB2.PrefillReused != want {
			t.Fatalf("conv B turn 2 reused %d after 3 cascading side-calls, want %d", gB2.PrefillReused, want)
		}
	})
}

func TestSideCall_inContextReadOnlyForkPreservesWindowedMainSlot(t *testing.T) {
	m, _ := loadWithWindowCopyFake(t, 2, kvmgr.RollbackFloor)
	_, _, _, _, _, _, vocab := m.Dims()

	mainT1 := snapToks(640, 15, vocab)
	r1, _ := genWithScope(t, m, KVScope{}, mainT1, 6)
	committed := append(slices.Clone(mainT1), r1...) // 646 rows in slot 0

	// An in-context ReadOnly summary fork extends committed by 64 prompt tokens and decodes 420 tokens
	// (484 rows past committed > 448 RollbackFloor). Running in slot 0 would scroll slot 0's sliding window
	// past committed; forking into spare slot 1 shares the 640 published rows and leaves slot 0 untouched.
	sidePrompt := append(slices.Clone(committed), snapToks(64, 91, vocab)...)
	sideGot, gSide := genWithScope(t, m, KVScope{ReadOnly: true}, sidePrompt, 420)
	if gSide.PrefillShared != 640 || gSide.PrefillReused != 640 {
		t.Errorf("side fork reused %d (shared %d), want 640 copied into spare slot", gSide.PrefillReused, gSide.PrefillShared)
	}

	mc, _ := loadWithWindowCopyFake(t, 1, kvmgr.RollbackFloor)
	sideWant, _ := genWithScope(t, mc, KVScope{}, sidePrompt, 420)
	if !slices.Equal(sideGot, sideWant) {
		t.Fatalf("side fork reply differs from cold")
	}

	mainT2 := append(slices.Clone(committed), snapToks(48, 16, vocab)...)
	got2, g2 := genWithScope(t, m, KVScope{}, mainT2, 8)
	if g2.PrefillReused != len(committed) {
		t.Fatalf("main turn 2 reused %d after windowed side fork, want %d", g2.PrefillReused, len(committed))
	}
	mc2, _ := loadWithWindowCopyFake(t, 1, kvmgr.RollbackFloor)
	want2, _ := genWithScope(t, mc2, KVScope{}, mainT2, 8)
	if !slices.Equal(got2, want2) {
		t.Fatalf("main turn 2 reply %v differs from cold %v", got2, want2)
	}
}

func TestSideCall_preambleSnapshotSurvivesPostCompactionTurn(t *testing.T) {
	m, _ := loadWithSnapFakeMarked(t, 1<<30, "", step2Floor, step2Align, 64, false)
	_, _, _, _, _, _, vocab := m.Dims()

	// Turn 1 takes the system-and-tools boundary snapshot at 896 rows (1000 / 128 * 128).
	a := step2Prompt(vocab, 700, 2)
	step2Gen(t, m, a, step2Boundary)
	step2Gen(t, m, snapToks(300, 3, vocab), 0) // displaces slot 0

	// Post-compaction turn y shares the 1000-token preamble and runs to 1460 tokens without firing a boundary mark
	// (e.g., unscoped or tail within slack): it restores 896 rows and takes an end snapshot at 1408 rows.
	y := step2Prompt(vocab, 460, 9)
	if _, gy := step2Gen(t, m, y, 0); gy.KVSnapRestored != 896 {
		t.Fatalf("first post-compaction turn restored %d, want 896", gy.KVSnapRestored)
	}
	step2Gen(t, m, snapToks(300, 4, vocab), 0) // displaces slot 0 again

	// A second compaction or new conversation sharing only the 950-token leading preamble (below 1408 - 448 = 960)
	// still needs the 896-row preamble snapshot to survive rather than being replaced by y's 1408-row end snapshot.
	z := append(slices.Clone(a[:950]), snapToks(600, 11, vocab)...)
	replyZ, gz := step2Gen(t, m, z, 950)
	st, _ := m.KVSnapshotStats()
	if gz.KVSnapRestored != 896 || st.Unqualified != 0 {
		t.Fatalf("second post-compaction turn restored %d (unqualified %d), want 896 and 0", gz.KVSnapRestored, st.Unqualified)
	}

	m0, _ := loadWithSnapFakeMarked(t, 0, "", step2Floor, step2Align, 64, false)
	wantZ, _ := step2Gen(t, m0, z, 950)
	if !slices.Equal(replyZ, wantZ) {
		t.Fatalf("restored reply %v differs from cold %v", replyZ, wantZ)
	}
}

func TestSideCall_readOnlySkipsRecurrentPrefillCutsAndPreservesKeep(t *testing.T) {
	m, rf := loadRecurrentSnapFakeAlign(t, true, 1<<40, 128)
	_, _, _, _, _, _, vocab := m.Dims()

	a := snapToks(1236, 11, vocab)
	msgRun(t, m, a, KVScope{Boundary: 700, MsgBoundary: 1000, Keep: 1230})
	b35Held(t, m, 640, 960, 1216)

	countPasses := func() int {
		n := 0
		for _, ev := range rf.events {
			if ev == 'P' {
				n++
			}
		}
		return n
	}
	takenBefore := rf.taken
	stBefore, _ := m.KVSnapshotStats()
	heldDeclinedBefore := stBefore.Declined["held"]
	passesBefore := countPasses()

	// An in-context ReadOnly side-call carrying Boundary/MsgBoundary/Keep restores Keep (1216),
	// runs its remaining 214-row suffix in passes of 128 without an extra mid-prefill snapshot cut at Keep (1408),
	// takes no snapshots, records no spurious "held" declines, and keeps 1216 intact.
	side := append(slices.Clone(a[:1230]), snapToks(200, 31, vocab)...)
	_, sideReused := msgRun(t, m, side, KVScope{Boundary: 700, MsgBoundary: 1230, Keep: len(side) - 4, ReadOnly: true})
	if sideReused != 1216 {
		t.Fatalf("read-only side call reused %d, want 1216", sideReused)
	}
	// Without a snapshot cut, PrefillLast ingests the 214-row suffix in 1 call; a Keep cut at 1408 splits it into 2 PrefillLast calls.
	if gotPasses := countPasses() - passesBefore; gotPasses != 1 {
		t.Fatalf("read-only side call ran %d prefill calls, want 1 (no snapshot cut)", gotPasses)
	}
	stMid, _ := m.KVSnapshotStats()
	if rf.taken != takenBefore || stMid.Declined["held"] != heldDeclinedBefore {
		t.Fatalf("read-only side call took %d snapshots and added %d held declines; want 0 and 0",
			rf.taken-takenBefore, stMid.Declined["held"]-heldDeclinedBefore)
	}
	b35Held(t, m, 640, 960, 1216)

	// Next real main turn still restores the 1216 Keep snapshot.
	next := append(slices.Clone(a[:1230]), snapToks(80, 13, vocab)...)
	got, nextReused := msgRun(t, m, next, KVScope{Boundary: 700, MsgBoundary: 1230, Keep: len(next) - 4})
	if nextReused != 1216 {
		t.Fatalf("main turn 2 reused %d after read-only side call, want 1216", nextReused)
	}
	if want := b35Cold(t, next); !slices.Equal(got, want) {
		t.Fatalf("main turn 2 reply %v differs from cold %v", got, want)
	}
}
