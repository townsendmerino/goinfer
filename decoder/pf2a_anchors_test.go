package decoder

import (
	"slices"
	"testing"
)

// PF2a: prefix-anchored compaction and multi-anchor KV8 boundary-snapshot retention.

// TestPF2a_recurrentWarmContinuationsRetainBoundaryAndPreambleAnchors verifies that a multi-turn recurrent
// conversation continuing in-place in its slot (strict extension: Reuse > 0, SnapRows == 0) still retains its
// MsgBoundary and Keep anchors on each turn, protects the Preamble anchor from LRU eviction ahead of stale
// turn snapshots under a bounded budget, and produces bit-identical output on both interior observation
// masking and full compaction.
func TestPF2a_recurrentWarmContinuationsRetainBoundaryAndPreambleAnchors(t *testing.T) {
	// Budget holds ~3,500 rows (3,500 KiB): enough for Preamble (640) + two recent anchors (~1,216 + ~1,536),
	// not enough to keep every turn's snapshot forever.
	const budget = 3600 * 1024
	m, rf := loadRecurrentSnapFakeAlign(t, true, budget, 128)
	_, _, _, _, _, _, vocab := m.Dims()

	const boundary = 700 // rounds down to 640

	// Turn 1 (cold): 1,000 ids, Boundary=700 (640), Keep=996 (960).
	p1 := snapToks(1000, 11, vocab)
	r1, reused1 := msgRun(t, m, p1, KVScope{Boundary: boundary, Keep: len(p1) - 4})
	if reused1 != 0 {
		t.Fatalf("turn 1: reused %d, want 0 (cold)", reused1)
	}

	// Turn 2 (in-place strict extension of p1 + r1): Reuse == len(p1)+len(r1) > 0, SnapRows == 0.
	// MsgBoundary at 1,100 (1,088), Keep at len(p2)-4.
	p2 := append(append(slices.Clone(p1), r1...), snapToks(300, 12, vocab)...)
	r2, reused2 := msgRun(t, m, p2, KVScope{Boundary: boundary, MsgBoundary: 1100, Keep: len(p2) - 4})
	if reused2 != len(p1)+len(r1) {
		t.Fatalf("turn 2: reused %d, want strict in-place extension %d", reused2, len(p1)+len(r1))
	}

	// Turn 3 (in-place strict extension of p2 + r2): MsgBoundary at 1,400 (1,344), Keep at len(p3)-4 (1,536).
	p3 := append(append(slices.Clone(p2), r2...), snapToks(300, 13, vocab)...)
	_, reused3 := msgRun(t, m, p3, KVScope{Boundary: boundary, MsgBoundary: 1400, Keep: len(p3) - 4})
	if reused3 != len(p2)+len(r2) {
		t.Fatalf("turn 3: reused %d, want strict in-place extension %d", reused3, len(p2)+len(r2))
	}
	if st, _ := m.KVSnapshotStats(); st.Used > st.Budget {
		t.Fatalf("after turn 3: used %d exceeds budget %d", st.Used, st.Budget)
	}

	// Turn 4 (interior observation masking): keeps p3 through 1,400 (Turn 3's MsgBoundary) and replaces the
	// later tool output. Must restore Turn 3's retained 1,344-row boundary anchor instead of cold-prefilling.
	masked := append(slices.Clone(p3[:1400]), snapToks(200, 14, vocab)...)
	gotMasked, reusedMasked := msgRun(t, m, masked, KVScope{Boundary: boundary, MsgBoundary: 1400, Keep: len(masked) - 4})
	if reusedMasked != 1344 {
		t.Fatalf("observation-masked turn reused %d rows, want Turn 3's retained 1344-row boundary anchor", reusedMasked)
	}
	if want := b35Cold(t, masked); !slices.Equal(gotMasked, want) {
		t.Fatalf("observation-masked reply %v differs from cold %v", gotMasked, want)
	}

	// Turn 5 (full compaction): keeps only the system+tools preamble (700 ids) + summary.
	// Even after budget eviction of older turn snapshots, the Preamble anchor (640) must survive and be restored.
	compacted := append(slices.Clone(p1[:boundary]), snapToks(400, 15, vocab)...)
	gotComp, reusedComp := msgRun(t, m, compacted, KVScope{Boundary: boundary, Keep: len(compacted) - 4})
	if reusedComp != 640 || rf.restored < 2 {
		t.Fatalf("compacted turn reused %d rows (restores=%d), want retained preamble anchor 640", reusedComp, rf.restored)
	}
	if want := b35Cold(t, compacted); !slices.Equal(gotComp, want) {
		t.Fatalf("compacted reply %v differs from cold %v", gotComp, want)
	}
	if st, _ := m.KVSnapshotStats(); st.Used > st.Budget {
		t.Fatalf("after compaction: used %d exceeds budget %d", st.Used, st.Budget)
	}
}

// TestPF2a_recurrentMsgBoundaryMatchingPriorKeepIsPreserved verifies that when Turn 2's MsgBoundary rounds
// down to the exact block already held by Turn 1's Keep snapshot, Turn 2's deeper Keep snapshot does not
// overwrite it, so a later edit of Turn 2's message restores that boundary.
func TestPF2a_recurrentMsgBoundaryMatchingPriorKeepIsPreserved(t *testing.T) {
	m, _ := loadRecurrentSnapFakeAlign(t, true, 1<<40, 128)
	_, _, _, _, _, _, vocab := m.Dims()

	// Turn 1: Keep=1196 -> 1152.
	p1 := snapToks(1200, 21, vocab)
	msgRun(t, m, p1, KVScope{Keep: 1196})
	b35Held(t, m, 1152)

	// Turn 2 restores 1152; its MsgBoundary is 1180 (rounds down to 1152 == from), Keep is len(p2)-4 (1472).
	p2 := append(slices.Clone(p1[:1196]), snapToks(300, 22, vocab)...)
	_, reused2 := msgRun(t, m, p2, KVScope{MsgBoundary: 1180, Keep: len(p2) - 4})
	if reused2 != 1152 {
		t.Fatalf("turn 2 reused %d, want 1152", reused2)
	}

	// Turn 3 rewrites Turn 2's last message (diverging at 1182): must restore 1152 instead of cold-prefilling.
	p3 := append(slices.Clone(p2[:1182]), snapToks(200, 23, vocab)...)
	got3, reused3 := msgRun(t, m, p3, KVScope{Keep: len(p3) - 4})
	if reused3 != 1152 {
		t.Fatalf("turn 3 (edited after MsgBoundary==prior Keep) reused %d, want 1152", reused3)
	}
	if want := b35Cold(t, p3); !slices.Equal(got3, want) {
		t.Fatalf("turn 3 reply %v differs from cold %v", got3, want)
	}
}

// TestPF2a_attentionShortTurn1ThenWarmGrowthAnchorsCompaction verifies that an attention model whose Turn 1
// was shorter than kvSnapMinPrompt still captures a preamble anchor when Turn 2 grows past the threshold
// in-place, so a later compaction after slot displacement reuses the anchor with bit-identical output.
func TestPF2a_attentionShortTurn1ThenWarmGrowthAnchorsCompaction(t *testing.T) {
	m, _ := loadWithSnapFakeMarked(t, 1<<30, "", step2Floor, step2Align, 64, false)
	_, _, _, _, _, _, vocab := m.Dims()

	// Turn 1 is under kvSnapMinPrompt (256 in tests), so no snapshot is taken.
	p1 := snapToks(200, 31, vocab)
	r1, g1 := step2Gen(t, m, p1, 0)
	if st, _ := m.KVSnapshotStats(); st.Held != 0 || g1.PrefillReused != 0 {
		t.Fatalf("turn 1: held %d, reused %d; want 0, 0", st.Held, g1.PrefillReused)
	}

	// Turn 2 extends Turn 1 in-place past kvSnapMinPrompt (1,040 ids, Boundary=1,000, tail 40 <= 448).
	p2 := append(append(slices.Clone(p1), r1...), snapToks(1040-len(p1)-len(r1), 32, vocab)...)
	_, g2 := step2Gen(t, m, p2, step2Boundary)
	if g2.PrefillReused != len(p1)+len(r1) {
		t.Fatalf("turn 2: reused %d, want in-place %d", g2.PrefillReused, len(p1)+len(r1))
	}
	if st, _ := m.KVSnapshotStats(); st.Held != 1 {
		t.Fatalf("after warm turn 2: held %d snapshots, want 1 preamble anchor", st.Held)
	}

	// Unrelated conversation displaces the single slot.
	step2Gen(t, m, snapToks(900, 33, vocab), 0)

	// Compaction keeps the 1,000-id preamble + summary: must restore 960 rows and match cold prefill.
	compacted := append(slices.Clone(p2[:step2Boundary]), snapToks(300, 34, vocab)...)
	got, gComp := step2Gen(t, m, compacted, step2Boundary)
	if gComp.KVSnapRestored != 960 {
		t.Fatalf("compacted turn restored %d rows, want 960", gComp.KVSnapRestored)
	}
	mCold, _ := loadWithSnapFakeMarked(t, 0, "", step2Floor, step2Align, 64, false)
	want, _ := step2Gen(t, mCold, compacted, step2Boundary)
	if !slices.Equal(got, want) {
		t.Fatalf("compacted reply %v differs from cold %v", got, want)
	}
}

// TestPF2a_attentionEndPreambleSnapshotNotOverwrittenByDeeperTurn verifies that on a windowed attention model,
// an end-of-prompt snapshot taken when the tail after Boundary fits within rollback slack is marked as a
// preamble anchor so a deeper turn restoring it does not replace it with a longer snapshot whose window can
// no longer serve the compaction boundary.
func TestPF2a_attentionEndPreambleSnapshotNotOverwrittenByDeeperTurn(t *testing.T) {
	m, _ := loadWithSnapFakeMarked(t, 1<<30, "", step2Floor, step2Align, 64, false)
	_, _, _, _, _, _, vocab := m.Dims()

	// Turn 1: Boundary=1,000, len=1,040 (tail 40 <= 448) -> end snapshot of 1,024 rows.
	a := step2Prompt(vocab, 40, 41)
	step2Gen(t, m, a, step2Boundary)

	// Displace slot, then run a much longer turn (2,200 ids) that restores 960 rows from the 1,024-row snapshot
	// and takes a deeper 2,176-row snapshot. It must NOT overwrite the 1,024-row preamble anchor.
	j := snapToks(900, 42, vocab)
	step2Gen(t, m, j, 0)
	deep := step2Prompt(vocab, 1200, 43)
	step2Gen(t, m, deep, 0) // Boundary=0 so it takes an end snapshot of 2,176 rows
	step2Gen(t, m, j, 0)

	// Compaction keeping Boundary=1,000 + summary: 2,176 cannot serve 960 on this windowed fake (2176-960 > 448),
	// so reuse succeeds only if the 1,024-row preamble anchor was preserved.
	compacted := step2Prompt(vocab, 300, 44)
	got, gComp := step2Gen(t, m, compacted, step2Boundary)
	if gComp.KVSnapRestored != 960 {
		t.Fatalf("compacted turn restored %d rows, want 960 from preserved preamble anchor", gComp.KVSnapRestored)
	}
	mCold, _ := loadWithSnapFakeMarked(t, 0, "", step2Floor, step2Align, 64, false)
	want, _ := step2Gen(t, mCold, compacted, step2Boundary)
	if !slices.Equal(got, want) {
		t.Fatalf("compacted reply %v differs from cold %v", got, want)
	}
}
