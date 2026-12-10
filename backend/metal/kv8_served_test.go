//go:build darwin && goinfer_testhooks

package metal

import (
	"context"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// The served path of a recurrent model's prefix snapshots: Generate takes them between the segments of a cold prefill (Metal offers
// marks to these models only), and a later turn restores one and equals a cold prefill of that turn.

// kv8ServedFixtures are the recurrent models: Gated-DeltaNet, Mamba-2 and the two short-conv shapes.
var kv8ServedFixtures = append(slices.Clone(kv8aFixtures), kv8ShortConvFixtures...)

// kv8ServedLoad loads fixture with a prefix-snapshot store and the default context, which holds the prompts past the store's
// 2,048-token floor that these tests use.
func kv8ServedLoad(t *testing.T, fixture string) (*decoder.Model, *metalResident) {
	t.Helper()
	m, err := decoder.Load(filepath.Join("../../testdata", fixture), decoder.Options{Backend: "metal", Quant: "int4", KVHostBytes: 1 << 30})
	if err != nil {
		t.Fatalf("load %s: %v", fixture, err)
	}
	t.Cleanup(func() { m.Close() })
	a, ok := m.ResidentForwardForTest().(*metalResident)
	if !ok {
		t.Fatalf("%s not Metal-resident: %s", fixture, m.ResidentDecline())
	}
	if a.r.ctxCap < 2560 {
		t.Fatalf("%s: a %d-position cache, under the 2,560 these gates use", fixture, a.r.ctxCap)
	}
	return m, a
}

// kv8ServedGen generates eight tokens for prompt under sc.
func kv8ServedGen(t *testing.T, m *decoder.Model, prompt []int, sc decoder.KVScope) ([]int, *decoder.Generation) {
	t.Helper()
	ch, gen := m.Generate(decoder.WithKVScope(context.Background(), sc), prompt, 8, decoder.SamplingParams{})
	var ids []int
	for id := range ch {
		ids = append(ids, id)
	}
	if err := gen.Err(); err != nil {
		t.Fatalf("generate: %v", err)
	}
	return ids, gen
}

// kv8ServedState is what a turn leaves: its reply, every live recurrent buffer, and the attention K/V rows of its prompt.
type kv8ServedState struct {
	reply []int
	rec   [][]float32
	kv    [][]byte
}

func kv8ServedRead(t *testing.T, a *metalResident, reply []int, n int) kv8ServedState {
	t.Helper()
	a.r.stopExec()
	var rec [][]float32
	for _, b := range a.r.recurrentSlotBufs(-1) {
		rec = append(rec, slices.Clone(b.Floats()))
	}
	if len(rec) == 0 {
		t.Fatal("compared no recurrent state: the fixture must have recurrent layers")
	}
	return kv8ServedState{reply: reply, rec: rec, kv: kv8ShortConvKV(t, a, n)}
}

func kv8ServedEqual(t *testing.T, what string, got, want kv8ServedState) {
	t.Helper()
	if !slices.Equal(got.reply, want.reply) {
		t.Errorf("%s: reply %v, cold %v", what, got.reply, want.reply)
	}
	if !kv8aSame(got.rec, want.rec) {
		t.Errorf("%s: the recurrent state differs from a cold prefill's", what)
	}
	if !kv8ShortConvSameKV(got.kv, want.kv) {
		t.Errorf("%s: the attention K/V rows differ from a cold prefill's", what)
	}
}

// kv8ServedCold is prompt on a fresh model with no snapshot point asked for, so its prefill is not cut.
func kv8ServedCold(t *testing.T, fixture string, prompt []int) kv8ServedState {
	t.Helper()
	m, a := kv8ServedLoad(t, fixture)
	reply, g := kv8ServedGen(t, m, prompt, decoder.KVScope{})
	if g.PrefillReused != 0 {
		t.Fatalf("the cold arm reused %d rows", g.PrefillReused)
	}
	if st, _ := m.KVSnapshotStats(); len(st.Snapshots) != 0 {
		t.Fatalf("the cold arm took %d snapshots, want an uncut prefill", len(st.Snapshots))
	}
	return kv8ServedRead(t, a, reply, len(prompt))
}

func kv8ServedHeld(m *decoder.Model) []int {
	st, _ := m.KVSnapshotStats()
	var held []int
	for _, s := range st.Snapshots {
		held = append(held, s.Rows)
	}
	slices.Sort(held)
	return held
}

// TestKV8Served_metalRestoreAtKeepEqualsCold: turn 1 leaves a snapshot at Keep, taken between the two segments its prefill was cut
// into, and turn 2, which shares the rows under it, restores it. Both turns equal an uncut cold prefill of the same prompt in reply,
// recurrent state and K/V rows.
func TestKV8Served_metalRestoreAtKeepEqualsCold(t *testing.T) {
	requireMetal(t)
	for _, fixture := range kv8ServedFixtures {
		t.Run(filepath.Base(fixture), func(t *testing.T) {
			m, a := kv8ServedLoad(t, fixture)
			if !m.KeepsRecurrentSnapshots() {
				t.Fatalf("%s: snapshots do not carry the recurrent state", fixture)
			}
			_, _, _, _, _, _, vocab := m.Dims()
			const nA, nB, shared = 2400, 2500, 2397
			keepQ := (nA - 4) / 64 * 64
			first := kv8aIDs(1, nA, vocab)
			second := append(slices.Clone(first[:shared]), kv8aIDs(2, nB-shared, vocab)...)

			reply, g := kv8ServedGen(t, m, first, decoder.KVScope{Keep: nA - 4})
			if g.PrefillReused != 0 {
				t.Fatalf("turn 1 reused %d rows, want a cold prefill", g.PrefillReused)
			}
			if held, want := kv8ServedHeld(m), []int{keepQ}; !slices.Equal(held, want) {
				t.Fatalf("turn 1 left snapshots of %v rows, want %v", held, want)
			}
			kv8ServedEqual(t, "turn 1, cut at Keep", kv8ServedRead(t, a, reply, nA), kv8ServedCold(t, fixture, first))

			reply, g = kv8ServedGen(t, m, second, decoder.KVScope{Keep: nB - 4})
			if g.PrefillReused != keepQ || g.KVSnapRestored != keepQ {
				t.Fatalf("turn 2 reused %d rows, snapshot restored %d: want Keep's %d", g.PrefillReused, g.KVSnapRestored, keepQ)
			}
			kv8ServedEqual(t, "turn 2, restored", kv8ServedRead(t, a, reply, nB), kv8ServedCold(t, fixture, second))
		})
	}
}

// TestKV8Served_metalRestoreAtPreambleAndMessageEqualsCold: one cold prefill takes the preamble's, the last message's and Keep's
// snapshots in turn, and a later request that parts after the preamble, or after the message's start, restores that one and equals a
// cold prefill of its own prompt. The marks are the host's and the same for every recurrent family, so this runs on the two quick
// fixtures; TestKV8Served_metalRestoreAtKeepEqualsCold holds the cut and restore on all four.
func TestKV8Served_metalRestoreAtPreambleAndMessageEqualsCold(t *testing.T) {
	requireMetal(t)
	for _, fixture := range kv8aFixtures {
		t.Run(filepath.Base(fixture), func(t *testing.T) {
			const nA, nB, preamble, msg = 2400, 2500, 700, 1500
			preQ, msgQ, keepQ := preamble/64*64, msg/64*64, (nA-4)/64*64
			for _, c := range []struct {
				name           string
				shared, wantAt int
			}{{"preamble", preamble + 3, preQ}, {"message", msg + 3, msgQ}} {
				t.Run(c.name, func(t *testing.T) {
					m, a := kv8ServedLoad(t, fixture)
					_, _, _, _, _, _, vocab := m.Dims()
					first := kv8aIDs(1, nA, vocab)
					second := append(slices.Clone(first[:c.shared]), kv8aIDs(2, nB-c.shared, vocab)...)
					kv8ServedGen(t, m, first, decoder.KVScope{Keep: nA - 4, MsgBoundary: msg, Boundary: preamble})
					if held, want := kv8ServedHeld(m), []int{preQ, msgQ, keepQ}; !slices.Equal(held, want) {
						t.Fatalf("turn 1 left snapshots of %v rows, want %v", held, want)
					}
					reply, g := kv8ServedGen(t, m, second, decoder.KVScope{Keep: nB - 4, MsgBoundary: 1700, Boundary: preamble})
					if g.PrefillReused != c.wantAt || g.KVSnapRestored != c.wantAt {
						t.Fatalf("turn 2 reused %d rows, snapshot restored %d: want %d", g.PrefillReused, g.KVSnapRestored, c.wantAt)
					}
					kv8ServedEqual(t, "turn 2, restored", kv8ServedRead(t, a, reply, nB), kv8ServedCold(t, fixture, second))
				})
			}
		})
	}
}

// TestKV8Served_metalOffersMarksToRecurrentModelsOnly: a model with no recurrent state keeps its prefill uncut, so its snapshot
// stays the one taken at the prompt's end.
func TestKV8Served_metalOffersMarksToRecurrentModelsOnly(t *testing.T) {
	requireMetal(t)
	m, a := kv8ServedLoad(t, "llama-tiny")
	if a.ResidentSubsystems().Prefill.PrefillMarkedAvailable() {
		t.Error("llama-tiny: a resident with no recurrent state offers marked prefill")
	}
	_, _, _, _, _, _, vocab := m.Dims()
	const n = 2400
	kv8ServedGen(t, m, kv8aIDs(1, n, vocab), decoder.KVScope{Boundary: 700, Keep: n - 4})
	if held, want := kv8ServedHeld(m), []int{n / 64 * 64}; !slices.Equal(held, want) {
		t.Fatalf("snapshots of %v rows, want the end-of-prompt one, %v", held, want)
	}
}
