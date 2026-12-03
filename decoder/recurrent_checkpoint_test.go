package decoder

import (
	"context"
	"errors"
	"github.com/townsendmerino/goinfer/internal/runtime/residency"
	"slices"
	"testing"
)

// ckptResident is a one-slot resident with recurrent state that keeps a KV8a checkpoint: live is the state, saved the copy.
type ckptResident struct {
	*slotResident
	bytes             int64
	live, saved       []float32
	saves, restores   int
	failSave, failRes bool
}

func (f *ckptResident) ResidentSubsystems() ResidentSubsystems { return selfSubsystems(f) }

func newCkptResident() *ckptResident {
	return &ckptResident{slotResident: &slotResident{n: 1}, bytes: 4096, live: []float32{1, 2, 3}}
}

var _ ResidentKVSubsystem = (*ckptResident)(nil)

func (r *ckptResident) RecurrentCheckpointBytes() int64  { return r.bytes }
func (r *ckptResident) RecurrentCheckpointHeld(int) bool { return false }
func (r *ckptResident) SaveRecurrentCheckpoint() error {
	if r.failSave {
		return errors.New("ckptResident: forced save failure")
	}
	r.saves++
	r.saved = slices.Clone(r.live)
	return nil
}
func (r *ckptResident) RestoreRecurrentCheckpoint() error {
	if r.failRes {
		return errors.New("ckptResident: forced restore failure")
	}
	r.restores++
	r.live = slices.Clone(r.saved)
	return nil
}

// ckptTurn plays one generation's bookkeeping on m as generateInto does on the resident path: acquire under a checkpoint scope,
// forget, (prefill), save, commit. It returns the acquire.
func ckptTurn(m *Model, prompt, reply []int, lora *loraRuntime) kvAcquired {
	return ckptImageTurn(m, prompt, reply, nil, lora)
}

// ckptImageTurn is ckptTurn for a prompt with image blocks, claimed by its acquire and committed with it, as an image turn does.
func ckptImageTurn(m *Model, prompt, reply []int, blocks []residentImageBlock, lora *loraRuntime) kvAcquired {
	var claims []residentImageClaim
	for _, b := range blocks {
		claims = append(claims, residentImageClaim{Start: b.Start, Len: b.End - b.Start, Hash: b.Hash})
	}
	acq := m.residentAcquireIn(prompt, claims, lora, nil, func() KVScope {
		var sc KVScope
		if m.recurrentCheckpointer() != nil {
			sc = residency.ScopeWithCheckpoint(sc, true)
		}
		return sc
	}())
	m.residentForgetIDs()
	m.residentCheckpointSave(prompt)
	m.residentCommitIDs(prompt, reply, blocks, lora)
	return acq
}

// TestCacheStateGrid_checkpointCells checks KV8a's two paths, save and restore, against the code they declare, through the functions a
// generation calls: every kind's cell on both paths must name a handling this test has a check for.
func TestCacheStateGrid_checkpointCells(t *testing.T) {
	prompt := kvSeq(200, 1)
	reply := kvSeq(30, 2)
	// Turn 2 as KV0-H's B requests are: the previous prompt, the reply rendered differently 15 tokens in, and a new message.
	rerender := append(append(slices.Clone(prompt), reply[:15]...), kvSeq(40, 3)...)
	recurrent := func(r ResidentForward) *Model {
		m := recurrentTestModel(nil)
		m.resident = r
		return m
	}
	checks := map[lifecyclePath]map[stateHandling]func(t *testing.T, s cacheState){
		lcCkptSave: {
			hExact: func(t *testing.T, s cacheState) {
				r := newCkptResident()
				m := recurrent(r)
				ckptTurn(m, prompt, reply, nil)
				if r.saves != 1 || !slices.Equal(r.saved, r.live) {
					t.Fatalf("%d saves, saved %v of live %v: want one copy of the live state", r.saves, r.saved, r.live)
				}
				if c, _ := m.kv.Seq(m.kv.Bound()).Checkpoint(); c != len(prompt) {
					t.Errorf("the committed sequence records a checkpoint at %d, want the prompt's end %d", c, len(prompt))
				}
				// A failed save records nothing, and a resident that keeps no checkpoint saves nothing.
				r = newCkptResident()
				r.failSave = true
				m = recurrent(r)
				ckptTurn(m, prompt, reply, nil)
				if c, _ := m.kv.Seq(m.kv.Bound()).Checkpoint(); c != 0 {
					t.Errorf("after a failed save the sequence records a checkpoint at %d", c)
				}
				r = newCkptResident()
				r.bytes = 0
				m = recurrent(r)
				ckptTurn(m, prompt, reply, nil)
				if r.saves != 0 {
					t.Errorf("a resident that keeps no checkpoint was asked to save %d times", r.saves)
				}
			},
			hKept: func(t *testing.T, s cacheState) {
				switch s {
				case stateImageBlocks, stateMRoPE: // an image prompt's checkpoint: the state is copied, the blocks stay in the record
					m := recurrent(newCkptResident())
					ckptImageTurn(m, prompt, reply, []residentImageBlock{{Start: 10, End: 14, Hash: 5}}, nil)
					seq := m.kv.Seq(m.kv.Bound())
					if c, _ := seq.Checkpoint(); c != len(prompt) || len(seq.Images()) != 1 || seq.Images()[0].Hash != 5 {
						t.Errorf("after an image prompt's checkpoint: checkpoint at %d, images %v; want %d and the one block", c, seq.Images(), len(prompt))
					}
				case stateAdapter:
					lora := &loraRuntime{name: "a"}
					m := recurrent(newCkptResident())
					ckptTurn(m, prompt, reply, lora)
					if got := m.kv.Seq(m.kv.Bound()).Root().Adapter; got != kvAdapterID(lora) {
						t.Errorf("the checkpoint's sequence is keyed under adapter %d, the generation's is %d", got, kvAdapterID(lora))
					}
				default: // a positional kind: nothing is copied, the rows stay, and a positional model takes its usual prefix
					m := &Model{resident: &slotResident{n: 1}}
					ckptTurn(m, prompt, reply, nil)
					if got := m.residentAcquire(rerender, nil, nil); got != len(prompt)+15 {
						t.Errorf("a positional model reuses %d rows of the re-rendered turn, want the common prefix %d", got, len(prompt)+15)
					}
				}
			},
		},
		lcCkptRestore: {
			hExact: func(t *testing.T, s cacheState) {
				r := newCkptResident()
				m := recurrent(r)
				ckptTurn(m, prompt, reply, nil)
				saved := slices.Clone(r.live)
				r.live = []float32{9, 9, 9} // the decode moved the live state past the prompt
				acq := ckptTurn(m, rerender, reply, nil)
				if acq.Reuse != len(prompt) || acq.CkptRestored != len(prompt) || r.restores != 1 {
					t.Fatalf("reuse %d, restored at %d, %d restores: want the checkpoint at %d restored once", acq.Reuse, acq.CkptRestored, r.restores, len(prompt))
				}
				if !slices.Equal(r.live, saved) {
					t.Errorf("after the restore the live state is %v, want turn 1's %v", r.live, saved)
				}
				// A strict extension continues the live state with no restore.
				r = newCkptResident()
				m = recurrent(r)
				ckptTurn(m, prompt, reply, nil)
				ext := append(append(slices.Clone(prompt), reply...), kvSeq(20, 4)...)
				if acq := ckptTurn(m, ext, nil, nil); acq.Reuse != len(prompt)+len(reply) || r.restores != 0 {
					t.Errorf("a strict extension: reuse %d with %d restores, want %d with none", acq.Reuse, r.restores, len(prompt)+len(reply))
				}
				// A divergence before c, a resent prompt, and a suffix under the final-pass minimum stay cold.
				for name, p := range map[string][]int{
					"a divergence before c": append(append(slices.Clone(prompt[:150]), 7), kvSeq(80, 5)...),
					"the prompt resent":     prompt,
					"a 3-token suffix":      append(slices.Clone(prompt), reply[0], 1, 2),
				} {
					r := newCkptResident()
					m := recurrent(r)
					ckptTurn(m, prompt, reply, nil)
					if acq := ckptTurn(m, p, nil, nil); acq.Reuse != 0 || r.restores != 0 {
						t.Errorf("%s: reuse %d with %d restores, want a cold prefill", name, acq.Reuse, r.restores)
					}
				}
				// A failed restore falls back to a cold prefill.
				r = newCkptResident()
				m = recurrent(r)
				ckptTurn(m, prompt, reply, nil)
				r.failRes = true
				if acq := ckptTurn(m, rerender, nil, nil); acq.Reuse != 0 || acq.CkptDeclined == "" {
					t.Errorf("a failed restore: reuse %d, declined %q, want 0 and a reason", acq.Reuse, acq.CkptDeclined)
				}
			},
			hExactUnlessWrapped: func(t *testing.T, s cacheState) {
				gone := &ckptWindowResident{ckptResident: newCkptResident(), dropped: true}
				m := recurrent(gone)
				ckptTurn(m, prompt, reply, nil)
				if acq := ckptTurn(m, rerender, nil, nil); acq.Reuse != 0 || gone.restores != 0 {
					t.Errorf("with the window dropped: reuse %d with %d restores, want a cold prefill and no restore", acq.Reuse, gone.restores)
				}
			},
			hColdOnMismatch: func(t *testing.T, s cacheState) {
				switch s {
				case stateAdapter:
					r := newCkptResident()
					m := recurrent(r)
					ckptTurn(m, prompt, reply, &loraRuntime{name: "a"})
					if acq := ckptTurn(m, rerender, nil, &loraRuntime{name: "a"}); acq.Reuse != 0 || r.restores != 0 {
						t.Errorf("another adapter runtime: reuse %d with %d restores, want 0", acq.Reuse, r.restores)
					}
				case stateImageBlocks, stateMRoPE:
					// The same image before c restores there, an image after c is the suffix's, and another picture before c, or an
					// image across c, is a cold prefill (kvmgr's imagesAgreeThrough).
					held := residentImageBlock{Start: 10, End: 14, Hash: 5}
					after := residentImageBlock{Start: len(prompt) + 20, End: len(prompt) + 24, Hash: 6}
					for _, tc := range []struct {
						name   string
						blocks []residentImageBlock
						want   int
					}{
						{"the same image before c", []residentImageBlock{held}, len(prompt)},
						{"the same image and a new one after c", []residentImageBlock{held, after}, len(prompt)},
						{"another picture before c", []residentImageBlock{{Start: 10, End: 14, Hash: 7}}, 0},
						{"an image across c", []residentImageBlock{held, {Start: len(prompt) - 2, End: len(prompt) + 2, Hash: 8}}, 0},
					} {
						r := newCkptResident()
						m := recurrent(r)
						ckptImageTurn(m, prompt, reply, []residentImageBlock{held}, nil)
						wantRestores := 0
						if tc.want > 0 {
							wantRestores = 1
						}
						if acq := ckptImageTurn(m, rerender, nil, tc.blocks, nil); acq.Reuse != tc.want || r.restores != wantRestores {
							t.Errorf("%s: reuse %d with %d restores, want %d with %d", tc.name, acq.Reuse, r.restores, tc.want, wantRestores)
						}
					}
				default:
					t.Fatalf("%q is declared cold-on-mismatch on restore and this test has no mismatch to try for it", s)
				}
			},
		},
	}
	for _, p := range []lifecyclePath{lcCkptSave, lcCkptRestore} {
		for _, s := range cacheStates {
			h := cacheStateGrid[s][p].h
			if h == hTransient {
				continue // nothing of the kind is on this path; the cell's reason says why
			}
			check, ok := checks[p][h]
			if !ok {
				t.Errorf("%q x %q is %q, and this test has no check for that handling", s, p, h)
				continue
			}
			t.Run(string(p)+"/"+string(s), func(t *testing.T) { check(t, s) })
		}
	}
}

// ckptWindowResident is a ckptResident whose windowed layers have dropped the rows a restart at c would attend to.
type ckptWindowResident struct {
	*ckptResident
	dropped bool
}

func (f *ckptWindowResident) ResidentSubsystems() ResidentSubsystems { return selfSubsystems(f) }

func (w *ckptWindowResident) ReusableKV(prefix int) int {
	if w.dropped {
		return 0
	}
	return prefix
}

// A checkpoint saved at a cut inside the prompt (an image turn saves at Keep's cut) is recorded at the cut by the commit, and a
// next turn that matches the prompt through the cut but not beyond it restores there; a saved prompt that is not a prefix of the
// committed one records nothing.
func TestCheckpoint_savedAtACut(t *testing.T) {
	prompt, reply := kvSeq(200, 1), kvSeq(30, 2)
	const cut = 128
	turn := func(saved []int) (*ckptResident, *Model) {
		r := newCkptResident()
		m := recurrentTestModel(nil)
		m.resident = r
		m.residentAcquireIn(prompt, nil, nil, nil, residency.ScopeWithCheckpoint(KVScope{}, true))
		m.residentForgetIDs()
		m.residentCheckpointSave(saved)
		m.residentCommitIDs(prompt, reply, nil, nil)
		return r, m
	}
	r, m := turn(prompt[:cut])
	if c, _ := m.kv.Seq(m.kv.Bound()).Checkpoint(); c != cut {
		t.Fatalf("checkpoint recorded at %d, want the cut %d", c, cut)
	}
	next := append(slices.Clone(prompt[:cut]), kvSeq(90, 7)...) // parts from the prompt right after the cut
	if acq := ckptTurn(m, next, nil, nil); acq.Reuse != cut || r.restores != 1 {
		t.Errorf("a turn parting right after the cut: reuse %d with %d restores, want %d with 1", acq.Reuse, r.restores, cut)
	}
	_, m = turn(kvSeq(cut, 9))
	if c, _ := m.kv.Seq(m.kv.Bound()).Checkpoint(); c != 0 {
		t.Errorf("a saved prompt that is not the committed one's prefix recorded a checkpoint at %d", c)
	}
}

// A read-only side request (the conversation plus an ask the next turn never carries), run as a generation: it restores the turn's
// checkpoint like any request, saves none, and leaves the checkpoint where the turn put it, so the conversation's next turn restores
// there too. The same side request under an ordinary scope is the control: it saves its own checkpoint past the ask, and the next
// turn, parting from it where the ask began, restores nothing and reuses nothing.
func TestCheckpoint_readOnlySideRequestKeepsTheTurn(t *testing.T) {
	run := func(m *Model, sc KVScope, p []int) ([]int, *Generation) {
		t.Helper()
		ch, gen := m.Generate(WithKVScope(context.Background(), sc), p, 8, SamplingParams{})
		var ids []int
		for id := range ch {
			ids = append(ids, id)
		}
		if err := gen.Err(); err != nil {
			t.Fatalf("generate: %v", err)
		}
		return ids, gen
	}
	for _, readOnly := range []bool{false, true} {
		m, rf := loadRecurrentFake(t, true, false)
		p1, _ := kv8aTurns(m, nil)
		r1, g1 := run(m, KVScope{}, p1)
		if !g1.CheckpointSaved {
			t.Fatalf("turn 1 saved no checkpoint")
		}
		_, p2 := kv8aTurns(m, r1)
		conv := p2[:len(p2)-12] // turn 1's prompt and its reply as the client re-renders it
		side := append(slices.Clone(conv), 21, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41, 43)
		next := append(slices.Clone(conv), 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44)
		restores := rf.restores
		_, gs := run(m, KVScope{ReadOnly: readOnly}, side)
		if gs.PrefillReused != len(p1) || gs.CheckpointRestored != len(p1) || rf.restores != restores+1 {
			t.Errorf("readOnly=%v: the side request reused %d, restored at %d with %d restores; want the turn's checkpoint at %d",
				readOnly, gs.PrefillReused, gs.CheckpointRestored, rf.restores-restores, len(p1))
		}
		if gs.CheckpointSaved == readOnly {
			t.Errorf("readOnly=%v: the side request saved a checkpoint: %v", readOnly, gs.CheckpointSaved)
		}
		restores = rf.restores
		_, gn := run(m, KVScope{}, next)
		if readOnly {
			if gn.PrefillReused != len(p1) || gn.CheckpointRestored != len(p1) || rf.restores != restores+1 {
				t.Errorf("read-only: the next turn reused %d, restored at %d with %d restores; want the turn's checkpoint at %d",
					gn.PrefillReused, gn.CheckpointRestored, rf.restores-restores, len(p1))
			}
		} else if gn.PrefillReused != 0 || rf.restores != restores {
			t.Errorf("the control: the next turn reused %d with %d restores; want 0 and 0", gn.PrefillReused, rf.restores-restores)
		}
	}
}
