package decoder

import (
	"context"
	"slices"
	"sync/atomic"
	"testing"
	"time"
)

// recordingPrefill is a fakeResident with a batched prefill that keeps the rows it was handed.
type recordingPrefill struct {
	*fakeResident
	rows [][]float32
	from []int // each pass's start position
}

func (f *recordingPrefill) ResidentSubsystems() ResidentSubsystems { return selfSubsystems(f) }
func (f *recordingPrefill) PrefillAvailable() bool                 { return true }
func (f *recordingPrefill) PrefillLast(_ context.Context, rows [][]float32, pos int) ([]float32, error) {
	f.from = append(f.from, pos)
	for _, r := range rows {
		f.rows = append(f.rows, slices.Clone(r))
	}
	out := make([]float32, f.vocab)
	out[(pos+len(rows)-1)%f.vocab] = 1
	return out, nil
}

func drainAudio(t *testing.T, ch <-chan int, g *Generation) []int {
	t.Helper()
	var ids []int
	for id := range ch {
		ids = append(ids, id)
	}
	if err := g.Err(); err != nil {
		t.Fatalf("generation: %v", err)
	}
	if len(ids) == 0 {
		t.Fatal("no tokens")
	}
	return ids
}

// TestGenerateAudio_reachesTheResident: with a resident decoder, an audio turn's spliced rows go to its batched prefill and
// its tokens come from its Forward, with nothing prefilled on the CPU and uploaded. Without a batched prefill the CPU's is
// uploaded and the decode is still resident; with the resident busy the turn runs on the CPU and gives the tokens a model with
// no resident gives.
func TestGenerateAudio_reachesTheResident(t *testing.T) {
	const n, pos, rows, maxNew = 40, 10, 20, 4
	for _, dir := range []string{"../testdata/qwen3asr-tiny", "../testdata/voxtral-tiny"} {
		t.Run(dir[len("../testdata/"):], func(t *testing.T) {
			m, err := Load(dir, Options{})
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			ids, feats := v4Case(m, n, rows)
			hidden := m.w.Arch.HiddenDim
			turn := func() ([]int, *Generation) {
				ch, g := m.GenerateAudio(context.Background(), ids, pos, rows, func() ([]float32, error) { return feats, nil }, maxNew, SamplingParams{})
				return drainAudio(t, ch, g), g
			}
			onCPU, g := turn()
			if g.ImgPrefillResident || g.DecodeResident {
				t.Fatalf("no resident: prefill resident %v, decode resident %v", g.ImgPrefillResident, g.DecodeResident)
			}

			rf := &recordingPrefill{fakeResident: &fakeResident{vocab: m.w.Arch.VocabSize}}
			m.resident = rf
			got, g := turn()
			if !g.ImgPrefillResident || !g.DecodeResident {
				t.Errorf("prefill resident %v, decode resident %v, want both", g.ImgPrefillResident, g.DecodeResident)
			}
			if rf.forwards != len(got) || len(rf.uploadKVs) != 0 {
				t.Errorf("%d resident steps for %d tokens and %d uploads, want one step each and no upload", rf.forwards, len(got), len(rf.uploadKVs))
			}
			if len(rf.rows) != n || len(rf.from) == 0 || rf.from[0] != 0 {
				t.Fatalf("the resident prefilled %d rows from %v, want %d from 0", len(rf.rows), rf.from, n)
			}
			text := m.embedN(ids)
			for i, r := range rf.rows {
				want := text[i*hidden : (i+1)*hidden]
				if i >= pos && i < pos+rows {
					want = feats[(i-pos)*hidden : (i-pos+1)*hidden]
				}
				if !slices.Equal(r, want) {
					t.Fatalf("row %d is not the prompt's (audio rows %d to %d)", i, pos, pos+rows)
				}
			}
			if !slices.Equal(m.boundIDsForTest(), append(slices.Clone(ids), got...)) || atomic.LoadInt32(&m.resBusy) != 0 {
				t.Errorf("after the turn: %d ids committed, claim %d", len(m.boundIDsForTest()), atomic.LoadInt32(&m.resBusy))
			}

			up := &fakeResident{vocab: m.w.Arch.VocabSize}
			m.resident = up
			if _, g = turn(); g.ImgPrefillResident || !g.DecodeResident || len(up.uploadKVs) != m.w.Arch.NumLayers || up.forwards == 0 {
				t.Errorf("no batched prefill: prefill resident %v, decode resident %v, %d uploads, %d steps; want the CPU prefill uploaded and a resident decode",
					g.ImgPrefillResident, g.DecodeResident, len(up.uploadKVs), up.forwards)
			}

			m.resident = rf
			steps := rf.forwards
			atomic.StoreInt32(&m.resBusy, 1)
			busy, g := turn()
			if g.DecodeResident || g.ImgPrefillDecline == "" || rf.forwards != steps || !slices.Equal(busy, onCPU) {
				t.Errorf("resident busy: decode resident %v, declined %q, %d more steps, tokens %v against the CPU's %v", g.DecodeResident, g.ImgPrefillDecline, rf.forwards-steps, busy, onCPU)
			}
			atomic.StoreInt32(&m.resBusy, 0)

			// A dropped request still finishing its last step holds the claim for a moment: the next turn waits for it.
			ch, g := m.GenerateAudio(context.Background(), ids, pos, rows, func() ([]float32, error) {
				atomic.StoreInt32(&m.resBusy, 1)
				time.AfterFunc(50*time.Millisecond, func() { atomic.StoreInt32(&m.resBusy, 0) })
				return feats, nil
			}, maxNew, SamplingParams{})
			if drainAudio(t, ch, g); !g.ImgPrefillResident || !g.DecodeResident {
				t.Errorf("resident released after 50 ms: prefill resident %v, decode resident %v, want both", g.ImgPrefillResident, g.DecodeResident)
			}
		})
	}
}
