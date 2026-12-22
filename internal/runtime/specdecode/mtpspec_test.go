package specdecode

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/decoder/resident"
)

type fakeMTPHost struct {
	resident.RuntimeSubsystem
	hidden    int
	seed      int
	verifyOut [][]int // per-round target [tgt0, tgt1]
	singleOut []int   // sequential singleStep answers
	round     int
	singleIdx int
	folds     []int
	flushes   int
	drops     int
	marked    bool
	capRows   int
	prefills  int
	verifies  int
}

func (h *fakeMTPHost) SetBatchedCapture([]int) error { return nil }
func (h *fakeMTPHost) BatchedCapture() [][]float32 {
	return [][]float32{make([]float32, h.capRows*h.hidden)}
}
func (h *fakeMTPHost) PrefillLastNArgmax(embs [][]float32, _ int) ([]int, error) {
	h.capRows = len(embs)
	h.prefills++
	if len(embs) == 2 && len(h.verifyOut) > 0 {
		sc := h.verifyOut[h.round%len(h.verifyOut)]
		h.round++
		return sc[:2], nil
	}
	if len(embs) == 1 && len(h.singleOut) > 0 {
		id := h.singleOut[h.singleIdx%len(h.singleOut)]
		h.singleIdx++
		return []int{id}, nil
	}
	ids := make([]int, len(embs))
	ids[len(ids)-1] = h.seed
	return ids, nil
}
func (h *fakeMTPHost) VerifyLastNArgmax(embs [][]float32, _ int) ([]int, error) {
	h.capRows = len(embs)
	h.verifies++
	h.marked = false
	sc := h.verifyOut[h.round%len(h.verifyOut)]
	h.round++
	return sc[:len(embs)], nil
}
func (h *fakeMTPHost) FoldVerified(n int) error {
	h.folds = append(h.folds, n)
	h.marked = true
	return nil
}
func (h *fakeMTPHost) FlushFold() error {
	if h.marked {
		h.flushes++
		h.marked = false
	}
	return nil
}
func (h *fakeMTPHost) DropFold() {
	if h.marked {
		h.drops++
		h.marked = false
	}
}

type fakeMTPDrafter struct {
	drafts       []int
	spanLimitAt  int // if > 0, return ErrMTPSpanLimit when startPos+len(embs) >= spanLimitAt
	calls        int
	pos          int
	deviceBytes  int64
	stepRowSizes []int
}

func (d *fakeMTPDrafter) Reset()             { d.pos = 0 }
func (d *fakeMTPDrafter) Truncate(pos int)   { d.pos = pos }
func (d *fakeMTPDrafter) Pos() int           { return d.pos }
func (d *fakeMTPDrafter) DeviceBytes() int64 { return d.deviceBytes }
func (d *fakeMTPDrafter) StepArgmax(embs, _ [][]float32, startPos int) (int, error) {
	d.stepRowSizes = append(d.stepRowSizes, len(embs))
	if d.spanLimitAt > 0 && startPos+len(embs) >= d.spanLimitAt {
		return 0, resident.ErrMTPSpanLimit
	}
	d.pos = startPos + len(embs)
	tok := d.drafts[d.calls%len(d.drafts)]
	d.calls++
	return tok, nil
}

func makeTestMTPSpec(host *fakeMTPHost, rd *fakeMTPDrafter, recurrent bool, ctxCap int, eos []int) (*MTPSpec, *int) {
	var fold resident.RuntimeSubsystem
	if recurrent {
		fold = host
	}
	embedCalls := 0
	var committed []int
	sp := NewMTPSpec(MTPSpecHost{
		Host:         host,
		Fold:         fold,
		RD:           rd,
		ArenaBytes:   1024,
		Arch:         &darch.Architecture{NumLayers: 4, HiddenDim: host.hidden},
		EOSIDs:       eos,
		HasRecurrent: recurrent,
		CheckPromptIDs: func(prompt []int) error {
			for _, id := range prompt {
				if id < 0 || id >= 1000 {
					return errors.New("prompt token id out of range")
				}
			}
			return nil
		},
		CtxCap: func() int { return ctxCap },
		Embed: func(int) []float32 {
			embedCalls++
			return make([]float32, host.hidden)
		},
		SeedAnchor: func(embs [][]float32, pos int) (int, error) {
			ids, err := host.PrefillLastNArgmax(embs, pos)
			if err != nil {
				return 0, err
			}
			return ids[len(ids)-1], nil
		},
		CanFastGreedy: true,
		FastGreedy: func([]float32, int) (int, error) {
			if len(host.singleOut) == 0 {
				return 0, nil
			}
			id := host.singleOut[host.singleIdx%len(host.singleOut)]
			host.singleIdx++
			return id, nil
		},
		Commit: func(_, out []int, keep int) { committed = slices.Clone(out[:keep]) },
	})
	_ = committed
	return sp, &embedCalls
}

func TestMTPSpec_EOSVariants(t *testing.T) {
	const eos = 99
	prompt := []int{1, 2, 3}

	t.Run("seed is EOS", func(t *testing.T) {
		host := &fakeMTPHost{hidden: 8, seed: eos}
		rd := &fakeMTPDrafter{drafts: []int{10}}
		sp, _ := makeTestMTPSpec(host, rd, true, 64, []int{eos})
		out, st, err := sp.Generate(context.Background(), prompt, MTPSpecOptions{MaxTokens: 8})
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if len(out) != 0 || st.Rounds != 0 || rd.calls != 0 {
			t.Fatalf("seed EOS: out=%v st=%+v rd.calls=%d, want empty", out, st, rd.calls)
		}
	})

	t.Run("accepted draftTok is EOS folds 1", func(t *testing.T) {
		host := &fakeMTPHost{hidden: 8, seed: 7, verifyOut: [][]int{{eos, 12}}}
		rd := &fakeMTPDrafter{drafts: []int{eos}}
		sp, _ := makeTestMTPSpec(host, rd, true, 64, []int{eos})
		out, st, err := sp.Generate(context.Background(), prompt, MTPSpecOptions{MaxTokens: 8})
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if !slices.Equal(out, []int{7}) {
			t.Fatalf("out = %v, want [7]", out)
		}
		if !slices.Equal(host.folds, []int{1}) || host.flushes != 1 {
			t.Fatalf("folds=%v flushes=%d, want [1], 1", host.folds, host.flushes)
		}
		if st.Accepted != 1 || st.Rounds != 1 {
			t.Fatalf("stats = %+v, want Rounds=1 Accepted=1", st)
		}
	})

	t.Run("accepted bonusTok is EOS folds 2 and emits draftTok", func(t *testing.T) {
		host := &fakeMTPHost{hidden: 8, seed: 7, verifyOut: [][]int{{10, eos}}}
		rd := &fakeMTPDrafter{drafts: []int{10}}
		sp, _ := makeTestMTPSpec(host, rd, true, 64, []int{eos})
		out, st, err := sp.Generate(context.Background(), prompt, MTPSpecOptions{MaxTokens: 8})
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if !slices.Equal(out, []int{7, 10}) {
			t.Fatalf("out = %v, want [7 10]", out)
		}
		if !slices.Equal(host.folds, []int{2}) || host.flushes != 1 {
			t.Fatalf("folds=%v flushes=%d, want [2], 1", host.folds, host.flushes)
		}
		if st.Accepted != 1 {
			t.Fatalf("stats = %+v, want Accepted=1", st)
		}
	})

	t.Run("rejected next token is EOS folds 1", func(t *testing.T) {
		host := &fakeMTPHost{hidden: 8, seed: 7, verifyOut: [][]int{{eos, 12}}}
		rd := &fakeMTPDrafter{drafts: []int{10}}
		sp, _ := makeTestMTPSpec(host, rd, true, 64, []int{eos})
		out, st, err := sp.Generate(context.Background(), prompt, MTPSpecOptions{MaxTokens: 8})
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if !slices.Equal(out, []int{7}) {
			t.Fatalf("out = %v, want [7]", out)
		}
		if !slices.Equal(host.folds, []int{1}) || st.Accepted != 0 {
			t.Fatalf("folds=%v stats=%+v, want [1] Accepted=0", host.folds, st)
		}
	})
}

func TestMTPSpec_LimitsContextAndPromptBounds(t *testing.T) {
	prompt := []int{1, 2, 3}

	t.Run("MaxTokens 1", func(t *testing.T) {
		host := &fakeMTPHost{hidden: 8, seed: 7, singleOut: []int{8}}
		rd := &fakeMTPDrafter{drafts: []int{10}}
		sp, _ := makeTestMTPSpec(host, rd, true, 64, nil)
		out, st, err := sp.Generate(context.Background(), prompt, MTPSpecOptions{MaxTokens: 1})
		if err != nil || !slices.Equal(out, []int{7}) || st.Rounds != 0 {
			t.Fatalf("MaxTokens=1: out=%v st=%+v err=%v", out, st, err)
		}
	})

	t.Run("MaxTokens 2 uses singleStep", func(t *testing.T) {
		host := &fakeMTPHost{hidden: 8, seed: 7, singleOut: []int{8}}
		rd := &fakeMTPDrafter{drafts: []int{10}}
		sp, _ := makeTestMTPSpec(host, rd, true, 64, nil)
		out, st, err := sp.Generate(context.Background(), prompt, MTPSpecOptions{MaxTokens: 2})
		if err != nil || !slices.Equal(out, []int{7, 8}) || st.Rounds != 0 {
			t.Fatalf("MaxTokens=2: out=%v st=%+v err=%v", out, st, err)
		}
	})

	t.Run("prompt equals ctxCap returns empty nil error", func(t *testing.T) {
		host := &fakeMTPHost{hidden: 8, seed: 7}
		rd := &fakeMTPDrafter{drafts: []int{10}}
		sp, _ := makeTestMTPSpec(host, rd, true, len(prompt), nil)
		out, _, err := sp.Generate(context.Background(), prompt, MTPSpecOptions{MaxTokens: 4})
		if err != nil || len(out) != 0 {
			t.Fatalf("prompt==ctxCap: out=%v err=%v, want empty nil", out, err)
		}
	})

	t.Run("prompt exceeds ctxCap returns error", func(t *testing.T) {
		host := &fakeMTPHost{hidden: 8, seed: 7}
		rd := &fakeMTPDrafter{drafts: []int{10}}
		sp, _ := makeTestMTPSpec(host, rd, true, len(prompt)-1, nil)
		_, _, err := sp.Generate(context.Background(), prompt, MTPSpecOptions{MaxTokens: 4})
		if err == nil || !strings.Contains(err.Error(), "exceeds context window") {
			t.Fatalf("prompt>ctxCap: err=%v, want context window error", err)
		}
	})

	t.Run("ctxCap reached mid-generation", func(t *testing.T) {
		// prompt len 3, ctxCap 6 -> 3 tokens max: seed (7, pos=3), accept [10, 11] (pos=5), singleStep (12, pos=6) -> 4? No, MaxTokens clamped to left=3: seed + 1 round (2 tokens) = 3 tokens!
		host := &fakeMTPHost{hidden: 8, seed: 7, verifyOut: [][]int{{10, 11}}, singleOut: []int{12}}
		rd := &fakeMTPDrafter{drafts: []int{10}}
		sp, _ := makeTestMTPSpec(host, rd, true, 6, nil)
		out, _, err := sp.Generate(context.Background(), prompt, MTPSpecOptions{MaxTokens: 10})
		if err != nil || !slices.Equal(out, []int{7, 10, 11}) {
			t.Fatalf("ctxCap=6: out=%v err=%v, want [7 10 11]", out, err)
		}
	})

	t.Run("CheckPromptIDs rejects before Embed", func(t *testing.T) {
		host := &fakeMTPHost{hidden: 8, seed: 7}
		rd := &fakeMTPDrafter{drafts: []int{10}}
		sp, embedCalls := makeTestMTPSpec(host, rd, true, 64, nil)
		_, _, err := sp.Generate(context.Background(), []int{1, 9999}, MTPSpecOptions{MaxTokens: 4})
		if err == nil {
			t.Fatal("expected CheckPromptIDs error")
		}
		if *embedCalls != 0 {
			t.Fatalf("Embed called %d times despite invalid prompt id", *embedCalls)
		}
	})
}

func TestMTPSpec_NonRecurrentAndSpanLimitFallback(t *testing.T) {
	prompt := []int{1, 2, 3}

	t.Run("non-recurrent target uses PrefillLastNArgmax without Fold", func(t *testing.T) {
		host := &fakeMTPHost{hidden: 8, seed: 7, verifyOut: [][]int{{10, 11}, {12, 13}}}
		rd := &fakeMTPDrafter{drafts: []int{10, 12}}
		sp, _ := makeTestMTPSpec(host, rd, false, 64, nil)
		out, st, err := sp.Generate(context.Background(), prompt, MTPSpecOptions{MaxTokens: 5})
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if !slices.Equal(out, []int{7, 10, 11, 12, 13}) {
			t.Fatalf("out = %v, want [7 10 11 12 13]", out)
		}
		if host.verifies != 0 || len(host.folds) != 0 || st.Accepted != 2 {
			t.Fatalf("non-recurrent: verifies=%d folds=%v st=%+v", host.verifies, host.folds, st)
		}
	})

	t.Run("ErrMTPSpanLimit mid-generation finishes via plain singleStep", func(t *testing.T) {
		// Round 0 succeeds (pos 3->5, emits 10, 11), then StepArgmax at startPos=3, len=2 hits spanLimitAt=5 -> falls back to plain singleStep for 12, 13, 14.
		host := &fakeMTPHost{
			hidden:    8,
			seed:      7,
			verifyOut: [][]int{{10, 11}},
			singleOut: []int{12, 13, 14},
		}
		rd := &fakeMTPDrafter{drafts: []int{10}, spanLimitAt: 5}
		sp, _ := makeTestMTPSpec(host, rd, true, 64, nil)
		out, st, err := sp.Generate(context.Background(), prompt, MTPSpecOptions{MaxTokens: 6})
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if !slices.Equal(out, []int{7, 10, 11, 12, 13, 14}) {
			t.Fatalf("out = %v, want [7 10 11 12 13 14]", out)
		}
		if st.Rounds != 1 || st.Accepted != 1 {
			t.Fatalf("stats = %+v, want Rounds=1 Accepted=1 before span fallback", st)
		}
	})

	t.Run("ErrMTPSpanLimit at seed finishes entire generation via plain singleStep", func(t *testing.T) {
		host := &fakeMTPHost{
			hidden:    8,
			seed:      7,
			singleOut: []int{8, 9, 10},
		}
		rd := &fakeMTPDrafter{drafts: []int{10}, spanLimitAt: 3}
		sp, _ := makeTestMTPSpec(host, rd, true, 64, nil)
		out, st, err := sp.Generate(context.Background(), prompt, MTPSpecOptions{MaxTokens: 4})
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if !slices.Equal(out, []int{7, 8, 9, 10}) || st.Rounds != 0 {
			t.Fatalf("seed span fallback: out=%v st=%+v", out, st)
		}
	})
}
