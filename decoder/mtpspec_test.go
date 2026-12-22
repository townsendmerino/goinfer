package decoder

import (
	"context"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// mtpFoldHost is a drafter host with deferred-fold support and a batched capture buffer holding
// synthetic rows so RunMTPSpec's accept (keep=2) and reject (keep=1) fold accounting can be
// tested without a GPU.
type mtpFoldHost struct {
	ResidentForward
	NoopResidentRuntime
	hidden  int
	seed    int
	scripts [][]int // per-round [tgt0, tgt1] answers
	round   int
	folds   []int
	verify  []int
	flushes int
	drops   int
	marked  bool
	capRows int
}

func (h *mtpFoldHost) ResidentSubsystems() ResidentSubsystems { return runtimeSubsystems(h) }
func (h *mtpFoldHost) DrafterHostAvailable() bool             { return true }
func (h *mtpFoldHost) MTPHostAvailable() bool                 { return true }
func (h *mtpFoldHost) LastNArgmaxAvailable() bool             { return true }
func (h *mtpFoldHost) RecurrentSpecAvailable() bool           { return true }
func (h *mtpFoldHost) RecurrentSpecRows() int                 { return 2 }
func (h *mtpFoldHost) PrepareRecurrentSpec(int) error         { return nil }
func (h *mtpFoldHost) SetBatchedCapture([]int) error          { return nil }
func (h *mtpFoldHost) BatchedCapture() [][]float32 {
	return [][]float32{make([]float32, h.capRows*h.hidden)}
}
func (h *mtpFoldHost) PrefillLastNArgmax(embs [][]float32, _ int) ([]int, error) {
	h.capRows = len(embs)
	ids := make([]int, len(embs))
	ids[len(ids)-1] = h.seed
	return ids, nil
}
func (h *mtpFoldHost) VerifyLastNArgmax(embs [][]float32, _ int) ([]int, error) {
	h.capRows = len(embs)
	h.verify = append(h.verify, len(embs))
	h.marked = false
	sc := h.scripts[h.round%len(h.scripts)]
	h.round++
	return sc[:len(embs)], nil
}
func (h *mtpFoldHost) FoldVerified(n int) error {
	h.folds = append(h.folds, n)
	h.marked = true
	return nil
}
func (h *mtpFoldHost) FlushFold() error {
	if h.marked {
		h.flushes++
		h.marked = false
	}
	return nil
}
func (h *mtpFoldHost) DropFold() {
	if h.marked {
		h.drops++
		h.marked = false
	}
}

type scriptMTPDrafter struct {
	drafts []int
	calls  int
	pos    int
	steps  []int // batch sizes passed to StepArgmax
}

func (d *scriptMTPDrafter) Reset()             { d.pos = 0 }
func (d *scriptMTPDrafter) Truncate(pos int)   { d.pos = pos }
func (d *scriptMTPDrafter) Pos() int           { return d.pos }
func (d *scriptMTPDrafter) DeviceBytes() int64 { return 4096 }
func (d *scriptMTPDrafter) StepArgmax(embs, _ [][]float32, startPos int) (int, error) {
	d.steps = append(d.steps, len(embs))
	d.pos = startPos + len(embs)
	tok := d.drafts[d.calls%len(d.drafts)]
	d.calls++
	return tok, nil
}

// TestMTPSpecGenerate_acceptAndRejectFolds verifies that MTPSpec folds keep=2 on accept,
// keep=1 on reject, batches M=2 MTP updates after accept and M=1 after reject, flushes on
// completion, drops pending folds on early exit, preserves busy/prompt/context guards, and
// validates StartMTPSpecStream sampler preconditions and cancellation.
func TestMTPSpecGenerate_acceptAndRejectFolds(t *testing.T) {
	m, _ := loadWithFakeResident(t)
	if !m.ResidentActive() {
		t.Skip("fixture is not resident-eligible")
	}
	a := *m.w.Arch
	a.Qwen35 = &archparts.Qwen35Params{ConvKernel: 4, KeyHeadDim: 16, ValueHeadDim: 16, NumKeyHeads: 2, NumValueHeads: 4}
	a.LayerIsLinear = func(i int) bool { return i == 0 }
	m.w.Arch = &a
	prompt := []int{1, 2, 3}

	baseRes := m.resident
	attach := func(t *testing.T, host *mtpFoldHost, rd *scriptMTPDrafter) *MTPSpec {
		t.Helper()
		host.ResidentForward = baseRes
		m.resident = host
		s, err := attachMTPSpec(m, nil, rd)
		if err != nil {
			t.Fatalf("attachMTPSpec: %v", err)
		}
		return s
	}

	t.Run("accept then reject", func(t *testing.T) {
		host := &mtpFoldHost{
			hidden:  m.w.Arch.HiddenDim,
			seed:    7,
			scripts: [][]int{{10, 11}, {12, 13}, {14, 15}},
		}
		rd := &scriptMTPDrafter{drafts: []int{10, 99, 14}}
		s := attach(t, host, rd)
		out, st, err := s.Generate(WithKVScope(context.Background(), KVScope{Namespace: "tenant-a"}), prompt, MTPSpecOptions{MaxTokens: 6})
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		wantOut := []int{7, 10, 11, 12, 14, 15}
		if !equalIntSlices(out, wantOut) {
			t.Fatalf("out = %v, want %v", out, wantOut)
		}
		if !equalIntSlices(host.folds, []int{2, 1, 2}) {
			t.Errorf("folds = %v, want [2 1 2]", host.folds)
		}
		if !equalIntSlices(host.verify, []int{2, 2, 2}) {
			t.Errorf("verify widths = %v, want [2 2 2]", host.verify)
		}
		if !equalIntSlices(rd.steps, []int{3, 2, 1}) {
			t.Errorf("MTP StepArgmax batch sizes = %v, want [3 2 1] (prompt, accept-M2, reject-M1)", rd.steps)
		}
		if st.Rounds != 3 || st.Drafted != 3 || st.Accepted != 2 {
			t.Errorf("stats = %+v, want Rounds=3 Drafted=3 Accepted=2", st)
		}
		if host.flushes != 1 || host.drops != 0 {
			t.Errorf("flushes=%d drops=%d, want 1, 0", host.flushes, host.drops)
		}
	})

	t.Run("early exit drops pending fold", func(t *testing.T) {
		host := &mtpFoldHost{
			hidden:  m.w.Arch.HiddenDim,
			seed:    7,
			scripts: [][]int{{10, 11}},
		}
		rd := &scriptMTPDrafter{drafts: []int{10}}
		s := attach(t, host, rd)
		emits := 0
		_, _, err := s.Generate(context.Background(), prompt, MTPSpecOptions{
			MaxTokens: 16,
			Emit: func([]int) bool {
				emits++
				return emits < 2
			},
		})
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		if host.marked || host.drops != 1 || host.flushes != 0 {
			t.Errorf("after early exit: marked=%v drops=%d flushes=%d, want false, 1, 0", host.marked, host.drops, host.flushes)
		}
	})

	t.Run("busy resident leaves pending fold untouched", func(t *testing.T) {
		host := &mtpFoldHost{hidden: m.w.Arch.HiddenDim, seed: 7, marked: true}
		rd := &scriptMTPDrafter{drafts: []int{10}}
		s := attach(t, host, rd)
		atomic.StoreInt32(&m.resBusy, 1)
		_, _, err := s.Generate(context.Background(), prompt, MTPSpecOptions{MaxTokens: 4})
		atomic.StoreInt32(&m.resBusy, 0)
		if !ErrBlockSpecResidentBusy(err) {
			t.Fatalf("err = %v, want resident busy", err)
		}
		if host.drops != 0 || !host.marked {
			t.Errorf("refused call touched fold state: drops=%d marked=%v", host.drops, host.marked)
		}
	})

	t.Run("prompt out of vocab rejected before embed", func(t *testing.T) {
		host := &mtpFoldHost{hidden: m.w.Arch.HiddenDim, seed: 7}
		rd := &scriptMTPDrafter{drafts: []int{10}}
		s := attach(t, host, rd)
		if _, _, err := s.Generate(context.Background(), []int{m.w.Arch.VocabSize + 10}, MTPSpecOptions{MaxTokens: 4}); err == nil {
			t.Fatal("expected out-of-vocab prompt error, got nil")
		}
	})

	t.Run("StartMTPSpecStream rejects non-greedy and handles cancel", func(t *testing.T) {
		host := &mtpFoldHost{
			hidden:  m.w.Arch.HiddenDim,
			seed:    7,
			scripts: [][]int{{10, 11}, {12, 13}},
		}
		rd := &scriptMTPDrafter{drafts: []int{10, 12}}
		s := attach(t, host, rd)
		if _, _, err := StartMTPSpecStream(context.Background(), m, s, prompt, 8, SamplingParams{Temperature: 0.7}); err == nil {
			t.Fatal("expected error for non-greedy Temperature > 0")
		}
		if _, _, err := StartMTPSpecStream(context.Background(), m, s, prompt, 8, SamplingParams{LogitProcessor: func([]int, []float32) {}}); err == nil {
			t.Fatal("expected error for LogitProcessor != nil")
		}
		if _, _, err := StartMTPSpecStream(context.Background(), m, s, prompt, 8, SamplingParams{RepeatPenalty: 1.2}); err == nil {
			t.Fatal("expected error for history-dependent sampler")
		}
		ctx, cancel := context.WithCancel(context.Background())
		ch, gen, err := StartMTPSpecStream(ctx, m, s, prompt, 64, SamplingParams{})
		if err != nil {
			t.Fatalf("StartMTPSpecStream: %v", err)
		}
		<-ch
		cancel()
		for range ch {
		}
		if gen.Err() != nil && !strings.Contains(gen.Err().Error(), "context canceled") {
			t.Fatalf("unexpected stream err after cancel: %v", gen.Err())
		}
	})
}
