package serveapp

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/decoder"
)

// fakeResident is a minimal decoder.ResidentForward + decoder.ResidentSubsystemProvider (runtime contract only), built only from
// decoder's exported API (mirroring decoder/resident_seam_test.go's own unexported fakeResident,
// which internal/serveapp cannot import) — enough to make ResidentActive()/ResidentContextCap()
// report real values without a GPU, so M-01's fix (docs/audit-2026-09-10.md) can be tested
// end-to-end instead of only by source-text assertion.
type fakeResident struct {
	decoder.NoopResidentRuntime
	vocab  int
	capPos int
}

// ResidentSubsystems serves only the runtime contract (ResidentCaps); the other three are the exported no-op defaults.
func (f *fakeResident) ResidentSubsystems() decoder.ResidentSubsystems {
	return decoder.ResidentSubsystems{
		Decode:  decoder.NoopResidentDecode{},
		Prefill: decoder.NoopResidentPrefill{},
		KV:      decoder.NoopResidentKV{},
		Runtime: f,
	}
}

func (f *fakeResident) Forward(embedding []float32, pos int) ([]float32, error) {
	if f.capPos > 0 && pos >= f.capPos {
		return nil, fmt.Errorf("fakeResident: pos %d >= context cap %d", pos, f.capPos)
	}
	out := make([]float32, f.vocab)
	out[pos%f.vocab] = 1
	return out, nil
}
func (f *fakeResident) ForwardN(embeddings [][]float32, startPos int) ([][]float32, error) {
	rows := make([][]float32, 0, len(embeddings))
	for i := range embeddings {
		r, err := f.Forward(embeddings[i], startPos+i)
		if err != nil {
			return nil, err
		}
		rows = append(rows, r)
	}
	return rows, nil
}
func (f *fakeResident) UploadKV(layer, base int, keys, vals []float32) error { return nil }
func (f *fakeResident) TruncateTo(pos int)                                   {}
func (f *fakeResident) Reset()                                               {}
func (f *fakeResident) Close() error                                         { return nil }
func (f *fakeResident) ResidentCaps() decoder.ResidentCaps {
	return decoder.ResidentCaps{ContextCap: f.capPos}
}

// fakeResidencyBackend wraps the real cpu backend and additionally advertises residency, so
// decoder.Load builds a resident runner with no GPU present — the same seam
// decoder/resident_seam_test.go exercises from inside package decoder, reproduced here with only
// exported API since internal/serveapp cannot import that file's unexported types.
type fakeResidencyBackend struct {
	decoder.Backend
	rf *fakeResident
}

func (b *fakeResidencyBackend) BuildResident(m *decoder.Model) (decoder.ResidentForward, bool, error) {
	_, _, _, _, _, _, vocab := m.Dims()
	b.rf = &fakeResident{vocab: vocab}
	return b.rf, true, nil
}

func (b *fakeResidencyBackend) Close() error { return nil }

// batchResident is a fakeResident that batches its decode on as many KV slots as the model's load asked for. Every forward's argmax is
// the token whose id is its position, so a reply does not depend on what else runs. It counts the widest step it served.
type batchResident struct {
	fakeResident
	slots      int
	sequential bool // a verify costs as many steps as it checks tokens
	maxStep    atomic.Int32
}

func (f *batchResident) ResidentSubsystems() decoder.ResidentSubsystems {
	return decoder.ResidentSubsystems{Decode: batchDecode{f: f}, Prefill: decoder.NoopResidentPrefill{}, KV: batchKV{f: f}, Runtime: f}
}

func (f *batchResident) VerifyPathInfo() (bool, string, bool) { return !f.sequential, "", true }

func (f *batchResident) Forward(emb []float32, pos int) ([]float32, error) {
	time.Sleep(2 * time.Millisecond) // long enough that two requests sent together overlap
	return f.fakeResident.Forward(emb, pos)
}

type batchDecode struct {
	decoder.NoopResidentDecode
	f *batchResident
}

func (d batchDecode) BatchStepperAvailable() bool { return true }
func (d batchDecode) BatchStepRange() (int, int)  { return 2, d.f.slots }
func (d batchDecode) StepBatch(seqs []decoder.ResidentBatchSeq) ([]decoder.ResidentBatchOut, error) {
	d.f.maxStep.Store(max(d.f.maxStep.Load(), int32(len(seqs))))
	out := make([]decoder.ResidentBatchOut, len(seqs))
	for i, q := range seqs {
		lg, err := d.f.Forward(q.Emb, q.Pos)
		if err != nil {
			return nil, err
		}
		out[i] = decoder.ResidentBatchOut{Logits: lg, ID: -1}
	}
	return out, nil
}

type batchKV struct {
	decoder.NoopResidentKV
	f *batchResident
}

func (k batchKV) KVSlotterAvailable() bool { return true }
func (k batchKV) KVSlots() int             { return k.f.slots }
func (k batchKV) UseKVSlot(int) error      { return nil }

// batchBackend builds a batchResident, with the KV slots a Metal load of the model would ask for, and records what the load asked of it.
type batchBackend struct {
	decoder.Backend
	sequential bool
	rf         *batchResident
	asked      loadPlan
}

// loadPlan is what a load asks of its backend and what the planner makes of the model: the KV slots, the context, the memory kept for
// companions, and the placement with its KV and decode scratch on each GPU backend.
type loadPlan struct {
	slots, ctx      int
	pinned          bool
	extra, extraPos int64
	scratch         int64
	plans           map[string]decoder.Plan
}

func (b *batchBackend) BuildResident(m *decoder.Model) (decoder.ResidentForward, bool, error) {
	_, _, _, _, _, _, vocab := m.Dims()
	b.asked = loadPlan{slots: m.ResidentKVSlotsRequestFor("metal"), ctx: m.ResidentContextRequest(), pinned: m.ResidentContextPinned(),
		extra: m.ExtraResidentBytes(), extraPos: m.ExtraResidentKVPerPosition(), scratch: m.MetalDecodeScratchBytes(0), plans: map[string]decoder.Plan{}}
	for _, be := range []string{"metal", "cuda", "webgpu"} {
		b.asked.plans[be] = m.Plan(be, 8<<30, decoder.PlanRequest{Ctx: b.asked.ctx})
	}
	b.rf = &batchResident{fakeResident: fakeResident{vocab: vocab}, slots: b.asked.slots, sequential: b.sequential}
	return b.rf, true, nil
}

func (b *batchBackend) Close() error { return nil }

// Name is the backend whose operation table the decoder reads: Metal's keeps a recurrent model's state once per KV slot.
func (b *batchBackend) Name() string { return "metal" }

// linkBatchBackend registers b, for the length of the test, under the name it returns: one a load accepts, that this test binary does
// not link and that -backend auto never tries.
func linkBatchBackend(t *testing.T, b *batchBackend) string {
	t.Helper()
	const name = "webgpu"
	decoder.RegisterBackend(name, func() (decoder.Backend, error) {
		cpu, err := decoder.NewBackend("cpu")
		b.Backend = cpu
		return b, err
	})
	t.Cleanup(func() { decoder.RegisterBackend(name, nil) }) // the registry reads a nil factory as a backend that is not linked
	return name
}

// residentServed loads the committed tiny fixture (tinyServed's own fixture,
// prefillpath_test.go) through a fake backend that reports residency — giving
// lm.model.ResidentActive() == true and, via the returned *fakeResident, a settable
// ContextCap() (rf.capPos), without a GPU.
func residentServed(t *testing.T) (*loadedModel, *fakeResident) {
	t.Helper()
	p := filepath.Join("../../../testdata/glm-tiny.gguf")
	if _, err := os.Stat(p); err != nil {
		t.Skipf("no committed tiny fixture at %s", p)
	}
	be := &fakeResidencyBackend{}
	name := "fake-resident-m01"
	decoder.RegisterBackend(name, func() (decoder.Backend, error) {
		cpu, err := decoder.NewBackend("cpu")
		if err != nil {
			return nil, err
		}
		be.Backend = cpu
		return be, nil
	})
	m, err := decoder.Load(p, decoder.Options{Backend: name, Quant: "int8int8"})
	if err != nil {
		t.Fatalf("load tiny fixture with fake resident backend: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	if !m.ResidentActive() {
		t.Fatal("fake resident backend did not activate — ResidentActive() = false")
	}
	return &loadedModel{modelIdentity: modelIdentity{name: "tiny-resident", model: m}}, be.rf
}

// TestLoadedModel_residentPathTrueForAdapterWhenResidentActive is M-01's own gate
// (docs/audit-2026-09-10.md): residentPath (and prepare's context-window enforcement with it) must
// key off ResidentActive(), not "no adapter" — an adapter's own first turn still runs resident GPU
// decode when one is active (decoder/model.go's generateInto useGPU condition doesn't exclude
// adapters), so `lm.adapter == ""` wrongly reported false for exactly the case that needed the
// tighter resident cap enforced.
func TestLoadedModel_residentPathTrueForAdapterWhenResidentActive(t *testing.T) {
	lm, _ := residentServed(t)
	lm.adapter = "ft" // an adapter model — the case the old `lm.adapter == ""` predicate missed

	if !lm.residentPath() {
		t.Error("residentPath() = false for an adapter model with an active resident — want true: " +
			"ResidentActive() is what determines whether the resident cap applies, not the adapter name")
	}

	lm.adapter = ""
	if !lm.residentPath() {
		t.Error("residentPath() = false with no adapter and an active resident — want true")
	}
}

// TestLoadedModel_residentPathNilModel guards the nil-safety this method adds over a bare
// lm.model.ResidentActive() call — an embedding-only loadedModel (lm.model == nil, per
// s.pathFields' own guard) must not panic.
func TestLoadedModel_residentPathNilModel(t *testing.T) {
	lm := &loadedModel{modelIdentity: modelIdentity{name: "embed-only"}}
	if lm.residentPath() {
		t.Error("residentPath() = true with lm.model == nil, want false")
	}
}

// TestServe_prepareEnforcesResidentCapForAdapter reproduces M-01's scenario end to end: an adapter model whose
// resident backend has a smaller context cap than MaxPositions must have prepare enforce the SMALLER cap,
// matching what generateInto's useGPU condition admits for an adapter's first turn. Enforcing the uncapped
// MaxPositions lets a resident prefill past the cap die mid-request instead of being rejected cleanly up
// front.
func TestServe_prepareEnforcesResidentCapForAdapter(t *testing.T) {
	lm, rf := residentServed(t)
	lm.adapter = "ft"

	maxPos := lm.model.Config().MaxPositions
	capPos := 4
	if maxPos <= capPos {
		t.Skipf("tiny fixture's MaxPositions (%d) is not larger than the test cap (%d)", maxPos, capPos)
	}
	rf.capPos = capPos

	one := 1
	sm := sampling{MaxTokens: &one}

	// A prompt inside the resident cap must be accepted.
	if _, err := lm.prepare(sm, make([]int, capPos-1), lm.residentPath()); err != nil && strings.Contains(err.Error(), "context_length_exceeded") {
		t.Errorf("a prompt under the resident cap (%d) was rejected: %v", capPos-1, err)
	}
	// A prompt past the resident cap, but still under MaxPositions, must be rejected cleanly: a `lm.adapter == ""`
	// predicate would let it die mid-prefill (M-01).
	if _, err := lm.prepare(sm, make([]int, capPos+1), lm.residentPath()); err == nil || !strings.Contains(err.Error(), "context_length_exceeded") {
		t.Errorf("a prompt past the resident cap (%d) but under MaxPositions (%d) was not rejected as context_length_exceeded: %v", capPos+1, maxPos, err)
	}
}

// TestServe_contextLengthRemedy (R19) goes through prepare, the caller. A prompt that the SERVER's resident KV capacity rejects
// (smaller than the model's window) must say that it is the server's -ctx and name the way out; a prompt that exceeds the MODEL's own
// window must not suggest a flag that cannot help.
func TestServe_contextLengthRemedy(t *testing.T) {
	lm, rf := residentServed(t)
	maxPos := lm.model.Config().MaxPositions
	capPos := 4
	if maxPos <= capPos+1 {
		t.Skipf("tiny fixture's MaxPositions (%d) is not larger than the test cap (%d)", maxPos, capPos)
	}
	rf.capPos = capPos
	one := 1
	sm := sampling{MaxTokens: &one}

	_, err := lm.prepare(sm, make([]int, capPos+1), true)
	if err == nil || !strings.Contains(err.Error(), "context_length_exceeded") {
		t.Fatalf("a prompt past the resident cap was not rejected: %v", err)
	}
	for _, want := range []string{"-ctx", fmt.Sprintf("%d", capPos+2), fmt.Sprintf("up to %d", maxPos), "not the model's limit"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("resident-cap 400 lacks %q: %v", want, err)
		}
	}

	// The model's own window is the limit here (not the resident path), so -ctx cannot help and is not suggested.
	_, err = lm.prepare(sm, make([]int, maxPos+1), false)
	if err == nil || !strings.Contains(err.Error(), "context_length_exceeded") {
		t.Fatalf("a prompt past the model's own window was not rejected: %v", err)
	}
	if strings.Contains(err.Error(), "-ctx") {
		t.Errorf("the model's own window is the limit, yet the 400 suggests -ctx: %v", err)
	}
}
