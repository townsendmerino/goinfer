package engine

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

type adapterNoEvictResident struct {
	decoder.NoopResidentDecode
	decoder.NoopResidentPrefill
	decoder.NoopResidentKV
	decoder.NoopResidentRuntime
	vocab int
}

func (f *adapterNoEvictResident) ResidentSubsystems() decoder.ResidentSubsystems {
	return decoder.ResidentSubsystems{Decode: f, Prefill: f, KV: f, Runtime: f}
}
func (f *adapterNoEvictResident) AdapterAvailable() bool                          { return true }
func (f *adapterNoEvictResident) SetAdapter([]decoder.ResidentAdapterLayer) error { return nil }
func (f *adapterNoEvictResident) Forward(_ []float32, pos int) ([]float32, error) {
	out := make([]float32, f.vocab)
	out[pos%f.vocab] = 1
	return out, nil
}
func (f *adapterNoEvictResident) ForwardN(embs [][]float32, startPos int) ([][]float32, error) {
	out := make([][]float32, len(embs))
	for i := range embs {
		r, err := f.Forward(embs[i], startPos+i)
		if err != nil {
			return nil, err
		}
		out[i] = r
	}
	return out, nil
}
func (f *adapterNoEvictResident) UploadKV(int, int, []float32, []float32) error { return nil }
func (f *adapterNoEvictResident) TruncateTo(int)                                {}
func (f *adapterNoEvictResident) Reset()                                        {}
func (f *adapterNoEvictResident) Close() error                                  { return nil }

type adapterNoEvictBackend struct {
	decoder.Backend
}

func (b *adapterNoEvictBackend) BuildResident(m *decoder.Model) (decoder.ResidentForward, bool, error) {
	_, _, _, _, _, _, vocab := m.Dims()
	return &adapterNoEvictResident{vocab: vocab}, true, nil
}
func (b *adapterNoEvictBackend) Close() error { return nil }

type freshSessionPool struct {
	m       *decoder.Model
	adapter string
}

func (p *freshSessionPool) newBoundSession() *decoder.Session {
	s := p.m.NewSession(0)
	if p.adapter != "" {
		_ = s.UseAdapter(p.adapter)
	}
	return s
}
func (p *freshSessionPool) Acquire([]int) *decoder.Session { return p.newBoundSession() }
func (p *freshSessionPool) AcquireNoEvict([]int) (*decoder.Session, error) {
	return p.newBoundSession(), nil
}
func (p *freshSessionPool) Checkin(*decoder.Session) {}

func writeTinyAdapter(t *testing.T, hidden, qDim int) string {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "adapter_config.json"), []byte(`{"r":2,"lora_alpha":4}`), 0o644); err != nil {
		t.Fatal(err)
	}
	type entry struct {
		DType   string `json:"dtype"`
		Shape   []int  `json:"shape"`
		Offsets [2]int `json:"data_offsets"`
	}
	nA, nB := 2*hidden, qDim*2
	hdr, err := json.Marshal(map[string]entry{
		"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": {DType: "F32", Shape: []int{2, hidden}, Offsets: [2]int{0, nA * 4}},
		"base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": {DType: "F32", Shape: []int{qDim, 2}, Offsets: [2]int{nA * 4, (nA + nB) * 4}},
	})
	if err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 8+len(hdr)+(nA+nB)*4)
	binary.LittleEndian.PutUint64(buf[:8], uint64(len(hdr)))
	copy(buf[8:], hdr)
	off := 8 + len(hdr)
	for i := range nA + nB {
		binary.LittleEndian.PutUint32(buf[off+i*4:], math.Float32bits(0.01))
	}
	if err := os.WriteFile(filepath.Join(dir, "adapter_model.safetensors"), buf, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

func TestLocal_AdapterBoundResidentPreservesNoEvictScope(t *testing.T) {
	p := filepath.Join("..", "testdata", "llama-attnfa-tiny")
	if _, err := os.Stat(filepath.Join(p, "model.safetensors")); err != nil {
		t.Skipf("no committed tiny fixture at %s", p)
	}
	const beName = "fake-engine-adapter-noevict"
	decoder.RegisterBackend(beName, func() (decoder.Backend, error) {
		cpu, err := decoder.NewBackend("cpu")
		if err != nil {
			return nil, err
		}
		return &adapterNoEvictBackend{Backend: cpu}, nil
	})
	m, err := decoder.Load(p, decoder.Options{Backend: beName})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	t.Cleanup(func() { _ = m.Close() })
	if !m.ResidentActive() {
		t.Fatal("expected ResidentActive() == true")
	}
	hidden, _, heads, _, headDim, _, _ := m.Dims()
	if err := m.LoadAdapter("a", writeTinyAdapter(t, hidden, heads*headDim)); err != nil {
		t.Fatalf("LoadAdapter: %v", err)
	}

	// Populate the 1-slot resident with a non-ephemeral main turn.
	mainPrompt := []int{1, 2, 3, 4, 5, 6, 7, 8}
	ch1, g1 := m.Generate(context.Background(), mainPrompt, 3, decoder.SamplingParams{})
	var mainOut []int
	for id := range ch1 {
		mainOut = append(mainOut, id)
	}
	if g1.Err() != nil {
		t.Fatalf("main turn: %v", g1.Err())
	}

	// AdapterBound + ResidentActive + Speculative: CPU pool hands out a fresh adapter-bound session, so the turn
	// enters the GPU resident path and MUST preserve NoEvict on ctx and decline without evicting slot 0.
	loc := &Local{
		Model:        m,
		Pool:         &freshSessionPool{m: m, adapter: "a"},
		AdapterBound: true,
		Speculative:  true,
	}
	st := loc.Start(context.Background(), Request{
		PromptIDs: []int{20, 21, 22, 23},
		MaxTokens: 4,
		Scope:     decoder.KVScope{ReadOnly: true, NoEvict: true},
	})
	var emitted []int
	for id := range st.Tokens() {
		emitted = append(emitted, id)
	}
	rep := st.Report()
	st.Close()
	if len(emitted) != 0 || rep == nil || !errors.Is(rep.Err, decoder.ErrKVNoEvictDeclined) {
		t.Fatalf("AdapterBound NoEvict on 1-slot resident: emitted=%d rep=%+v, want 0 + ErrKVNoEvictDeclined", len(emitted), rep)
	}

	// Main Turn 2 retains 100% prefix reuse on slot 0.
	turn2 := append(append([]int{}, mainPrompt...), mainOut...)
	turn2 = append(turn2, 9, 10)
	ch2, g2 := m.Generate(context.Background(), turn2, 2, decoder.SamplingParams{})
	for range ch2 {
	}
	if g2.Err() != nil {
		t.Fatalf("main turn 2: %v", g2.Err())
	}
	if want := len(mainPrompt) + len(mainOut); g2.PrefillReused != want {
		t.Fatalf("main turn 2 reused %d, want %d (slot 0 was evicted!)", g2.PrefillReused, want)
	}
}
