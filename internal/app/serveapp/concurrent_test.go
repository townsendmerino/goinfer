package serveapp

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/giw"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestAdmission_capN: with capacity N (MC3c, -max-concurrent), N holders enter without waiting, the next waits, and a
// release hands its turn to the front of the queue in arrival order.
func TestAdmission_capN(t *testing.T) {
	var a admission
	a.setCap(2)
	ctx := context.Background()
	for i := range 2 {
		if !a.enter(ctx, admissionRecord{}) {
			t.Fatalf("holder %d must enter immediately at capacity 2", i+1)
		}
	}
	order := make(chan int, 2)
	var wg sync.WaitGroup
	for i := 1; i <= 2; i++ {
		wg.Go(func() {
			if a.enter(ctx, admissionRecord{}) {
				order <- i
			}
		})
		time.Sleep(20 * time.Millisecond) // waiter 1 queues before waiter 2
	}
	select {
	case i := <-order:
		t.Fatalf("waiter %d entered while both turns were held", i)
	case <-time.After(50 * time.Millisecond):
	}
	a.release()
	if got := <-order; got != 1 {
		t.Fatalf("first release admitted waiter %d, want 1 (FIFO)", got)
	}
	a.release()
	if got := <-order; got != 2 {
		t.Fatalf("second release admitted waiter %d, want 2", got)
	}
	wg.Wait()
	a.release()
	a.release()
	if !a.enter(ctx, admissionRecord{}) {
		t.Fatal("after every release a turn must be free again")
	}
}

// TestSessionLRU_checkout: a session a generation holds is never handed to another, a full LRU whose sessions are all
// busy serves a transient session instead of taking one, checkin makes a session reusable, and save skips a busy one.
func TestSessionLRU_checkout(t *testing.T) {
	m, err := decoder.Load(buildSyntheticBase(t), decoder.Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	l := newSessionLRU(m, 2, 0, "fp")
	commit := func(s *decoder.Session, prompt []int) {
		ch, gen := s.Generate(context.Background(), prompt, 3, decoder.SamplingParams{})
		for range ch {
		}
		if gen.Err() != nil {
			t.Fatalf("generate: %v", gen.Err())
		}
	}
	a := []int{1, 4, 2, 7, 3}
	s1 := l.Acquire(a)
	commit(s1, a)
	// s1 is still checked out: a continuation of the same conversation must NOT get it
	s2 := l.Acquire(append(slices.Clone(s1.Tokens()), 5))
	if s2 == s1 {
		t.Fatal("acquire handed out a session another generation holds")
	}
	// both resident sessions busy and the LRU full: a transient session, never one of them
	s3 := l.Acquire([]int{9, 9, 9})
	if s3 == s1 || s3 == s2 || slices.Contains(l.Order(), s3) {
		t.Fatal("with every session busy, acquire must serve a transient session outside the LRU")
	}
	l.Checkin(s3)
	if len(l.Order()) != 2 {
		t.Fatalf("a transient session joined the LRU: %d sessions", len(l.Order()))
	}
	// save skips a busy session
	dir := t.TempDir()
	commit(s2, append(slices.Clone(s1.Tokens()), 5))
	l.Checkin(s2)
	if err := l.Save(dir); err != nil {
		t.Fatalf("save: %v", err)
	}
	files, _ := filepath.Glob(filepath.Join(dir, "session-*"))
	if len(files) != 1 {
		t.Errorf("save wrote %d snapshots with one session busy, want 1 (the idle one)", len(files))
	}
	// once checked in, the conversation's own session is reused
	l.Checkin(s1)
	cont := append(slices.Clone(s1.Tokens()), 6)
	if got := l.Acquire(cont); got != s1 {
		t.Error("after checkin, the continuation did not reuse its own session")
	}
}

// TestServe_maxConcurrentMatchesAlone is MC3c's gate 1 through the real
// request path: 4 multi-turn conversations driven through drive() at the same time, on one CPU model with
// -max-concurrent 4, each produce byte-identical text to the same conversation driven alone, and reuse their own
// history on every turn. It needs a real checkpoint with a tokenizer: GOINFER_MC3C_MODEL (a .gguf), skipped without.
func TestServe_maxConcurrentMatchesAlone(t *testing.T) {
	path := os.Getenv("GOINFER_MC3C_MODEL")
	if path == "" {
		t.Skip("set GOINFER_MC3C_MODEL to a .gguf checkpoint")
	}
	m, err := decoder.Load(path, decoder.Options{Backend: "cpu", Quant: "int4"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	tk, err := tokenizer.LoadGGUF(path)
	if err != nil {
		t.Fatalf("tokenizer: %v", err)
	}
	const nConv, turns, maxTok = 4, 3, 24
	newLM := func(concurrent int) *loadedModel {
		lm := &loadedModel{modelIdentity: modelIdentity{tk: tk, model: m, name: "m", fp: "fp"}, modelConcurrency: modelConcurrency{sessions: newSessionLRU(m, 4, 0, "fp")}}
		lm.setConcurrency(config{maxConcurrent: concurrent, kvSessions: 4})
		return lm
	}
	type turn struct {
		text   string
		reused int
	}
	conv := func(lm *loadedModel, c int) []turn {
		prompt, _ := tk.Encode("You are a helpful assistant. Conversation "+string(rune('A'+c))+": tell me about rate limiters.", false)
		var out []turn
		for tn := range turns {
			ok, _ := lm.tryEnter(context.Background(), admissionRecord{}, nil)
			if !ok {
				t.Errorf("conversation %d turn %d: not admitted", c, tn)
				return out
			}
			var sb strings.Builder
			res, derr := lm.drive(context.Background(),
				genRequest{promptIDs: prompt, maxTokens: maxTok}, nil, nil, func(s string) { sb.WriteString(s) })
			lm.exit()
			if derr != nil {
				t.Errorf("conversation %d turn %d: %v", c, tn, derr)
				return out
			}
			out = append(out, turn{sb.String(), res.reused.Tokens})
			next, _ := tk.Encode(sb.String()+" And then?", false)
			prompt = append(slices.Clone(prompt), next...)
		}
		return out
	}
	alone := make([][]turn, nConv)
	for c := range nConv {
		alone[c] = conv(newLM(1), c)
	}
	lm := newLM(4)
	if lm.concurrent != 4 {
		t.Fatalf("setConcurrency gave %d, want 4 (model CPUConcurrentSafe=%v)", lm.concurrent, m.CPUConcurrentSafe())
	}
	together := make([][]turn, nConv)
	var wg sync.WaitGroup
	for c := range nConv {
		wg.Go(func() { together[c] = conv(lm, c) })
	}
	wg.Wait()
	for c := range nConv {
		for tn := range alone[c] {
			if tn >= len(together[c]) {
				t.Fatalf("conversation %d: only %d turns concurrently", c, len(together[c]))
			}
			a, b := alone[c][tn], together[c][tn]
			if a.text != b.text {
				t.Errorf("conversation %d turn %d: concurrent text differs from alone:\n alone    %q\n together %q", c, tn, a.text, b.text)
			}
			if tn > 0 && b.reused == 0 {
				t.Errorf("conversation %d turn %d: reused nothing concurrently (alone reused %d)", c, tn, a.reused)
			}
		}
	}
}

// TestAdmission_load: load counts holders plus waiters — what the prefill-memory share reads, so a lone request sees 0
// ahead of it and keeps the whole margin.
func TestAdmission_load(t *testing.T) {
	var a admission
	a.setCap(1)
	if a.load() != 0 {
		t.Fatalf("idle load = %d, want 0", a.load())
	}
	ctx := context.Background()
	a.enter(ctx, admissionRecord{})
	done := make(chan struct{})
	go func() { a.enter(ctx, admissionRecord{}); close(done) }()
	for a.load() != 2 {
		time.Sleep(time.Millisecond)
	}
	a.release()
	<-done
	if a.load() != 1 {
		t.Fatalf("after the hand-off load = %d, want 1", a.load())
	}
	a.release()
}

// TestSetConcurrency_reportsTheDecidedValue: the concurrency line serve prints comes from setConcurrency
// itself, after it has decided, not from the load banner, which runs before and would read the value before
// setConcurrency set it.
func TestSetConcurrency_reportsTheDecidedValue(t *testing.T) {
	m, err := decoder.Load(buildSyntheticBase(t), decoder.Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	if !m.CPUConcurrentSafe() {
		t.Skip("synthetic base is not CPU-concurrent-safe")
	}
	lm := &loadedModel{modelIdentity: modelIdentity{model: m, name: "m", fp: "fp"}, modelConcurrency: modelConcurrency{sessions: newSessionLRU(m, 4, 0, "fp")}}
	line := lm.setConcurrency(config{maxConcurrent: 4, kvSessions: 4})
	if lm.concurrent != 4 || !strings.Contains(line, "4 generations at once") {
		t.Errorf("setConcurrency decided %d and reported %q", lm.concurrent, line)
	}
	if line := lm.setConcurrency(config{maxConcurrent: 1, kvSessions: 4}); lm.concurrent != 1 || line != "" {
		t.Errorf("-max-concurrent 1: decided %d, reported %q (want 1 and nothing)", lm.concurrent, line)
	}
}

// buildStreamableGIW writes a synthetic Llama (experts 0) or Mixtral checkpoint whose int8 projections are 64 KB, so a
// --stream-weights load of it builds a pager, and returns it as a .giw.
func buildStreamableGIW(t *testing.T, layers, experts int) string {
	t.Helper()
	const hidden, heads, headDim, inter, vocab = 128, 4, 32, 512, 64
	q := heads * headDim
	dir := t.TempDir()
	arch, moe := `"model_type":"llama"`, ""
	if experts > 0 {
		arch = `"model_type":"mixtral"`
		moe = fmt.Sprintf(`"num_local_experts":%d,"num_experts_per_tok":2,`, experts)
	}
	cfg := fmt.Sprintf(`{%s,%s"vocab_size":%d,"hidden_size":%d,"num_hidden_layers":%d,"num_attention_heads":%d,
		"num_key_value_heads":%d,"head_dim":%d,"intermediate_size":%d,"max_position_embeddings":128,"rms_norm_eps":1e-6,
		"rope_theta":10000}`, arch, moe, vocab, hidden, layers, heads, heads, headDim, inter)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	ts, shapes := map[string][]float32{}, map[string][]int{}
	seed := 0
	add := func(name string, shape ...int) {
		seed++
		d := make([]float32, prod(shape))
		for i := range d {
			h := uint32((i+1)*2654435761 + seed*40503)
			d[i] = float32(int32(h)) / float32(1<<31) * 0.1
		}
		ts[name], shapes[name] = d, shape
	}
	add("model.embed_tokens.weight", vocab, hidden)
	add("model.norm.weight", hidden)
	add("lm_head.weight", vocab, hidden)
	for l := range layers {
		p := fmt.Sprintf("model.layers.%d", l)
		add(p+".self_attn.q_proj.weight", q, hidden)
		add(p+".self_attn.k_proj.weight", q, hidden)
		add(p+".self_attn.v_proj.weight", q, hidden)
		add(p+".self_attn.o_proj.weight", hidden, q)
		add(p+".input_layernorm.weight", hidden)
		add(p+".post_attention_layernorm.weight", hidden)
		if experts == 0 {
			add(p+".mlp.gate_proj.weight", inter, hidden)
			add(p+".mlp.up_proj.weight", inter, hidden)
			add(p+".mlp.down_proj.weight", hidden, inter)
			continue
		}
		add(p+".block_sparse_moe.gate.weight", experts, hidden)
		for e := range experts {
			ep := fmt.Sprintf("%s.block_sparse_moe.experts.%d.", p, e)
			add(ep+"w1.weight", inter, hidden)
			add(ep+"w3.weight", inter, hidden)
			add(ep+"w2.weight", hidden, inter)
		}
	}
	writeST(t, filepath.Join(dir, "model.safetensors"), ts, shapes)
	m, err := decoder.Load(dir, decoder.Options{Backend: "cpu", Quant: "int8"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	blob, err := decoder.SerializeWeightsForTarget(m.Weights(), "streamed-concurrency", decoder.GIWTargetForBackend("cpu"))
	m.Close()
	if err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(t.TempDir(), "model.giw")
	if err := os.WriteFile(out, giw.Write(blob, nil), 0o644); err != nil {
		t.Fatal(err)
	}
	return out
}

// TestSetConcurrency_streamedModels: serve runs -max-concurrent generations, capped by -kv-sessions, of a model that
// streams its weights through either expert pager mode or the dense layer pager.
func TestSetConcurrency_streamedModels(t *testing.T) {
	moe, dense := buildStreamableGIW(t, 2, 4), buildStreamableGIW(t, 8, 0)
	for _, c := range []struct {
		name  string
		path  string
		opts  decoder.Options
		want  int
		pager string // what the load logs when it builds the pager
	}{
		{"expert pager mmap", moe, decoder.Options{MoEPager: "mmap"}, 4, "expert paging (mmap)"},
		{"expert pager pool", moe, decoder.Options{MoEPager: "pool"}, 4, "expert paging (pread)"},
		{"layer pager", dense, decoder.Options{}, 4, "dense weight streaming"},
	} {
		t.Run(c.name, func(t *testing.T) {
			opts := c.opts
			opts.Backend, opts.StreamWeights, opts.WeightCacheBytes, opts.AcceptSlowMoE = "cpu", true, 1, true
			var log strings.Builder
			decoder.SetLogger(slog.New(slog.NewTextHandler(&log, nil)))
			m, err := decoder.Load(c.path, opts)
			decoder.SetLogger(nil)
			if err != nil {
				t.Fatalf("load: %v", err)
			}
			defer m.Close()
			if !strings.Contains(log.String(), c.pager) || m.ResidentActive() {
				t.Fatalf("the load built no %q pager on the CPU; it logged:\n%s", c.pager, log.String())
			}
			lm := &loadedModel{modelIdentity: modelIdentity{model: m, name: "m", fp: "fp"},
				modelConcurrency: modelConcurrency{sessions: newSessionLRU(m, 4, 0, "fp")}}
			line := lm.setConcurrency(config{maxConcurrent: 4, kvSessions: 4})
			if lm.concurrent != c.want {
				t.Fatalf("setConcurrency decided %d, want %d (line %q)", lm.concurrent, c.want, line)
			}
			if !strings.Contains(line, fmt.Sprintf("%d generations at once", c.want)) {
				t.Errorf("concurrency line %q does not report %d generations", line, c.want)
			}
			if line := lm.setConcurrency(config{maxConcurrent: 4, kvSessions: 2}); lm.concurrent != 2 {
				t.Errorf("-kv-sessions 2: decided %d, want 2 (line %q)", lm.concurrent, line)
			}
		})
	}
}
