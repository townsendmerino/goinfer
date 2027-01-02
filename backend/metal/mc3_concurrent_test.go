//go:build darwin && goinfer_testhooks

package metal

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// mc3Checkpoint is the checkpoint the MC3 end-to-end tests load, GOINFER_METAL_MC3_MODEL (the 1.5B by default), and the
// file its tokenizer is read from, GOINFER_METAL_MC3_TOKENIZER (the checkpoint itself by default). A .giw bundle is
// named with its .gguf as the tokenizer: that is how the 7B loads here, weights aliased from the bundle, where the
// .gguf's own load path does not fit.
func mc3Checkpoint(t *testing.T) (path, tokPath string) {
	t.Helper()
	home, _ := os.UserHomeDir()
	path = os.Getenv("GOINFER_METAL_MC3_MODEL")
	if path == "" {
		path = filepath.Join(home, "models", "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")
	}
	tokPath = os.Getenv("GOINFER_METAL_MC3_TOKENIZER")
	if tokPath == "" {
		tokPath = path
	}
	for _, p := range []string{path, tokPath} {
		if strings.HasPrefix(p, "/Volumes/") || strings.HasPrefix(p, "/srv/models") {
			t.Fatalf("%s is on the archive, not the bench set (CLAUDE.md)", p)
		}
		if _, err := os.Stat(p); err != nil {
			t.Skipf("no checkpoint at %s: %v", p, err)
		}
	}
	return path, tokPath
}

// TestMC3_concurrentMatchesAloneOnMetal is MC3's identity gate through the production Generate path on a real
// checkpoint: 4 conversations × 3 turns × 32 greedy tokens, generating at once
// on one Metal resident with EnableResidentConcurrency(4), each emit exactly the ids — and reuse exactly the prefix —
// they do when the same conversations run one after another on a model without concurrency. Greedy tokens a batched
// step serves continue on the host-argmax path; alone they take the device argmax (ForwardArgmax) — so this also pins
// that production's greedy fast path and the full-logits path agree, which MC3 relies on.
//
//	GOINFER_METAL_MC3=1 go test -tags goinfer_testhooks -count=1 -run '^TestMC3_concurrentMatchesAloneOnMetal$' -v ./metal/
func TestMC3_concurrentMatchesAloneOnMetal(t *testing.T) {
	if os.Getenv("GOINFER_METAL_MC3") != "1" {
		t.Skip("set GOINFER_METAL_MC3=1 (loads a real checkpoint twice)")
	}
	path, tokPath := mc3Checkpoint(t)
	const nConv, turns, maxTok = 4, 3, 32
	load := func() *decoder.Model {
		m, err := decoder.Load(path, decoder.Options{Backend: "metal", Quant: "int4", ResidentContext: 1024, ResidentKVSlots: nConv})
		if err != nil {
			t.Fatalf("load: %v", err)
		}
		if !m.ResidentActive() || m.ResidentKVSlots() != nConv {
			m.Close()
			t.Fatalf("resident %v with %d slots, want %d", m.ResidentActive(), m.ResidentKVSlots(), nConv)
		}
		return m
	}
	type turn struct {
		ids    []int
		reused int
	}
	tk, err := tokenizer.LoadGGUF(tokPath)
	if err != nil {
		t.Skipf("tokenizer: %v", err)
	}
	enc := func(s string) []int {
		ids, err := tk.Encode(s, false)
		if err != nil {
			t.Fatalf("encode: %v", err)
		}
		return ids
	}
	asks := []string{"a Python function that returns the n-th Fibonacci number", "a Go function that reverses a slice of ints",
		"a JavaScript function that debounces another function", "a SQL query listing the ten most recent orders"}
	run := func(m *decoder.Model, c int) []turn {
		prompt := enc("<|im_start|>user\nWrite " + asks[c] + ".<|im_end|>\n<|im_start|>assistant\n")
		var out []turn
		for tn := range turns {
			ch, gen := m.Generate(context.Background(), prompt, maxTok, decoder.SamplingParams{})
			var ids []int
			for id := range ch {
				ids = append(ids, id)
			}
			if err := gen.Err(); err != nil {
				t.Errorf("conversation %d turn %d: %v", c, tn, err)
				return out
			}
			out = append(out, turn{ids, gen.PrefillReused})
			prompt = append(append(slices.Clone(prompt), ids...), enc("<|im_end|>\n<|im_start|>user\nNow make it shorter.<|im_end|>\n<|im_start|>assistant\n")...)
		}
		return out
	}
	mAlone := load()
	alone := make([][]turn, nConv)
	for c := range nConv {
		alone[c] = run(mAlone, c)
	}
	mAlone.Close()
	debug.FreeOSMemory()

	m := load()
	defer m.Close()
	if got := m.EnableResidentConcurrency(nConv); got != nConv {
		t.Fatalf("EnableResidentConcurrency(%d) = %d: the resident cannot batch", nConv, got)
	}
	concurrent := make([][]turn, nConv)
	var wg sync.WaitGroup
	for c := range nConv {
		wg.Go(func() {
			concurrent[c] = run(m, c)
		})
	}
	wg.Wait()
	b := m.ResidentForwardForTest().(*metalResident).r.batch
	if b.steps == 0 || b.maxSeqs < 2 {
		t.Errorf("%d batched steps (largest %d sequences): the concurrent tokens never batched", b.steps, b.maxSeqs)
	}
	t.Logf("batched steps %d serving %d tokens, largest %d", b.steps, b.seqs, b.maxSeqs)
	for c := range nConv {
		for tn := range alone[c] {
			if tn >= len(concurrent[c]) {
				t.Fatalf("conversation %d: %d turns concurrently, %d alone", c, len(concurrent[c]), len(alone[c]))
			}
			a, b := alone[c][tn], concurrent[c][tn]
			if !slices.Equal(a.ids, b.ids) {
				t.Errorf("conversation %d turn %d: concurrent %v, alone %v", c, tn, b.ids, a.ids)
			}
			if a.reused != b.reused {
				t.Errorf("conversation %d turn %d: concurrent reused %d, alone %d", c, tn, b.reused, a.reused)
			}
		}
		t.Logf("conversation %d: reused per turn %v; turn 0 %d tokens", c, func() []int {
			var r []int
			for _, x := range concurrent[c] {
				r = append(r, x.reused)
			}
			return r
		}(), len(concurrent[c][0].ids))
	}
}

// TestMC3_concurrentSampledMatchesAloneOnMetal: the same scenario at temperature 0.8, each conversation with its own
// seed. Temperature-only tokens are drawn on-device (ForwardSample alone; a batched step's per-row draw concurrently),
// so each conversation must emit exactly the ids it emits alone — and some draws must really have been made in steps.
//
//	GOINFER_METAL_MC3=1 go test -tags goinfer_testhooks -count=1 -run '^TestMC3_concurrentSampledMatchesAloneOnMetal$' -v ./metal/
func TestMC3_concurrentSampledMatchesAloneOnMetal(t *testing.T) {
	if os.Getenv("GOINFER_METAL_MC3") != "1" {
		t.Skip("set GOINFER_METAL_MC3=1 (loads a real checkpoint twice)")
	}
	path, tokPath := mc3Checkpoint(t)
	tk, err := tokenizer.LoadGGUF(tokPath)
	if err != nil {
		t.Skipf("tokenizer: %v", err)
	}
	const nConv, maxTok = 4, 48
	load := func() *decoder.Model {
		m, err := decoder.Load(path, decoder.Options{Backend: "metal", Quant: "int4", ResidentContext: 1024, ResidentKVSlots: nConv})
		if err != nil {
			t.Fatalf("load: %v", err)
		}
		return m
	}
	asks := []string{"a haiku about rivers", "a limerick about a cat", "two sentences about Mars", "a riddle about time"}
	run := func(m *decoder.Model, c int) []int {
		ids, _ := tk.Encode("<|im_start|>user\nWrite "+asks[c]+".<|im_end|>\n<|im_start|>assistant\n", false)
		ch, gen := m.Generate(context.Background(), ids, maxTok, decoder.SamplingParams{Temperature: 0.8, Seed: int64(7 + c)})
		var out []int
		for id := range ch {
			out = append(out, id)
		}
		if err := gen.Err(); err != nil {
			t.Errorf("conversation %d: %v", c, err)
		}
		if gen.DeviceSampled == 0 {
			t.Errorf("conversation %d drew nothing on-device: not the path under test", c)
		}
		return out
	}
	mAlone := load()
	alone := make([][]int, nConv)
	for c := range nConv {
		alone[c] = run(mAlone, c)
	}
	mAlone.Close()
	debug.FreeOSMemory()
	m := load()
	defer m.Close()
	if got := m.EnableResidentConcurrency(nConv); got != nConv {
		t.Fatalf("EnableResidentConcurrency(%d) = %d", nConv, got)
	}
	together := make([][]int, nConv)
	var wg sync.WaitGroup
	for c := range nConv {
		wg.Go(func() { together[c] = run(m, c) })
	}
	wg.Wait()
	for c := range nConv {
		if !slices.Equal(alone[c], together[c]) {
			t.Errorf("conversation %d: concurrent %v, alone %v", c, together[c], alone[c])
		}
	}
	st := m.ResidentBatchStats()
	if st.Steps == 0 {
		t.Error("no batched step ran: the sampled tokens never joined one")
	}
	t.Logf("steps %d serving %d tokens, sizes %v, solo %d", st.Steps, st.StepTokens, st.StepSizes[:6], st.SoloTokens)
}

// swReply is one generation's result.
type swReply struct {
	ids []int
	gen *decoder.Generation
}

// swRun is what TestKVShareWait_metal's three conversations did in one run.
type swRun struct {
	a, b, c swReply
	waited  bool  // B began to wait while A was held
	bChunks []int // the row each chunk B cut starts at
}

// swConversations runs C, A and B on a Metal resident with three KV slots: C decodes throughout; A's prefill is held after its first
// chunk; B, over the same preamble, starts then, and A goes on only once B has begun to wait or has finished. With cancelA, A is
// cancelled at that point instead of going on.
func swConversations(t *testing.T, path string, wait, cancelA bool, pa, pb, pc []int) swRun {
	t.Helper()
	const slots, chunk, maxTok, cTok = 3, 256, 24, 1500
	m, err := decoder.Load(path, decoder.Options{Backend: "metal", Quant: mc3TestQuant, ResidentContext: 2048, ResidentKVSlots: slots,
		ResidentPrefillChunk: chunk, KVShareWait: wait})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	if !m.ResidentActive() {
		t.Fatalf("not resident: %s", m.ResidentDecline())
	}
	if got := m.EnableResidentConcurrency(slots); got != slots {
		t.Fatalf("EnableResidentConcurrency(%d) = %d", slots, got)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	var out swRun
	bt := decoder.ResidentBatcherForTest(m)
	reached, opened := make(chan struct{}), make(chan struct{})
	open := sync.OnceFunc(func() { close(opened) })
	defer open()
	hold := sync.OnceFunc(func() { close(reached); <-opened })
	bt.ChunkHookForTest = func(prompt []int, from int) {
		switch {
		case slices.Equal(prompt, pa) && from > 0:
			hold()
		case slices.Equal(prompt, pb):
			out.bChunks = append(out.bChunks, from)
		}
	}
	start := func(ctx context.Context, prompt []int, n int) (reply <-chan swReply, tokens *atomic.Int64) {
		ch, gen := m.Generate(ctx, prompt, n, decoder.SamplingParams{})
		done := make(chan swReply, 1)
		tokens = new(atomic.Int64)
		go func() {
			var ids []int
			for id := range ch {
				ids = append(ids, id)
				tokens.Add(1)
			}
			done <- swReply{ids, gen}
		}()
		return done, tokens
	}
	until := func(what string, ok func() bool) {
		t.Helper()
		for !ok() {
			if ctx.Err() != nil {
				t.Fatalf("timed out waiting until %s", what)
			}
			time.Sleep(200 * time.Microsecond)
		}
	}
	rc, decoded := start(ctx, pc, cTok)
	until("C decodes", func() bool { return decoded.Load() > 0 })
	ctxA, stopA := context.WithCancel(ctx)
	defer stopA()
	ra, _ := start(ctxA, pa, maxTok)
	select {
	case <-reached:
	case <-ctx.Done():
		t.Fatal("A never reached its second chunk")
	}
	rb, _ := start(ctx, pb, maxTok)
	until("B has waited or finished", func() bool { return len(rb) > 0 || bt.Flights.Waits() > 0 })
	out.waited = bt.Flights.Waits() > 0
	if len(ra) > 0 {
		t.Error("A finished while it was held")
	}
	if cancelA {
		stopA()
	}
	open()
	out.a, out.b = <-ra, <-rb
	if len(rc) > 0 {
		t.Error("C finished before A and B, so it did not decode throughout")
	}
	out.c = <-rc
	for who, r := range map[string]swReply{"A": out.a, "B": out.b, "C": out.c} {
		if err := r.gen.Err(); err != nil && !(who == "A" && cancelA && errors.Is(err, context.Canceled)) {
			t.Errorf("%s: %v", who, err)
		}
	}
	if len(out.b.ids) != maxTok || len(out.c.ids) != cTok {
		t.Errorf("B emitted %d tokens and C %d, want %d and %d", len(out.b.ids), len(out.c.ids), maxTok, cTok)
	}
	return out
}

// TestKVShareWait_metal drives Options.KVShareWait on a Metal resident. A and B share a 1,000-token preamble (fifteen whole blocks,
// 960 rows) and B arrives between two chunks of A's prefill while C decodes. With the option B waits, copies the 960 rows and
// prefills its own tail in one pass; without it B prefills its whole prompt, in chunks, while A is held. If A is cancelled during
// the wait, B prefills its whole prompt. Every reply is the one of the run without the option, token for token.
func TestKVShareWait_metal(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	const pre, own, shared = 1000, 70, 960
	path := mc3FixtureWriter(t, 4096)
	preamble := make([]int, pre)
	for i := range preamble {
		preamble[i] = 100 + (i*37)%15000
	}
	conv := func(c int) []int {
		p := slices.Clone(preamble)
		for i := range own {
			p = append(p, 16000+c*500+i)
		}
		return p
	}
	pa, pb := conv(0), conv(1)
	pc := make([]int, 40)
	for i := range pc {
		pc[i] = 19000 + i*11
	}

	off := swConversations(t, path, false, false, pa, pb, pc)
	if off.waited || off.b.gen.KVShareWait != 0 || off.b.gen.PrefillReused != 0 {
		t.Errorf("without the option B waited (%v, %v) or reused %d rows", off.waited, off.b.gen.KVShareWait, off.b.gen.PrefillReused)
	}
	if len(off.bChunks) == 0 {
		t.Error("without the option B cut no chunk, so the runs with it show no prefill saved")
	}
	if slices.Equal(off.a.ids, off.b.ids) {
		t.Error("A and B reply alike, so a reply does not show whose rows it was computed from")
	}
	same := func(t *testing.T, who string, got, want swReply) {
		t.Helper()
		if !slices.Equal(got.ids, want.ids) {
			t.Errorf("%s replied %v, without the option %v", who, got.ids, want.ids)
		}
	}
	for _, tc := range []struct {
		name    string
		cancelA bool
		shared  int
	}{{"A publishes", false, shared}, {"A is cancelled", true, 0}} {
		t.Run(tc.name, func(t *testing.T) {
			on := swConversations(t, path, true, tc.cancelA, pa, pb, pc)
			g := on.b.gen
			if !on.waited || g.KVShareWait <= 0 {
				t.Errorf("B did not wait for A's prefill (began to wait: %v, reported %v)", on.waited, g.KVShareWait)
			}
			if g.PrefillShared != tc.shared || g.PrefillReused != tc.shared {
				t.Errorf("B copied %d rows and reused %d, want %d of both", g.PrefillShared, g.PrefillReused, tc.shared)
			}
			if cut := len(on.bChunks) > 0; cut == (tc.shared > 0) {
				t.Errorf("B cut chunks at %v with %d rows copied", on.bChunks, tc.shared)
			}
			if tc.cancelA {
				if len(on.a.ids) != 0 || !errors.Is(on.a.gen.Err(), context.Canceled) {
					t.Errorf("A emitted %v with error %v; it was meant to be cancelled inside its prefill", on.a.ids, on.a.gen.Err())
				}
			} else {
				same(t, "A", on.a, off.a)
			}
			same(t, "B", on.b, off.b)
			same(t, "C", on.c, off.c)
		})
	}
}
