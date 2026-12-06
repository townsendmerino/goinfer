package decoder

import (
	"context"
	"errors"
	"io/fs"
	"os"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/kvmgr"
)

// testModelPath picks a checkpoint for the model-gated session tests: the
// GOINFER_TEST_MODEL override (point it at any .gguf or HF dir) else the same
// gemma-3-270m fixture the other tests use. Tests skip if it's absent.
func testModelPath() string {
	if p := os.Getenv("GOINFER_TEST_MODEL"); p != "" {
		return p
	}
	return gemmaModelDir
}

func loadTestModel(t *testing.T) *Model {
	t.Helper()
	path := testModelPath()
	if _, err := os.Stat(path); errors.Is(err, fs.ErrNotExist) {
		t.Skipf("no model at %s — set GOINFER_TEST_MODEL to a .gguf/checkpoint", path)
	}
	m, err := Load(path, Options{})
	if err != nil {
		t.Fatalf("Load(%s): %v", path, err)
	}
	return m
}

// gen runs a (stream, *Generation)-returning Generate via the thunk and drains
// the stream, failing on a terminal error. The thunk keeps the two-value call
// out of an argument list (Go won't spread it alongside t).
func gen(t *testing.T, run func() (<-chan int, *Generation)) []int {
	t.Helper()
	stream, g := run()
	var ids []int
	for id := range stream {
		ids = append(ids, id)
	}
	if err := g.Err(); err != nil {
		t.Fatalf("generation error: %v", err)
	}
	return ids
}

// TestKVCache_TruncateTo_kvShared reproduces Gemma 4's awkward cache shape and
// asserts TruncateTo rewinds each layer correctly. Two Gemma 4 facts are baked
// in: (1) a KV-shared tail layer that never Appends (stays empty), and (2)
// layers with DIFFERENT per-position widths (per-layer head_dim) — wider than
// the cache's nominal kvDim. A truncation that used pos*kvDim uniformly would
// slice the wide layer to the wrong length (the bug that made Gemma 4 reuse
// diverge) and slice past the empty shared layer (a panic). Always runs (no
// model needed); the standing guard for the Gemma 4 prefix-reuse path.
func TestKVCache_TruncateTo_kvShared(t *testing.T) {
	const layers, kvHeads, headDim = 3, 1, 4
	kvDim := kvHeads * headDim // nominal = 4
	c := NewKVCache(layers, kvHeads, headDim, 0, 8, nil)
	c.c.ManualPos = true                // gemma4 advances pos explicitly
	narrow := []float32{1, 2, 3, 4}     // layer 0: width 4 (== nominal kvDim)
	wide := []float32{1, 2, 3, 4, 5, 6} // layer 1: width 6 (per-layer head_dim ≠ nominal)
	for range 5 {
		c.Append(0, narrow, narrow)
		c.Append(1, wide, wide)
		// layer 2 is KV-shared: intentionally never appended (stays empty).
		c.Advance()
	}
	if c.Pos() != 5 {
		t.Fatalf("pos = %d, want 5", c.Pos())
	}
	if got := len(c.Keys(2)); got != 0 {
		t.Fatalf("KV-shared layer 2 len = %d, want 0", got)
	}

	c.TruncateTo(3) // must not panic and must use each layer's own width
	if c.Pos() != 3 {
		t.Fatalf("after TruncateTo(3): pos = %d, want 3", c.Pos())
	}
	if got := len(c.Keys(0)); got != 3*kvDim {
		t.Fatalf("narrow layer 0 len = %d, want %d", got, 3*kvDim)
	}
	if got := len(c.Keys(1)); got != 3*6 {
		t.Fatalf("wide layer 1 len = %d, want %d (per-layer width respected)", got, 3*6)
	}
	if got := len(c.Keys(2)); got != 0 {
		t.Fatalf("shared layer 2 len = %d, want 0", got)
	}

	c.TruncateTo(0)
	if c.Pos() != 0 || len(c.Keys(0)) != 0 || len(c.Keys(1)) != 0 {
		t.Fatalf("after TruncateTo(0): pos=%d len0=%d len1=%d, want 0/0/0", c.Pos(), len(c.Keys(0)), len(c.Keys(1)))
	}
}

func TestCommonPrefixLen(t *testing.T) {
	cases := []struct {
		a, b []int
		want int
	}{
		{nil, nil, 0},
		{[]int{1, 2, 3}, nil, 0},
		{[]int{1, 2, 3}, []int{1, 2, 3}, 3},
		{[]int{1, 2, 3}, []int{1, 2, 3, 4, 5}, 3},
		{[]int{1, 2, 9}, []int{1, 2, 3}, 2},
		{[]int{9}, []int{1}, 0},
	}
	for _, c := range cases {
		if got := kvmgr.CommonPrefixLen(c.a, c.b); got != c.want {
			t.Errorf("kvmgr.CommonPrefixLen(%v,%v) = %d, want %d", c.a, c.b, got, c.want)
		}
	}
}

// TestSession_reuseParity is the correctness gate for prefix reuse: a Session
// that reuses cached KV must produce bit-identical greedy output to a cold,
// full-prefill Model.Generate. Covers both the pure-extension path (continuing a
// conversation) and the divergent-suffix path (TruncateTo rollback to a shared
// prefix, then re-prefill).
func TestSession_reuseParity(t *testing.T) {
	if testing.Short() {
		t.Skip("slow: greedy decode on the naive backend")
	}
	m := loadTestModel(t)
	ctx := context.Background()
	greedy := SamplingParams{} // Temperature 0 ⇒ deterministic argmax

	prompt := []int{1, 100, 200, 300, 400}

	// --- pure extension: generate, then continue from the generated tail ---
	sess := m.NewSession(0)
	first := gen(t, func() (<-chan int, *Generation) { return sess.Generate(ctx, prompt, 6, greedy) })
	if len(first) == 0 {
		t.Fatal("first generation produced no tokens")
	}
	ext := append(slices.Clone(prompt), first...) // prompt + generated
	stream, g2 := sess.Generate(ctx, ext, 6, greedy)
	var reused []int
	for id := range stream {
		reused = append(reused, id)
	}
	if err := g2.Err(); err != nil {
		t.Fatalf("reused generation error: %v", err)
	}
	cold := gen(t, func() (<-chan int, *Generation) { return m.Generate(ctx, ext, 6, greedy) })
	if !slices.Equal(reused, cold) {
		t.Fatalf("extension reuse diverged from cold prefill:\n  reused %v\n  cold   %v", reused, cold)
	}
	// The point of a session is to skip re-prefilling what is already warm: assert the CPU/staged path (the one every plain
	// session takes) reports it, not just that output matches. Generation.PrefillReused was once set only in generateInto's
	// useGPU branch (decoder/model.go), so a plain session's reuse was real but reported 0 to every caller
	// (usage.prefill_reused_tokens in the API).
	if want := len(ext) - 1; g2.PrefillReused < want {
		t.Errorf("PrefillReused = %d, want >= %d (all but the one-token reuse floor) — "+
			"the session's own extension must report the prefix it actually skipped", g2.PrefillReused, want)
	}

	// --- divergent suffix: reuse the shared prefix, re-prefill a different tail ---
	sess2 := m.NewSession(0)
	gen(t, func() (<-chan int, *Generation) { return sess2.Generate(ctx, prompt, 4, greedy) }) // populate
	diverged := []int{1, 100, 200, 999, 888, 777}                                              // shares prompt[:3], then differs
	got := gen(t, func() (<-chan int, *Generation) { return sess2.Generate(ctx, diverged, 6, greedy) })
	want := gen(t, func() (<-chan int, *Generation) { return m.Generate(ctx, diverged, 6, greedy) })
	if !slices.Equal(got, want) {
		t.Fatalf("divergent-suffix reuse diverged from cold prefill:\n  got  %v\n  want %v", got, want)
	}
}

// TestSession_snapshotRoundTrip serializes a prefilled session, reloads it, and
// asserts (a) the token list survives and (b) the restored KV is genuinely
// correct — continuing from the reloaded session matches a cold prefill of the
// same sequence.
func TestSession_snapshotRoundTrip(t *testing.T) {
	if testing.Short() {
		t.Skip("slow: greedy decode on the naive backend")
	}
	m := loadTestModel(t)
	ctx := context.Background()
	greedy := SamplingParams{}

	prompt := []int{1, 100, 200, 300, 400}
	sess := m.NewSession(0)
	gen(t, func() (<-chan int, *Generation) { return sess.Generate(ctx, prompt, 5, greedy) })
	seq := slices.Clone(sess.Tokens())

	blob := sess.Snapshot("roundtrip")
	restored, err := m.LoadSession(blob, "roundtrip") // matching id passes the identity guard
	if err != nil {
		t.Fatalf("LoadSession: %v", err)
	}
	if !slices.Equal(restored.Tokens(), seq) {
		t.Fatalf("restored tokens differ:\n  got  %v\n  want %v", restored.Tokens(), seq)
	}

	// Continue from the restored KV (reuses the whole reloaded prefix) and from a
	// cold prefill of the identical sequence — they must agree, proving the KV
	// bytes restored faithfully.
	fromRestored := gen(t, func() (<-chan int, *Generation) { return restored.Generate(ctx, seq, 5, greedy) })
	cold := gen(t, func() (<-chan int, *Generation) { return m.Generate(ctx, seq, 5, greedy) })
	if !slices.Equal(fromRestored, cold) {
		t.Fatalf("restored-KV continuation diverged from cold:\n  restored %v\n  cold     %v", fromRestored, cold)
	}
}

// TestLoadSession_rejectsCorrupt confirms the CRC/geometry guards reject a
// tampered or foreign blob with a typed *SnapshotError rather than panicking.
func TestLoadSession_rejectsCorrupt(t *testing.T) {
	m := loadTestModel(t)
	sess := m.NewSession(0)
	// Hand-build a tiny session state (no generation needed for the guard test). pos must match
	// len(tokens) — that is the invariant M-04 added LoadSession to enforce (decoder: kv snapshot:
	// tokens: N ids for pos P), and a real Session never produces anything else: reconcile() only
	// ever sets s.tokens = seq clamped to s.cache.Pos(). The rings themselves stay unpopulated
	// (count=0), which the M17 "never-written ring" case (kvsnapshot.go) accepts independent of pos.
	sess.tokens = []int{1, 2, 3}
	sess.cache.c.PosN = len(sess.tokens) // KV rings unwritten; only the token/pos pairing matters here
	blob := sess.Snapshot("model-A")

	if _, err := m.LoadSession(blob, ""); err != nil {
		t.Fatalf("clean blob, no id check should load: %v", err)
	}
	if _, err := m.LoadSession(blob, "model-A"); err != nil {
		t.Fatalf("clean blob, matching id should load: %v", err)
	}
	_, err := m.LoadSession(blob, "model-B")
	if _, ok := errors.AsType[*SnapshotError](err); !ok {
		t.Fatalf("identity mismatch: got %v, want *SnapshotError", err)
	}
	bad := slices.Clone(blob)
	bad[len(bad)-1] ^= 0xff // corrupt the CRC word
	_, err = m.LoadSession(bad, "")
	if _, ok := errors.AsType[*SnapshotError](err); !ok {
		t.Fatalf("corrupt blob: got %v, want *SnapshotError", err)
	}
	_, err = m.LoadSession([]byte("nope"), "")
	if _, ok := errors.AsType[*SnapshotError](err); !ok {
		t.Fatalf("garbage blob: got %v, want *SnapshotError", err)
	}
}

// TestSession_recoveredPanicReconciles: a LogitProcessor that panics with a non-runtime value ends the turn with an error
// (runGen recovers it), and the session's token record must still describe what its KV holds. Before the bookkeeping was
// deferred, the panic skipped it: the session kept the previous turn's tokens over this turn's rows, and a third turn
// extending the previous one reused rows computed for other tokens.
func TestSession_recoveredPanicReconciles(t *testing.T) {
	m, _ := tinyLlamaModel(t)
	ctx := context.Background()
	greedy := SamplingParams{}

	s := m.NewSession(0)
	turn1 := []int{1, 2, 3, 4, 5, 6}
	gen(t, func() (<-chan int, *Generation) { return s.Generate(ctx, turn1, 4, greedy) })

	// Turn 2 diverges after two tokens and is longer than turn 1, so its rows cover turn 1's prefix positions.
	turn2 := []int{1, 2, 9, 10, 11, 12, 13, 14}
	steps := 0
	sp := SamplingParams{LogitProcessor: func(generated []int, logits []float32) {
		if steps++; steps == 2 {
			panic("processor failed")
		}
	}}
	ch, g := s.Generate(ctx, turn2, 4, sp)
	for range ch {
	}
	if g.Err() == nil {
		t.Fatal("the panicking processor did not end the turn with an error")
	}
	toks := s.Tokens()
	if n := s.cache.Pos(); len(toks) != n || !slices.Equal(toks[:min(len(toks), len(turn2))], turn2[:min(len(toks), len(turn2))]) {
		t.Errorf("after a recovered panic the session records %v over a KV of %d positions written for %v", toks, n, turn2)
	}

	turn3 := append(slices.Clone(turn1), 7)
	got := gen(t, func() (<-chan int, *Generation) { return s.Generate(ctx, turn3, 6, greedy) })
	fresh := m.NewSession(0)
	want := gen(t, func() (<-chan int, *Generation) { return fresh.Generate(ctx, turn3, 6, greedy) })
	if !slices.Equal(got, want) {
		t.Errorf("the turn after a recovered panic decodes %v, a fresh session %v", got, want)
	}
}

// TestGenerate_outOfRangeIDRefused: a prompt id outside the embedding table, too large or negative, ends Model.Generate and
// Session.Generate with an error before any forward, instead of an index panic that runGen re-panics and that ends the
// process. A warm session that refuses one keeps its tokens.
func TestGenerate_outOfRangeIDRefused(t *testing.T) {
	m, _ := tinyLlamaModel(t)
	ctx := context.Background()
	vocab := m.w.Embed.Rows()
	run := func(ch <-chan int, g *Generation) error {
		for range ch {
		}
		return g.Err()
	}
	s := m.NewSession(0)
	gen(t, func() (<-chan int, *Generation) { return s.Generate(ctx, []int{1, 2, 3}, 3, SamplingParams{}) })
	warm := slices.Clone(s.Tokens())
	for _, bad := range []int{vocab, -1} {
		prompt := []int{1, 2, 3, bad}
		if err := run(m.Generate(ctx, prompt, 2, SamplingParams{})); err == nil {
			t.Errorf("Model.Generate accepted id %d", bad)
		}
		if err := run(s.Generate(ctx, prompt, 2, SamplingParams{})); err == nil {
			t.Errorf("Session.Generate accepted id %d", bad)
		}
		if !slices.Equal(s.Tokens(), warm) {
			t.Errorf("a refused id %d changed the warm session's tokens to %v, want %v", bad, s.Tokens(), warm)
		}
	}
	if err := run(m.Generate(ctx, []int{0, vocab - 1}, 2, SamplingParams{})); err != nil {
		t.Errorf("the table's first and last rows were refused: %v", err)
	}
}
