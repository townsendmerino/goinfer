package serveapp

import (
	"context"
	"errors"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/townsendmerino/aikit/v2/encoder"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/app/loadflags"
	"github.com/townsendmerino/goinfer/internal/runtime/modelload"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

// Decoder-as-embedder gates.
//
// These are the MECHANICAL properties — interface fit, instruction prefix, batch/sequential
// agreement, concurrency safety, honest token counting — and they run against a base Qwen3 decoder,
// which shares Qwen3-Embedding-0.6B's architecture and geometry (1024×28). The SEMANTIC gates
// (cosine > 0.9999 vs the HF sentence-transformers reference, retrieval top-k) require the
// embedding-tuned checkpoint plus a pinned golden — see TestQwen3Embedding_vectorParity below and
// scripts/pin_qwen3_embedding.py, which was removed (git history).

// The whole integration rests on this: a decoder-backed embedder must satisfy the same aikit
// interface the encoder-backed one does, so everything downstream of server.embed is unchanged.
var _ encoder.Encoder = (*decoderEmbedder)(nil)

func newTestDecoderEmbedder(t *testing.T) *decoderEmbedder {
	t.Helper()
	testgate.RequireHeavy(t)
	p := os.ExpandEnv("$HOME/models/Qwen3-0.6B-Q8_0.gguf")
	if _, err := os.Stat(p); err != nil {
		t.Skipf("no checkpoint at %s", p)
	}
	tk, err := modelload.Tokenizer(p)
	if err != nil {
		t.Fatalf("tokenizer: %v", err)
	}
	m, err := decoder.Load(p, decoder.Options{})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	return newDecoderEmbedder(m, tk, qwen3EmbedQueryPrompt, qwen3EmbedDocPrompt)
}

// TestDecoderEmbedder_queryPrefix pins the query/document asymmetry: a query is embedded with the
// Instruct preamble PREPENDED AND POOLED (include_prompt: true), a document with nothing. Getting
// this backwards (or stripping the prefix before pooling) is a silent-wrong — the vectors still look
// fine, they just land in the wrong place, which is what the retrieval gate exists to catch.
func TestDecoderEmbedder_queryPrefix(t *testing.T) {
	e := newTestDecoderEmbedder(t)
	const text = "what is the capital of France"

	docIDs, err := e.Tokenize(text, false)
	if err != nil {
		t.Fatalf("tokenize doc: %v", err)
	}
	queryIDs, err := e.Tokenize(text, true)
	if err != nil {
		t.Fatalf("tokenize query: %v", err)
	}
	if len(queryIDs) <= len(docIDs) {
		t.Fatalf("query (%d ids) must be longer than document (%d) — the Instruct prefix is not being prepended",
			len(queryIDs), len(docIDs))
	}
	// Every sequence ends with the appended EOD — that is the position last-token pooling reads,
	// and sentence-transformers appends it even though no config file mentions it.
	if e.AppendID() < 0 {
		t.Fatal("no EOD token resolved — pooling would land on the final content token")
	}
	for _, c := range []struct {
		name string
		ids  []int
	}{{"document", docIDs}, {"query", queryIDs}} {
		if got := c.ids[len(c.ids)-1]; got != e.AppendID() {
			t.Errorf("%s form ends with id %d, want the appended EOD %d", c.name, got, e.AppendID())
		}
	}
	// The document form is the bare text + EOD (Qwen3-Embedding's document prompt is "").
	bare, err := e.Tokenizer().Encode(text, false)
	if err != nil {
		t.Fatalf("encode bare: %v", err)
	}
	if len(bare)+1 != len(docIDs) {
		t.Errorf("document form is not bare text + EOD: %d ids vs %d+1", len(docIDs), len(bare))
	}
	// And the query form is exactly prefix+text + EOD.
	want, err := e.Tokenizer().Encode(qwen3EmbedQueryPrompt+text, false)
	if err != nil {
		t.Fatalf("encode prefixed: %v", err)
	}
	if len(want)+1 != len(queryIDs) {
		t.Fatalf("query form is not prefix+text + EOD: %d ids vs %d+1", len(queryIDs), len(want))
	}
	// Different prompts must produce different vectors — proof the prefix reaches the model.
	qv, err := e.Encode(text, true)
	if err != nil {
		t.Fatalf("encode query: %v", err)
	}
	dv, err := e.Encode(text, false)
	if err != nil {
		t.Fatalf("encode doc: %v", err)
	}
	if cosineF32(qv, dv) > 0.9999 {
		t.Errorf("query and document embeddings are identical (cos %.6f) — the prefix is not affecting the pooled vector",
			cosineF32(qv, dv))
	}
}

// TestDecoderEmbedder_batchMatchesSequential: EncodeBatch must be exactly N Encodes. If a stale KV
// cache leaked between inputs, later vectors in a batch would differ from their standalone values.
func TestDecoderEmbedder_batchMatchesSequential(t *testing.T) {
	e := newTestDecoderEmbedder(t)
	texts := []string{"the cat sat on the mat", "quantum chromodynamics", "Paris is in France"}
	flags := []bool{false, true, false}

	batch, err := e.EncodeBatch(texts, flags, 0)
	if err != nil {
		t.Fatalf("EncodeBatch: %v", err)
	}
	if len(batch) != len(texts) {
		t.Fatalf("got %d vectors, want %d", len(batch), len(texts))
	}
	for i, text := range texts {
		one, err := e.Encode(text, flags[i])
		if err != nil {
			t.Fatalf("Encode %d: %v", i, err)
		}
		for j := range one {
			if batch[i][j] != one[j] {
				t.Fatalf("batch[%d] differs from standalone Encode at %d (%v vs %v) — KV state leaked between batch items",
					i, j, batch[i][j], one[j])
			}
		}
	}
	// Mismatched flag length is rejected rather than silently mis-prefixing.
	if _, err := e.EncodeBatch(texts, []bool{true}, 0); err == nil {
		t.Error("EncodeBatch must reject a isQueries length mismatch")
	}
}

// The embedBatchCounter capability (audit R-07) is what lets the /v1/embeddings handler skip a
// second, count-only tokenize pass over every input — it must actually be satisfied, or the
// handler silently falls back to the two-pass path and the fix does nothing.
var _ embedBatchCounter = (*decoderEmbedder)(nil)

// TestDecoderEmbedder_encodeBatchCountedMatchesSeparateCalls pins EncodeBatchCounted (audit R-07)
// against the two calls it replaces: its vectors must be bit-identical to EncodeBatch's (same
// tokenize, same forward — nothing about the actual encoding changes), and its counts must equal
// CountTokens's per-input counts (same ids, just not thrown away and re-derived from scratch).
func TestDecoderEmbedder_encodeBatchCountedMatchesSeparateCalls(t *testing.T) {
	e := newTestDecoderEmbedder(t)
	texts := []string{"the cat sat on the mat", "quantum chromodynamics", "Paris is in France"}
	flags := []bool{false, true, false}

	vecs, counts, err := e.EncodeBatchCounted(texts, flags, 0)
	if err != nil {
		t.Fatalf("EncodeBatchCounted: %v", err)
	}
	if len(vecs) != len(texts) || len(counts) != len(texts) {
		t.Fatalf("got %d vecs, %d counts, want %d of each", len(vecs), len(counts), len(texts))
	}

	batch, err := e.EncodeBatch(texts, flags, 0)
	if err != nil {
		t.Fatalf("EncodeBatch: %v", err)
	}
	for i := range texts {
		for j := range vecs[i] {
			if vecs[i][j] != batch[i][j] {
				t.Fatalf("EncodeBatchCounted vecs[%d] differs from EncodeBatch at %d (%v vs %v)",
					i, j, vecs[i][j], batch[i][j])
			}
		}
		want := e.CountTokens(texts[i], flags[i])
		if counts[i] != want {
			t.Errorf("EncodeBatchCounted counts[%d] = %d, want %d (CountTokens on the same input)",
				i, counts[i], want)
		}
		if counts[i] <= 0 {
			t.Errorf("counts[%d] = %d, want > 0", i, counts[i])
		}
	}

	// Mismatched flag length is rejected rather than silently mis-prefixing (same contract as
	// EncodeBatch).
	if _, _, err := e.EncodeBatchCounted(texts, []bool{true}, 0); err == nil {
		t.Error("EncodeBatchCounted must reject a isQueries length mismatch")
	}
}

// TestDecoderEmbedder_concurrentEncode is trap 1: /v1/embeddings runs WITHOUT the server mutex
// because an aikit encoder is goroutine-safe for concurrent Encode. A decoder is not — one KV cache,
// one scratch. This must be safe under -race AND must still return the correct vector; interleaved
// decoding would corrupt state and yield plausible-but-wrong results.
func TestDecoderEmbedder_concurrentEncode(t *testing.T) {
	e := newTestDecoderEmbedder(t)
	const text = "concurrent access must not corrupt the shared decoder"
	want, err := e.Encode(text, false)
	if err != nil {
		t.Fatalf("baseline Encode: %v", err)
	}

	const workers = 8
	var wg sync.WaitGroup
	errs := make([]error, workers)
	got := make([][]float32, workers)
	for i := range workers {
		wg.Go(func() {
			got[i], errs[i] = e.Encode(text, false)
		})
	}
	wg.Wait()
	for i := range workers {
		if errs[i] != nil {
			t.Fatalf("worker %d: %v", i, errs[i])
		}
		for j := range want {
			if got[i][j] != want[j] {
				t.Fatalf("worker %d diverged from the serial baseline at %d (%v vs %v) — concurrent Encode corrupted the shared decoder",
					i, j, got[i][j], want[j])
			}
		}
	}
}

// TestDecoderEmbedder_usageTokens is trap 2: countEmbedTokens reads s.embedTok (an aikit
// embed.Tokenizer), which is nil for a decoder-backed embedder — so usage.prompt_tokens silently
// reported 0 on every response. The embedTokenCounter seam must make it real, and must count the
// instruction prefix a query actually pays for.
func TestDecoderEmbedder_usageTokens(t *testing.T) {
	e := newTestDecoderEmbedder(t)
	s := &server{embedService: embedService{embed: e, embedDim: e.HiddenDim(), embedID: "qwen3-embed"}}

	got := s.countEmbedTokens([]string{"hello world"}, false)
	if got <= 0 {
		t.Fatalf("prompt_tokens = %d for a decoder-backed embedder — the count is silently zero", got)
	}
	// Two inputs cost more than one.
	two := s.countEmbedTokens([]string{"hello world", "hello world"}, false)
	if two != 2*got {
		t.Errorf("two identical inputs counted %d, want %d", two, 2*got)
	}
	// A query pays for the Instruct prefix.
	q := s.countEmbedTokens([]string{"hello world"}, true)
	if q <= got {
		t.Errorf("query count %d must exceed document count %d (the prefix is tokenized too)", q, got)
	}
}

// TestDecoderEmbedder_emptyInput: an input that tokenizes to nothing has no position to pool. It
// must error rather than return a zero vector that would look like a legitimate embedding.
func TestDecoderEmbedder_emptyInput(t *testing.T) {
	e := newTestDecoderEmbedder(t)
	if _, err := e.Encode("", false); err == nil {
		t.Error("empty document input must error, not yield a zero vector")
	}
}

// TestLoadDecoderEmbedder_requestedBackendReachesTheLoad: loadDecoderEmbedder must pass -backend through to
// the embedder's own decoder.Load, or the resident HiddenLast path (decoder/embed.go) is unreachable and every
// /v1/embeddings call silently takes the CPU sequential path. Audit M-17 (docs/audit-2026-09-10.md).
//
// It asserts decoder.Model.RequestedBackend(), not ResidentActive(): this binary (no -tags gpu, no submodule
// build; the real backends live in submodule entrypoints) cannot activate any GPU backend, since
// decoder.NewBackend falls back to CPU for every non-cpu name, but RequestedBackend() records what
// Options.Backend was at load time regardless.
func TestLoadDecoderEmbedder_requestedBackendReachesTheLoad(t *testing.T) {
	testgate.RequireHeavy(t)
	p := os.ExpandEnv("$HOME/models/Qwen3-0.6B-Q8_0.gguf")
	if _, err := os.Stat(p); err != nil {
		t.Skipf("no checkpoint at %s", p)
	}
	s := &server{}
	if err := s.loadDecoderEmbedder(config{embedPath: p, load: loadflags.Flags{Backend: "metal"}}); err != nil {
		t.Fatalf("loadDecoderEmbedder: %v", err)
	}
	de, ok := s.embed.(*decoderEmbedder)
	if !ok {
		t.Fatalf("s.embed is %T, want *decoderEmbedder", s.embed)
	}
	defer de.Model().Close()
	if got := de.Model().RequestedBackend(); got != "metal" {
		t.Errorf("RequestedBackend() = %q, want %q — loadDecoderEmbedder is not passing -backend "+
			"through to decoder.Load (M-17: Options{} was left zero-valued)", got, "metal")
	}
}

// TestLoadDecoderEmbedder_noBackendConfiguredStaysCPU: an unset -backend must still normalize to "cpu"
// (decoder.NewBackend's "" → cpu rule), not request some other backend by accident.
func TestLoadDecoderEmbedder_noBackendConfiguredStaysCPU(t *testing.T) {
	testgate.RequireHeavy(t)
	p := os.ExpandEnv("$HOME/models/Qwen3-0.6B-Q8_0.gguf")
	if _, err := os.Stat(p); err != nil {
		t.Skipf("no checkpoint at %s", p)
	}
	s := &server{}
	if err := s.loadDecoderEmbedder(config{embedPath: p}); err != nil {
		t.Fatalf("loadDecoderEmbedder: %v", err)
	}
	de := s.embed.(*decoderEmbedder)
	defer de.Model().Close()
	if got := de.Model().RequestedBackend(); got != "cpu" {
		t.Errorf("RequestedBackend() = %q, want %q with no -backend configured", got, "cpu")
	}
}

// TestLoadDecoderEmbedder_embedQuantQ8MapsToInt8: -embed-quant's vocabulary ("f32"|"q8") is not
// decoder.Options.Quant's (""|"int8"|"int8int8"|"int4"). Passing "q8" straight through would be rejected by
// decoder.Load's parseQuant as unknown, a hard load failure, so loadDecoderEmbedder must translate "q8" to
// "int8". Audit M-17.
func TestLoadDecoderEmbedder_embedQuantQ8MapsToInt8(t *testing.T) {
	testgate.RequireHeavy(t)
	p := os.ExpandEnv("$HOME/models/Qwen3-0.6B-Q8_0.gguf")
	if _, err := os.Stat(p); err != nil {
		t.Skipf("no checkpoint at %s", p)
	}
	s := &server{}
	if err := s.loadDecoderEmbedder(config{embedPath: p, embedQuant: "q8"}); err != nil {
		t.Fatalf("loadDecoderEmbedder with -embed-quant q8: %v", err)
	}
	de := s.embed.(*decoderEmbedder)
	defer de.Model().Close()
	if got := de.Model().Quant(); got != "int8" {
		t.Errorf("Quant() = %q, want %q — -embed-quant q8 must map to decoder.Options.Quant's "+
			"own \"int8\" (weight-only), not pass through literally", got, "int8")
	}
}

func cosineF32(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

// The wiring itself: the embedder's bound is the model's context window, not 0. The arithmetic test in limits_test.go passes for any non-zero
// bound, so this is what pins the source of it.
func TestDecoderEmbedder_boundComesFromTheModelNotZero(t *testing.T) {
	p := tinyChatCheckpoint(t)
	tk, err := modelload.Tokenizer(p)
	if err != nil {
		t.Fatalf("tokenizer: %v", err)
	}
	m, err := decoder.Load(p, decoder.Options{Backend: "cpu", Quant: "int8int8"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	want := m.Config().MaxPositions
	if want <= 0 {
		t.Fatalf("the fixture's MaxPositions is %d: this test proves nothing", want)
	}
	if got := newDecoderEmbedder(m, tk, "", "").MaxTokens(); got != want {
		t.Errorf("maxTokens %d, want the model's max_position_embeddings %d: 0 leaves only the request's byte cap between a request "+
			"and about 500k positions of sequential forward under the embed mutex (audit-2026-09-02 C-07), and Architecture.MaxPositions "+
			"is the GPT-2 learned-position table, 0 for every RoPE family", got, want)
	}
}

func TestDecoderEmbedder_closedReturnsErrClosed(t *testing.T) {
	de := &decoderEmbedder{}
	if _, err := de.Encode("hello", false); !errors.Is(err, decoder.ErrClosed) {
		t.Fatalf("closed decoderEmbedder.Encode err = %v, want decoder.ErrClosed", err)
	}
}

// tinyDecoderEmbedder is a decoder-backed embedder over the committed tiny llama fixture, cheap enough for the day loop.
func tinyDecoderEmbedder(t *testing.T) *decoderEmbedder {
	t.Helper()
	p := tinyChatCheckpoint(t)
	tk, err := modelload.Tokenizer(p)
	if err != nil {
		t.Fatalf("tokenizer: %v", err)
	}
	m, err := decoder.Load(p, decoder.Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	e := newDecoderEmbedder(m, tk, "", "")
	t.Cleanup(func() { e.Close() })
	return e
}

// TestHandleEmbeddings_cancelledRequestRunsNoForward: /v1/embeddings hands the request's context to the decoder-backed
// embedder, so a request whose client is gone returns without embedding and without writing a reply.
func TestHandleEmbeddings_cancelledRequestRunsNoForward(t *testing.T) {
	e := tinyDecoderEmbedder(t)
	s := &server{embedService: embedService{embed: e, embedID: "tiny", embedDim: e.HiddenDim()}}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	req := httptest.NewRequest(http.MethodPost, "/v1/embeddings", strings.NewReader(`{"model":"tiny","input":["hello world","again"]}`)).WithContext(ctx)
	rec := httptest.NewRecorder()
	s.handleEmbeddings(rec, req)
	if strings.Contains(rec.Body.String(), `"embedding"`) {
		t.Fatalf("a cancelled request was embedded anyway (status %d, %d-byte body): the forward ignored the request context", rec.Code, rec.Body.Len())
	}
}

// doneProbeCtx is a context that closes reached the first time its Done channel is asked for.
type doneProbeCtx struct {
	context.Context
	once    sync.Once
	reached chan struct{}
}

func (c *doneProbeCtx) Done() <-chan struct{} {
	c.once.Do(func() { close(c.reached) })
	return c.Context.Done()
}

// TestDecoderEmbedder_cancelledWaiterStopsWaiting: a call whose context ends while another call holds the embedder
// returns the context's error at once instead of queueing behind the holder. The context is cancelled only once the waiter
// has asked for its Done channel, which nothing before acquire's wait does, so the waiter has passed acquire's ctx.Err()
// check with a live context and can only leave through the wait itself.
func TestDecoderEmbedder_cancelledWaiterStopsWaiting(t *testing.T) {
	e := tinyDecoderEmbedder(t)
	if err := e.Acquire(context.Background()); err != nil { // stands in for a long call in flight
		t.Fatal(err)
	}
	inner, cancel := context.WithCancel(context.Background())
	ctx := &doneProbeCtx{Context: inner, reached: make(chan struct{})}
	done := make(chan error, 1)
	go func() {
		_, _, err := e.EncodeBatchCountedContext(ctx, []string{"hello"}, []bool{false}, 0)
		done <- err
	}()
	select {
	case <-ctx.reached:
	case err := <-done:
		t.Fatalf("the waiter returned %v before waiting on the held slot", err)
	case <-time.After(5 * time.Second):
		t.Fatal("the waiter never reached acquire's wait")
	}
	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Errorf("cancelled waiter returned %v, want context.Canceled", err)
		}
	case <-time.After(5 * time.Second):
		e.Release()
		<-done
		t.Fatal("a cancelled waiter stayed queued behind the call holding the embedder")
	}
	e.Release()
	if _, _, err := e.EncodeBatchCountedContext(context.Background(), []string{"hello"}, []bool{false}, 0); err != nil {
		t.Fatalf("the slot was not usable after the cancelled waiter left: %v", err)
	}
}
