package serveapp

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/engine"
)

// TestSessionLRU_sharesAPreamble is the CPU's copy through its caller, serve's session LRU
// (docs/measurements/kv2-2026-10-14.md, G3 and G4(c)): a new conversation that opens like an earlier one gets a fresh
// session holding the earlier one's shared whole blocks, and replies as it does cold; with no room, the session the LRU
// would evict, when it holds the hit, is taken in place and cut back to the hit; a busy session is never read; and
// with the model's sharing off nothing is copied.
func TestSessionLRU_sharesAPreamble(t *testing.T) {
	dir := filepath.Join("../../../testdata/llama-attnfa-tiny")
	if _, err := os.Stat(filepath.Join(dir, "model.safetensors")); err != nil {
		t.Skipf("no fixture at %s", dir)
	}
	load := func(off bool) *decoder.Model {
		m, err := decoder.Load(dir, decoder.Options{Backend: "cpu", KVShareOff: off})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { m.Close() })
		return m
	}
	m := load(false)
	vocab := m.Config().VocabSize
	// A has more history of its own than the shared preamble, so serve's own rule (pickSession) does not give B A's
	// session: B would keep less of it than it overwrites.
	prompt := func(c int) []int {
		p := make([]int, 0, 2400)
		for i := range 1100 {
			p = append(p, (i*37+11)%vocab)
		}
		for i := range 600 + 700*min(1, abs(1-c)) {
			p = append(p, (c*61+i*7+5)%vocab)
		}
		return p
	}
	gen := func(s *decoder.Session, p []int) ([]int, *decoder.Generation) {
		ch, g := s.Generate(context.Background(), p, 6, decoder.SamplingParams{})
		var ids []int
		for id := range ch {
			ids = append(ids, id)
		}
		if g.Err() != nil {
			t.Fatal(g.Err())
		}
		return ids, g
	}
	cold, _ := gen(m.NewSession(0), prompt(1))

	l := newSessionLRU(m, 2, 0, "fp")
	a := l.Acquire(prompt(0))
	gen(a, prompt(0))
	l.Checkin(a)
	b := l.Acquire(prompt(1))
	if b == a || len(b.Tokens()) != 1088 {
		t.Fatalf("room in the LRU: B got A (%v) or a session holding %d tokens, want a fresh one holding 1,088", b == a, len(b.Tokens()))
	}
	got, g := gen(b, prompt(1))
	if g.PrefillShared != 1088 || !slices.Equal(got, cold) {
		t.Errorf("B: shared %d, %v; cold %v", g.PrefillShared, got, cold)
	}
	l.Checkin(b)

	// Full, two sessions sharing the preamble (so serve's own rule gives B neither): the least recently used, A, is
	// both the session fresh would evict and a donor, so B takes it in place, cut back to the hit.
	full := newSessionLRU(m, 2, 0, "fp")
	a = full.Acquire(prompt(0))
	gen(a, prompt(0))
	full.Checkin(a)
	c := full.Acquire(prompt(2))
	gen(c, prompt(2))
	full.Checkin(c)
	b = full.Acquire(prompt(1))
	if b != a || len(b.Tokens()) != 1088 {
		t.Fatalf("a full LRU whose victim holds the hit: B got A %v (C %v), holding %d tokens, want A cut back to 1,088", b == a, b == c, len(b.Tokens()))
	}
	if got, _ := gen(b, prompt(1)); !slices.Equal(got, cold) {
		t.Errorf("B in place: %v, cold %v", got, cold)
	}
	full.Checkin(b)

	busy := newSessionLRU(m, 2, 0, "fp")
	a = busy.Acquire(prompt(0))
	gen(a, prompt(0)) // still checked out
	if b = busy.Acquire(prompt(1)); len(b.Tokens()) != 0 {
		t.Errorf("a busy donor was read: B holds %d tokens", len(b.Tokens()))
	}

	off := load(true)
	lo := newSessionLRU(off, 2, 0, "fp")
	a = lo.Acquire(prompt(0))
	gen(a, prompt(0))
	lo.Checkin(a)
	if b = lo.Acquire(prompt(1)); len(b.Tokens()) != 0 {
		t.Errorf("sharing off: B holds %d copied tokens", len(b.Tokens()))
	}
}

func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

func TestSideCall_sessionLRUPreservesMainConversation(t *testing.T) {
	dir := filepath.Join("../../../testdata/llama-attnfa-tiny")
	if _, err := os.Stat(filepath.Join(dir, "model.safetensors")); err != nil {
		t.Skipf("no fixture at %s", dir)
	}
	m, err := decoder.Load(dir, decoder.Options{Backend: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Close() })

	tk := scriptTokenizer(t)
	s := &server{cfg: config{fastAlias: true, kvSessions: 2, maxConcurrent: 1, maxQueue: 4}}
	lm := &loadedModel{
		modelIdentity: modelIdentity{name: "m", model: m, tk: tk},
		sessions:      newSessionLRU(m, 2, 0, "fp"),
		concurrent:    1,
	}
	lm.tmpl = s.cfg.tuneTemplate(mellum21Template(t))
	lm.turns.setCap(1)
	s.models = map[string]*loadedModel{"m": lm}

	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", s.handleChat)
	ts := httptest.NewServer(mux)
	t.Cleanup(ts.Close)

	postChat := func(model string, msgs []map[string]any, readOnlyHdr bool) (reply string, reused int) {
		t.Helper()
		raw, _ := json.Marshal(map[string]any{
			"model":       model,
			"messages":    msgs,
			"max_tokens":  4,
			"temperature": 0,
		})
		req, err := http.NewRequest(http.MethodPost, ts.URL+"/v1/chat/completions", bytes.NewReader(raw))
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("Content-Type", "application/json")
		if readOnlyHdr {
			req.Header.Set("X-Goinfer-KV-Read-Only", "1")
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		out, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status %d: %s", resp.StatusCode, out)
		}
		var parsed struct {
			Choices []struct {
				Message struct {
					Content string `json:"content"`
				} `json:"message"`
			} `json:"choices"`
			Usage struct {
				PrefillReused int `json:"prefill_reused_tokens"`
			} `json:"usage"`
		}
		if err := json.Unmarshal(out, &parsed); err != nil {
			t.Fatal(err)
		}
		return parsed.Choices[0].Message.Content, parsed.Usage.PrefillReused
	}

	sys := strings.Repeat("You are a coding agent working on a repository. ", 16)
	user1 := strings.Repeat("Inspect internal/runtime/kvmgr/slots.go and explain PickSlotFor. ", 8)
	msgs1 := []map[string]any{
		{"role": "system", "content": sys},
		{"role": "user", "content": user1},
	}
	reply1, _ := postChat("m", msgs1, false)

	postChat("m-fast", []map[string]any{
		{"role": "system", "content": "Name this coding session in three words."},
		{"role": "user", "content": "KV slot eviction audit"},
	}, false)
	postChat("m-fast", []map[string]any{
		{"role": "system", "content": "Summarize the last tool output."},
		{"role": "user", "content": "go test passed"},
	}, false)

	forkMsgs := []map[string]any{
		{"role": "system", "content": sys},
		{"role": "user", "content": user1},
		{"role": "assistant", "content": reply1},
		{"role": "user", "content": "Summarize our progress so far in one line."},
	}
	_, reusedFork := postChat("m", forkMsgs, true)
	if reusedFork == 0 {
		t.Fatalf("in-context read-only fork reused 0 tokens after two fast-alias side calls; active session was evicted")
	}

	msgs2 := []map[string]any{
		{"role": "system", "content": sys},
		{"role": "user", "content": user1},
		{"role": "assistant", "content": reply1},
		{"role": "user", "content": "Now check kvsnap.Store admission rules."},
	}
	_, reused2 := postChat("m", msgs2, false)
	if reused2 == 0 {
		t.Fatalf("main conversation turn 2 reused 0 tokens after side calls; active session was evicted")
	}
}

func TestSideCall_recurrentSessionLRUPreservesMainConversationAcrossFork(t *testing.T) {
	dir := filepath.Join("../../../testdata/qwen35-tiny")
	if _, err := os.Stat(filepath.Join(dir, "model.safetensors")); err != nil {
		t.Skipf("no fixture at %s", dir)
	}
	m, err := decoder.Load(dir, decoder.Options{Backend: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Close() })

	runCase := func(readOnlyFork bool) int {
		t.Helper()
		lm := &loadedModel{
			modelIdentity: modelIdentity{name: "m", model: m, tk: scriptTokenizer(t)},
			sessions:      newSessionLRU(m, 2, 0, "fp"),
		}
		eng := lm.genEngine()
		step := func(prompt []int, ro bool) ([]int, int) {
			st := eng.Start(t.Context(), engine.Request{PromptIDs: prompt, MaxTokens: 3, Scope: kvScope{ReadOnly: ro}})
			defer st.Close()
			var out []int
			for tok := range st.Tokens() {
				out = append(out, tok)
			}
			rep := st.Report()
			if rep == nil || rep.Err != nil {
				t.Fatalf("engine report: %+v", rep)
			}
			return out, reuseOf(rep).Tokens
		}

		p1 := []int{1, 2, 3, 4, 5, 6}
		r1, _ := step(p1, false)
		committed := append(slices.Clone(p1), r1...)

		forkPrompt := append(slices.Clone(committed), 10, 11, 12)
		step(forkPrompt, readOnlyFork)

		mainT2 := append(slices.Clone(committed), 20, 21, 22)
		_, reused2 := step(mainT2, false)
		return reused2
	}

	if ctrl := runCase(false); ctrl != 0 {
		t.Fatalf("VOID: non-read-only fork on recurrent 2-slot LRU reused %d on main turn 2, want 0", ctrl)
	}
	if got := runCase(true); got != 9 {
		t.Fatalf("recurrent main turn 2 after read-only fork reused %d tokens, want 9", got)
	}
}
