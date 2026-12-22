package serveapp

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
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

// withConfig copies checkpoint dir with its config.json's keys replaced by set.
func withConfig(t *testing.T, dir string, set map[string]any) string {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	for k, v := range set {
		cfg[k] = v
	}
	if raw, err = json.Marshal(cfg); err != nil {
		t.Fatal(err)
	}
	weights, err := os.ReadFile(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	out := t.TempDir()
	for name, b := range map[string][]byte{"config.json": raw, "model.safetensors": weights} {
		if err := os.WriteFile(filepath.Join(out, name), b, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	return out
}

// windowFixtures are the tiny windowed models the reuse tests run; Phi-3's gets Phi-3-mini-4k's kind of window.
func windowFixtures(t *testing.T) map[string]string {
	const root = "../../../testdata"
	long := map[string]any{"max_position_embeddings": 4096}
	return map[string]string{
		"gpt-oss": "../../../decoder/testdata/gptoss_tiny.gguf",
		"gemma2":  withConfig(t, filepath.Join(root, "gemma2-hd-tiny"), long),
		"phi3":    withConfig(t, filepath.Join(root, "phi3-tiny"), map[string]any{"sliding_window": 16}),
		"mistral": filepath.Join(root, "mistral-tiny-window"),
		"flint":   filepath.Join(root, "flint-tiny"),
	}
}

// TestWindow_secondTurnReusesPastTheWindow: through serve's session LRU on the CPU, at each KV precision, a conversation past its
// sliding window whose next turn does not repeat the reply it was given resumes at the end of its last prompt, whatever the
// reply's length, and replies to the bit of every step's log-probabilities as a cold read of the same prompt does. A resend of the
// same prompt, and one that parts at the scope's Keep, resume too.
func TestWindow_secondTurnReusesPastTheWindow(t *testing.T) {
	sp := decoder.SamplingParams{Logprobs: true, TopLogprobs: 4, LogitProcessor: func(_ []int, logits []float32) {
		for id := range 4 { // the fixtures' special tokens: no reply ends early
			logits[id] = -1e9
		}
	}}
	type reply struct {
		ids    []int
		bits   []uint64
		reused int
	}
	for name, path := range windowFixtures(t) {
		for _, kv := range []string{"f32", "f16", "i8"} {
			t.Run(name+"/"+kv, func(t *testing.T) {
				m, err := decoder.Load(path, decoder.Options{Backend: "cpu", KVQuant: kv, DirectLoad: true})
				if err != nil && name == "gpt-oss" && kv != "f32" {
					t.Skip("gpt-oss keeps an f32 CPU cache: ", err)
				}
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { m.Close() })
				w, vocab := m.BackendView().SlidingWindow(), m.Config().VocabSize
				if w < 2 || m.SessionRewind().Window != w {
					t.Fatalf("window %d, SessionRewind %+v: the fixture has no ring to test", w, m.SessionRewind())
				}
				toks := func(n, seed int) []int {
					out := make([]int, n)
					for i := range out {
						out[i] = 4 + (i*37+seed*61+i*i*seed)%(vocab-4)
					}
					return out
				}
				run := func(l *sessionLRU, p []int, n int, sc kvScope) reply {
					s := l.Acquire(p)
					defer l.Checkin(s)
					ch, g := s.Generate(decoder.WithKVScope(context.Background(), sc), p, n, sp)
					var r reply
					for id := range ch {
						r.ids = append(r.ids, id)
					}
					if g.Err() != nil {
						t.Fatal(g.Err())
					}
					for _, in := range g.Logprobs {
						r.bits = append(r.bits, math.Float64bits(in.Logprob))
						for _, tl := range in.Top {
							r.bits = append(r.bits, math.Float64bits(tl.Logprob))
						}
					}
					r.reused = g.PrefillReused
					return r
				}
				for _, replyLen := range []int{3, w - 1, w + 5, 3*w + 1} {
					for _, promptLen := range []int{w - 1, w + 1, 4*w + 3} {
						l := newSessionLRU(m, 1, 0, "fp")
						check := func(turn string, p []int, n int, sc kvScope, least, most int) {
							t.Helper()
							got, cold := run(l, p, n, sc), run(newSessionLRU(m, 1, 0, "fp"), p, n, kvScope{})
							if got.reused < least || got.reused > most {
								t.Errorf("prompt %d, reply %d, %s: reused %d of %d rows, want %d to %d", promptLen, replyLen, turn, got.reused, len(p), least, most)
							}
							if !slices.Equal(got.ids, cold.ids) || !slices.Equal(got.bits, cold.bits) {
								t.Errorf("prompt %d, reply %d, %s: the reply is not the cold read's\n got %v\ncold %v", promptLen, replyLen, turn, got.ids, cold.ids)
							}
						}
						p1 := toks(promptLen, 1)
						r1 := run(l, p1, replyLen, kvScope{})
						if len(r1.ids) != replyLen {
							t.Fatalf("the reply stopped at %d of %d tokens", len(r1.ids), replyLen)
						}
						// The reply comes back rewritten from its first token on.
						p2 := append(slices.Clone(p1), (r1.ids[0]+1)%vocab)
						p2 = append(p2, toks(w+2, 2)...)
						keep := len(p2) - 4
						// The row kept is the prompt's last; a reply shorter than the window leaves the one after it too.
						check("a rewritten reply", p2, replyLen, kvScope{Keep: keep}, promptLen-1, promptLen)
						// The last turn again with its last tokens changed: it parts at Keep.
						p3 := append(slices.Clone(p2[:keep]), toks(9, 5)...)
						if p3[keep] == p2[keep] {
							p3[keep] = 4 + (p3[keep]-3)%(vocab-4)
						}
						check("parting at Keep", p3, replyLen, kvScope{}, keep, keep)
						check("a resend", p3, 4, kvScope{}, len(p3)-1, len(p3)-1)
					}
				}
			})
		}
	}
}

// TestWindow_chatTurnReusesPastTheWindow posts a two-turn chat whose template drops the first reply's reasoning, then the
// second turn again with a line added, to a windowed model: both reuse the earlier prompt, and the replies are a fresh
// server's.
func TestWindow_chatTurnReusesPastTheWindow(t *testing.T) {
	m, err := decoder.Load(windowFixtures(t)["gemma2"], decoder.Options{Backend: "cpu", DirectLoad: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	serve := func() (string, *loadedModel) {
		s := &server{}
		lm := &loadedModel{
			modelIdentity:    modelIdentity{name: "m", fp: "fp", model: m, tk: spelledSpecialTokenizer(t)},
			modelConcurrency: modelConcurrency{sessions: newSessionLRU(m, 2, 0, "fp")},
		}
		lm.tmpl = s.cfg.tuneTemplate(thinkModeTemplate(t, "qwen3-4b"))
		s.models = map[string]*loadedModel{"m": lm}
		mux := http.NewServeMux()
		mux.HandleFunc("POST /v1/chat/completions", s.handleChat)
		ts := httptest.NewServer(mux)
		t.Cleanup(ts.Close)
		return ts.URL + "/v1/chat/completions", lm
	}
	type usage struct {
		Prompt int `json:"prompt_tokens"`
		Reused int `json:"prefill_reused_tokens"`
	}
	ask := func(url string, msgs []map[string]any) (string, usage) {
		t.Helper()
		code, body := postRaw(t, url, map[string]any{"model": "m", "messages": msgs, "max_tokens": 40, "temperature": 0})
		if code != http.StatusOK {
			t.Fatalf("status %d: %s", code, body)
		}
		raw := []byte(body)
		var r struct {
			Choices []struct {
				Message json.RawMessage `json:"message"`
			} `json:"choices"`
			Usage usage `json:"usage"`
		}
		if err := json.Unmarshal(raw, &r); err != nil || len(r.Choices) != 1 {
			t.Fatalf("%v: %s", err, raw)
		}
		return string(r.Choices[0].Message), r.Usage
	}
	user := func(s string) map[string]any { return map[string]any{"role": "user", "content": s} }
	url, lm := serve()
	msgs := []map[string]any{user("Which tide is it at the pier this morning?")}
	_, first := ask(url, msgs)
	if w := m.BackendView().SlidingWindow(); first.Prompt <= w {
		t.Fatalf("the first prompt's %d tokens do not pass the %d-token window", first.Prompt, w)
	}
	msgs = append(msgs, map[string]any{"role": "assistant", "content": "High."}, user("And tonight?"))
	coldURL, _ := serve()
	second, u2 := ask(url, msgs)
	want, _ := ask(coldURL, msgs)
	if u2.Reused < first.Prompt-16 || u2.Reused > first.Prompt {
		t.Errorf("turn 2 reused %d of %d tokens; turn 1's prompt is %d", u2.Reused, u2.Prompt, first.Prompt)
	}
	if second != want {
		t.Errorf("turn 2 replied %s, cold %s", second, want)
	}
	msgs[2] = user("And tonight?\nIn one word.")
	coldURL, _ = serve()
	third, u3 := ask(url, msgs)
	want, _ = ask(coldURL, msgs)
	if u3.Reused < u2.Prompt-40 || u3.Reused <= first.Prompt {
		t.Errorf("the turn with a line added reused %d of %d tokens; the prompt before it is %d", u3.Reused, u3.Prompt, u2.Prompt)
	}
	if third != want {
		t.Errorf("the turn with a line added replied %s, cold %s", third, want)
	}
	if line := bannerLine(modelBanner(lm, config{kvSessions: 2}), "session reuse:"); line == "" {
		t.Error("no session reuse line")
	} else {
		t.Log(line)
	}
}

// TestWindow_keptRowsNeverRefuseARequest: the LRU frees every idle session's kept rows, and not a running one's; a request refused
// for memory frees them and is asked again.
func TestWindow_keptRowsNeverRefuseARequest(t *testing.T) {
	m, err := decoder.Load("../../../testdata/mistral-tiny-window", decoder.Options{Backend: "cpu", DirectLoad: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	lm := &loadedModel{modelIdentity: modelIdentity{name: "m", model: m}, modelConcurrency: modelConcurrency{sessions: newSessionLRU(m, 2, 0, "fp")}}
	turn := func(first int) *decoder.Session {
		p := make([]int, 64)
		for i := range p {
			p[i] = first + i%9
		}
		s := lm.sessions.Acquire(p)
		ch, g := s.Generate(context.Background(), p, 4, decoder.SamplingParams{})
		for range ch {
		}
		if g.Err() != nil {
			t.Fatal(g.Err())
		}
		return s
	}
	a, b := turn(10), turn(40)
	lm.sessions.Checkin(a) // b still runs
	if a == b {
		t.Fatal("both turns ran on one session")
	}
	if _, err := lm.prepare(sampling{MaxTokens: new(4)}, []int{5, 6, 7}, false); err != nil {
		t.Fatal(err)
	}
	if !lm.dropRewinds() {
		t.Fatal("an admitted request dropped the idle session's rows, or it kept none")
	}
	if lm.dropRewinds() {
		t.Error("a second drop found rows: the running session's, or ones the first left")
	}
	if b.DropRewind() == 0 {
		t.Error("the running session's rows were dropped")
	}
	lm.sessions.Checkin(b)
}

func TestG7_SessionLRU_AcquireNoEvict_RealModel(t *testing.T) {
	dir := filepath.Join("../../../testdata/llama-attnfa-tiny")
	if _, err := os.Stat(filepath.Join(dir, "model.safetensors")); err != nil {
		t.Skipf("no fixture at %s", dir)
	}
	m, err := decoder.Load(dir, decoder.Options{Backend: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Close() })

	runGen := func(s *decoder.Session, prompt []int, maxTok int) ([]int, *decoder.Generation) {
		t.Helper()
		ch, g := s.Generate(context.Background(), prompt, maxTok, decoder.SamplingParams{})
		var out []int
		for id := range ch {
			out = append(out, id)
		}
		if g.Err() != nil {
			t.Fatalf("Generate: %v", g.Err())
		}
		return out, g
	}

	// size=0 returns throwaway session without declining.
	l0 := newSessionLRU(m, 0, 0, "fp")
	if s0, err := l0.AcquireNoEvict([]int{1, 2, 3}); err != nil || s0 == nil {
		t.Fatalf("size=0 AcquireNoEvict = (%v, %v), want throwaway session", s0, err)
	} else {
		l0.Checkin(s0)
	}

	// size=1: empty -> NoEvict allowed (ephemeral) -> 2nd NoEvict reuses -> main takes slot -> NoEvict declined ->
	// main Turn 2 gets 100% reuse -> non-NoEvict subagent succeeds (no deadlock).
	l1 := newSessionLRU(m, 1, 0, "fp")
	sE1, err := l1.AcquireNoEvict([]int{1, 2, 3, 4})
	if err != nil || sE1 == nil {
		t.Fatalf("empty 1-slot AcquireNoEvict = (%v, %v)", sE1, err)
	}
	runGen(sE1, []int{1, 2, 3, 4}, 2)
	l1.Checkin(sE1)
	if !l1.Ephemeral(sE1) {
		t.Fatal("AcquireNoEvict session not marked ephemeral")
	}
	sE2, err := l1.AcquireNoEvict([]int{5, 6, 7, 8})
	if err != nil || sE2 != sE1 {
		t.Fatalf("2nd AcquireNoEvict on ephemeral 1-slot = (%v, %v), want reuse", sE2, err)
	}
	runGen(sE2, []int{5, 6, 7, 8}, 2)
	l1.Checkin(sE2)

	mainP := []int{10, 11, 12, 13, 14, 15, 16, 17}
	sMain := l1.Acquire(mainP)
	mainOut, _ := runGen(sMain, mainP, 3)
	l1.Checkin(sMain)
	origTokens := slices.Clone(sMain.Tokens())

	if sDecl, err := l1.AcquireNoEvict([]int{20, 21, 22, 23}); !errors.Is(err, decoder.ErrKVNoEvictDeclined) || sDecl != nil {
		t.Fatalf("1-slot with main session: AcquireNoEvict = (%v, %v), want ErrKVNoEvictDeclined", sDecl, err)
	}
	if !slices.Equal(sMain.Tokens(), origTokens) {
		t.Fatalf("main tokens mutated after declined AcquireNoEvict")
	}

	mainT2 := append(append(slices.Clone(mainP), mainOut...), 18, 19)
	sMain2 := l1.Acquire(mainT2)
	_, g2 := runGen(sMain2, mainT2, 2)
	l1.Checkin(sMain2)
	if g2.PrefillReused != len(mainP)+len(mainOut) {
		t.Fatalf("main turn 2 reused %d, want %d", g2.PrefillReused, len(mainP)+len(mainOut))
	}

	sub := l1.Acquire([]int{40, 41, 42, 43})
	runGen(sub, []int{40, 41, 42, 43}, 2)
	l1.Checkin(sub)

	// size=2: 1 main + 1 free -> NoEvict takes spare slot -> 2nd NoEvict reuses ephemeral -> 2 mains -> NoEvict declined.
	l2 := newSessionLRU(m, 2, 0, "fp")
	sA := l2.Acquire([]int{10, 11, 12, 13, 14, 15})
	runGen(sA, []int{10, 11, 12, 13, 14, 15}, 2)
	l2.Checkin(sA)
	tokA := slices.Clone(sA.Tokens())

	e1, err := l2.AcquireNoEvict([]int{50, 51, 52})
	if err != nil || e1 == nil || e1 == sA {
		t.Fatalf("2-slot spare AcquireNoEvict = (%v, %v)", e1, err)
	}
	runGen(e1, []int{50, 51, 52}, 2)
	l2.Checkin(e1)
	e2, err := l2.AcquireNoEvict([]int{60, 61, 62})
	if err != nil || e2 != e1 {
		t.Fatalf("2-slot 2nd AcquireNoEvict = (%v, %v), want reuse of ephemeral", e2, err)
	}
	runGen(e2, []int{60, 61, 62}, 2)
	l2.Checkin(e2)

	sB := l2.Acquire([]int{70, 71, 72, 73, 74, 75})
	runGen(sB, []int{70, 71, 72, 73, 74, 75}, 2)
	l2.Checkin(sB)
	tokB := slices.Clone(sB.Tokens())

	if sDecl, err := l2.AcquireNoEvict([]int{80, 81, 82}); !errors.Is(err, decoder.ErrKVNoEvictDeclined) || sDecl != nil {
		t.Fatalf("2-slot with 2 mains: AcquireNoEvict = (%v, %v), want ErrKVNoEvictDeclined", sDecl, err)
	}
	if !slices.Equal(sA.Tokens(), tokA) || !slices.Equal(sB.Tokens(), tokB) {
		t.Fatal("main sessions mutated after declined AcquireNoEvict on 2-slot LRU")
	}
}

// TestG7_KVNoEvict_EndToEnd verifies the full G7 wire contract across /v1/messages (529), /v1/chat/completions (503),
// /v1/completions (503), and /v1/responses (503), both streaming and non-streaming (and tool-bearing), confirming
// Session A's Turn 2 cache reuse stays 100% intact across short (<2K) and long (~3K) NoEvict side jobs.
func TestG7_KVNoEvict_EndToEnd(t *testing.T) {
	dir := filepath.Join("../../../testdata/llama-attnfa-tiny")
	if _, err := os.Stat(filepath.Join(dir, "model.safetensors")); err != nil {
		t.Skipf("no fixture at %s", dir)
	}
	m, err := decoder.Load(dir, decoder.Options{Backend: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Close() })

	newServer := func(kvSlots int) *httptest.Server {
		t.Helper()
		tk := scriptTokenizer(t)
		s := &server{cfg: config{fastAlias: true, kvSessions: kvSlots, maxConcurrent: 1, maxQueue: 4}}
		lm := &loadedModel{
			modelIdentity:    modelIdentity{name: "m", model: m, tk: tk},
			modelConcurrency: modelConcurrency{sessions: newSessionLRU(m, kvSlots, 0, "fp"), concurrent: 1},
		}
		lm.tmpl = s.cfg.tuneTemplate(mellum21Template(t))
		lm.turns.setCap(1)
		s.models = map[string]*loadedModel{"m": lm}
		mux := http.NewServeMux()
		mux.HandleFunc("POST /v1/messages", s.handleMessages)
		mux.HandleFunc("POST /v1/chat/completions", s.handleChat)
		mux.HandleFunc("POST /v1/completions", s.handleCompletions)
		mux.HandleFunc("POST /v1/responses", s.handleResponses)
		ts := httptest.NewServer(mux)
		t.Cleanup(ts.Close)
		return ts
	}

	doReq := func(ts *httptest.Server, path string, body map[string]any, hdr map[string]string) (*http.Response, []byte) {
		t.Helper()
		raw, _ := json.Marshal(body)
		req, err := http.NewRequest(http.MethodPost, ts.URL+path, bytes.NewReader(raw))
		if err != nil {
			t.Fatal(err)
		}
		req.Header.Set("Content-Type", "application/json")
		for k, v := range hdr {
			req.Header.Set(k, v)
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatal(err)
		}
		out, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		return resp, out
	}

	assertAnthropic529 := func(t *testing.T, resp *http.Response, out []byte) {
		t.Helper()
		if resp.StatusCode != 529 {
			t.Fatalf("status = %d, want 529; headers=%v body=%s", resp.StatusCode, resp.Header, out)
		}
		if got := resp.Header.Get("Retry-After"); got != "1" {
			t.Errorf("Retry-After = %q, want 1", got)
		}
		if got := resp.Header.Get("X-Goinfer-KV-Declined"); got != "no_evict_room" {
			t.Errorf("X-Goinfer-KV-Declined = %q, want no_evict_room", got)
		}
		if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "application/json") {
			t.Errorf("Content-Type = %q, want application/json", ct)
		}
		var parsed struct {
			Type  string `json:"type"`
			Error struct {
				Type    string `json:"type"`
				Message string `json:"message"`
			} `json:"error"`
		}
		if err := json.Unmarshal(out, &parsed); err != nil {
			t.Fatalf("unmarshal 529 JSON: %v: %s", err, out)
		}
		if parsed.Type != "error" || parsed.Error.Type != "overloaded_error" || parsed.Error.Message == "" {
			t.Fatalf("unexpected Anthropic 529 payload: %s", out)
		}
	}

	assertOpenAI503 := func(t *testing.T, resp *http.Response, out []byte) {
		t.Helper()
		if resp.StatusCode != http.StatusServiceUnavailable {
			t.Fatalf("status = %d, want 503; headers=%v body=%s", resp.StatusCode, resp.Header, out)
		}
		if got := resp.Header.Get("Retry-After"); got != "1" {
			t.Errorf("Retry-After = %q, want 1", got)
		}
		if got := resp.Header.Get("X-Goinfer-KV-Declined"); got != "no_evict_room" {
			t.Errorf("X-Goinfer-KV-Declined = %q, want no_evict_room", got)
		}
		if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "application/json") {
			t.Errorf("Content-Type = %q, want application/json", ct)
		}
		var parsed struct {
			Error struct {
				Type    string `json:"type"`
				Code    string `json:"code"`
				Message string `json:"message"`
			} `json:"error"`
		}
		if err := json.Unmarshal(out, &parsed); err != nil {
			t.Fatalf("unmarshal 503 JSON: %v: %s", err, out)
		}
		if parsed.Error.Type != "server_error" || parsed.Error.Code != "kv_cache_busy" || parsed.Error.Message == "" {
			t.Fatalf("unexpected OpenAI 503 payload: %s", out)
		}
	}

	t.Run("1-slot Anthropic and OpenAI streaming and non-streaming protect Turn 2 cache reuse", func(t *testing.T) {
		ts := newServer(1)
		sysA := strings.Repeat("You are session A working on a Go inference engine. ", 24)
		userA1 := strings.Repeat("Analyze internal/runtime/residency/reuse.go carefully. ", 12)

		resp1, out1 := doReq(ts, "/v1/messages", map[string]any{
			"model":       "m",
			"max_tokens":  4,
			"temperature": 0,
			"system":      sysA,
			"messages":    []any{map[string]any{"role": "user", "content": userA1}},
		}, nil)
		if resp1.StatusCode != http.StatusOK {
			t.Fatalf("Turn 1 status %d: %s", resp1.StatusCode, out1)
		}
		var msg1 struct {
			Content []struct {
				Text string `json:"text"`
			} `json:"content"`
			Usage struct {
				InputTokens  int `json:"input_tokens"`
				OutputTokens int `json:"output_tokens"`
			} `json:"usage"`
		}
		if err := json.Unmarshal(out1, &msg1); err != nil {
			t.Fatal(err)
		}
		replyA1 := msg1.Content[0].Text

		shortSys := "Generate a 3-word title for this session."
		longSys := strings.Repeat("Distinct side-job system rubric for background evaluation. ", 52)
		noEvictHdr := map[string]string{"X-Goinfer-KV-No-Evict": "1"}

		for _, stream := range []bool{false, true} {
			for _, sideSys := range []string{shortSys, longSys} {
				r, o := doReq(ts, "/v1/messages", map[string]any{
					"model": "m", "max_tokens": 8, "temperature": 0, "stream": stream,
					"system":   sideSys,
					"messages": []any{map[string]any{"role": "user", "content": "Side task payload"}},
				}, noEvictHdr)
				assertAnthropic529(t, r, o)

				r, o = doReq(ts, "/v1/chat/completions", map[string]any{
					"model": "m", "max_tokens": 8, "temperature": 0, "stream": stream,
					"messages": []any{
						map[string]any{"role": "system", "content": sideSys},
						map[string]any{"role": "user", "content": "Side task payload"},
					},
				}, noEvictHdr)
				assertOpenAI503(t, r, o)
			}

			r, o := doReq(ts, "/v1/completions", map[string]any{
				"model": "m", "prompt": "Side completion task", "max_tokens": 4, "temperature": 0, "stream": stream,
			}, noEvictHdr)
			assertOpenAI503(t, r, o)

			r, o = doReq(ts, "/v1/responses", map[string]any{
				"model": "m", "input": "Side responses task", "max_output_tokens": 4, "temperature": 0, "stream": stream,
			}, noEvictHdr)
			assertOpenAI503(t, r, o)

			r, o = doReq(ts, "/v1/messages", map[string]any{
				"model": "m", "max_tokens": 8, "temperature": 0, "stream": stream,
				"tools":    []any{map[string]any{"name": "echo", "description": "echo", "input_schema": map[string]any{"type": "object"}}},
				"messages": []any{map[string]any{"role": "user", "content": "Side tool call"}},
			}, noEvictHdr)
			assertAnthropic529(t, r, o)

			r, o = doReq(ts, "/v1/chat/completions", map[string]any{
				"model": "m", "max_tokens": 8, "temperature": 0, "stream": stream,
				"tools":    []any{map[string]any{"type": "function", "function": map[string]any{"name": "echo", "description": "echo", "parameters": map[string]any{"type": "object"}}}},
				"messages": []any{map[string]any{"role": "user", "content": "Side tool call"}},
			}, noEvictHdr)
			assertOpenAI503(t, r, o)

			r, o = doReq(ts, "/v1/responses", map[string]any{
				"model": "m", "input": "Side tool call", "max_output_tokens": 8, "temperature": 0, "stream": stream,
				"tools": []any{map[string]any{"type": "function", "name": "echo", "description": "echo", "parameters": map[string]any{"type": "object"}}},
			}, noEvictHdr)
			assertOpenAI503(t, r, o)
		}

		resp2, out2 := doReq(ts, "/v1/messages", map[string]any{
			"model":       "m",
			"max_tokens":  4,
			"temperature": 0,
			"system":      sysA,
			"messages": []any{
				map[string]any{"role": "user", "content": userA1},
				map[string]any{"role": "assistant", "content": replyA1},
				map[string]any{"role": "user", "content": "Now summarize what we found."},
			},
		}, nil)
		if resp2.StatusCode != http.StatusOK {
			t.Fatalf("Turn 2 status %d: %s", resp2.StatusCode, out2)
		}
		var msg2 struct {
			Usage struct {
				InputTokens          int `json:"input_tokens"`
				CacheReadInputTokens int `json:"cache_read_input_tokens"`
			} `json:"usage"`
		}
		if err := json.Unmarshal(out2, &msg2); err != nil {
			t.Fatal(err)
		}
		if msg2.Usage.CacheReadInputTokens < msg1.Usage.InputTokens {
			t.Fatalf("Turn 2 cache_read_input_tokens = %d, want >= Turn 1 input_tokens %d",
				msg2.Usage.CacheReadInputTokens, msg1.Usage.InputTokens)
		}

		rSub, oSub := doReq(ts, "/v1/messages", map[string]any{
			"model": "m", "max_tokens": 4, "temperature": 0,
			"messages": []any{map[string]any{"role": "user", "content": "Subagent task"}},
		}, nil)
		if rSub.StatusCode != http.StatusOK {
			t.Fatalf("subagent on 1-slot status = %d, want 200: %s", rSub.StatusCode, oSub)
		}

		rRO, oRO := doReq(ts, "/v1/chat/completions", map[string]any{
			"model": "m", "max_tokens": 4, "temperature": 0,
			"messages": []any{map[string]any{"role": "user", "content": "Best-effort read-only side call"}},
		}, map[string]string{"X-Goinfer-KV-Read-Only": "1"})
		if rRO.StatusCode != http.StatusOK {
			t.Fatalf("Read-Only alone on 1-slot status = %d, want 200: %s", rRO.StatusCode, oRO)
		}
	})

	t.Run("2-slot admits NoEvict streaming and non-streaming on spare slot and preserves Turn 2", func(t *testing.T) {
		ts := newServer(2)
		sysA := strings.Repeat("Session A persistent context. ", 20)
		userA1 := "First question for session A."

		r1, o1 := doReq(ts, "/v1/chat/completions", map[string]any{
			"model": "m", "max_tokens": 4, "temperature": 0,
			"messages": []any{
				map[string]any{"role": "system", "content": sysA},
				map[string]any{"role": "user", "content": userA1},
			},
		}, nil)
		if r1.StatusCode != http.StatusOK {
			t.Fatalf("Turn 1 status %d: %s", r1.StatusCode, o1)
		}
		var c1 struct {
			Choices []struct {
				Message struct {
					Content string `json:"content"`
				} `json:"message"`
			} `json:"choices"`
			Usage struct {
				PromptTokens int `json:"prompt_tokens"`
			} `json:"usage"`
		}
		_ = json.Unmarshal(o1, &c1)

		noEvictHdr := map[string]string{"X-Goinfer-KV-No-Evict": "1"}
		for _, tc := range []struct {
			path string
			body map[string]any
		}{
			{"/v1/messages", map[string]any{
				"model": "m", "max_tokens": 4, "temperature": 0, "stream": true,
				"messages": []any{map[string]any{"role": "user", "content": "Title this session"}},
			}},
			{"/v1/chat/completions", map[string]any{
				"model": "m", "max_tokens": 4, "temperature": 0, "stream": true,
				"messages": []any{map[string]any{"role": "user", "content": "Summarize tool output"}},
			}},
		} {
			r, o := doReq(ts, tc.path, tc.body, noEvictHdr)
			if r.StatusCode != http.StatusOK {
				t.Fatalf("2-slot streaming NoEvict %s: status %d: %s", tc.path, r.StatusCode, o)
			}
			if ct := r.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
				t.Errorf("%s: Content-Type = %q, want text/event-stream", tc.path, ct)
			}
		}

		r2, o2 := doReq(ts, "/v1/chat/completions", map[string]any{
			"model": "m", "max_tokens": 4, "temperature": 0,
			"messages": []any{
				map[string]any{"role": "system", "content": sysA},
				map[string]any{"role": "user", "content": userA1},
				map[string]any{"role": "assistant", "content": c1.Choices[0].Message.Content},
				map[string]any{"role": "user", "content": "Second question for session A."},
			},
		}, nil)
		if r2.StatusCode != http.StatusOK {
			t.Fatalf("Turn 2 status %d: %s", r2.StatusCode, o2)
		}
		var c2 struct {
			Usage struct {
				PrefillReused int `json:"prefill_reused_tokens"`
			} `json:"usage"`
		}
		_ = json.Unmarshal(o2, &c2)
		if c2.Usage.PrefillReused < c1.Usage.PromptTokens {
			t.Fatalf("Turn 2 prefill_reused_tokens = %d, want >= %d", c2.Usage.PrefillReused, c1.Usage.PromptTokens)
		}
	})
}
