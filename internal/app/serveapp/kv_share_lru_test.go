package serveapp

import (
	"bytes"
	"context"
	"encoding/json"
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
