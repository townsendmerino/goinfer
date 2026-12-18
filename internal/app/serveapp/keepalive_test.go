package serveapp

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/app/serveapp/wirecore"
)

// expireIdle moves lm's idle deadline to now and runs the unload its timer would run, so a test waits for no clock.
func expireIdle(s *server, lm *loadedModel) {
	lm.residence.idle.mu.Lock()
	lm.residence.idle.due = time.Now()
	lm.residence.idle.mu.Unlock()
	s.unloadIdle(lm)
}

// countingCloser is a stand-in model that counts its closes.
type countingCloser struct{ closed atomic.Int32 }

func (c *countingCloser) Close() error { c.closed.Add(1); return nil }

// keepFakes is a server serving one stand-in model "m" whose reload makes another; loads counts the reloads.
func keepFakes(t *testing.T, keep time.Duration) (s *server, loads *atomic.Int32) {
	t.Helper()
	s = &server{cfg: config{keepAlive: keep, unloadDrainWait: 5 * time.Second}, modelRegistry: modelRegistry{models: map[string]*loadedModel{}}}
	loads = new(atomic.Int32)
	var mk func(context.Context) (*loadedModel, error)
	mk = func(context.Context) (*loadedModel, error) {
		loads.Add(1)
		return &loadedModel{modelIdentity: modelIdentity{name: "m", closer: &countingCloser{}}, residence: modelResidence{reload: mk}}, nil
	}
	lm, _ := mk(t.Context())
	loads.Store(0)
	s.models["m"] = lm
	s.retainLocked(lm.livenessKey())
	return s, loads
}

func (s *server) dormantNow(name string) *dormantModel {
	s.regMu.RLock()
	defer s.regMu.RUnlock()
	return s.dormant[name]
}

func postBody(t *testing.T, h http.Handler, path, body string) (int, string) {
	t.Helper()
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequestWithContext(t.Context(), http.MethodPost, path, strings.NewReader(body)))
	return w.Code, w.Body.String()
}

// TestKeepAlive_unloadsAndReloads: a served model answers, goes dormant when idle (closed, still listed, with no resident bytes),
// and the next requests, sent together, wait for one reload and get the answer the first load gave. Close then succeeds.
func TestKeepAlive_unloadsAndReloads(t *testing.T) {
	h, closer, err := NewHandler([]string{"-model", "tiny=" + tinyChatCheckpoint(t), "-backend", "cpu", "-quant", "int8int8", "-keep-alive", "1h"})
	if err != nil {
		t.Fatal(err)
	}
	s := closer.(*handlerCloser).srv
	const chat = `{"model":"tiny","max_tokens":8,"temperature":0,"messages":[{"role":"user","content":"hi"}]}`
	answer := func() string {
		code, body := postBody(t, h, "/v1/chat/completions", chat)
		var r struct {
			Choices []struct {
				Message struct{ Content string }
			}
		}
		if err := json.Unmarshal([]byte(body), &r); code != http.StatusOK || err != nil || len(r.Choices) != 1 {
			t.Errorf("chat: %d %s (%v)", code, body, err)
			return ""
		}
		return r.Choices[0].Message.Content
	}
	listing := func() map[string]any {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequestWithContext(t.Context(), http.MethodGet, "/v1/models", nil))
		var r struct{ Data []map[string]any }
		if err := json.Unmarshal(w.Body.Bytes(), &r); err != nil || len(r.Data) != 1 {
			t.Fatalf("/v1/models: %s (%v)", w.Body, err)
		}
		return r.Data[0]
	}

	want, before := answer(), listing()
	first := s.modelByName("tiny")
	if _, ok := before["dormant"]; ok {
		t.Fatal("a loaded model is listed dormant")
	}
	expireIdle(s, first)
	d := s.dormantNow("tiny")
	if s.modelByName("tiny") != nil || d == nil {
		t.Fatal("the idle model is still loaded")
	}
	if _, err := first.model.PromptLogitsMany(t.Context(), [][]int{{1}}); err == nil {
		t.Fatal("the unloaded model still answers: it was not closed")
	}
	if l := listing(); l["id"] != "tiny" || l["dormant"] != true || l["resident_bytes"] != 0.0 || l["context_window"] != before["context_window"] || l["fast_model"] != before["fast_model"] {
		t.Fatalf("dormant listing %v, loaded %v", l, before)
	}

	var loads atomic.Int32
	reload := d.reload
	d.reload = func(ctx context.Context) (*loadedModel, error) { loads.Add(1); return reload(ctx) }
	var wg sync.WaitGroup
	for range 6 {
		wg.Go(func() {
			if got := answer(); got != want {
				t.Errorf("after the reload the model answers %q, before %q", got, want)
			}
		})
	}
	wg.Wait()
	if loads.Load() != 1 {
		t.Fatalf("%d reloads for six requests sent together, want 1", loads.Load())
	}
	if l := listing(); l["dormant"] != nil || l["resident_bytes"] != before["resident_bytes"] {
		t.Fatalf("after the reload the listing says %v", l)
	}

	// A second round: a reloaded model goes dormant too, and Close with a dormant model succeeds.
	expireIdle(s, s.modelByName("tiny"))
	if s.dormantNow("tiny") == nil {
		t.Fatal("the reloaded model did not go dormant")
	}
	if err := closer.Close(); err != nil {
		t.Fatal(err)
	}
	if code, body := postBody(t, h, "/v1/chat/completions", chat); code == http.StatusOK {
		t.Fatalf("a closed server loaded its dormant model again: %s", body)
	}
}

// TestKeepAlive_sessionsSurvive: with -session-dir a conversation is saved when its model goes dormant and reused after the reload.
func TestKeepAlive_sessionsSurvive(t *testing.T) {
	for _, dir := range []string{"", t.TempDir()} {
		args := []string{"-model", "tiny=" + tinyChatCheckpoint(t), "-backend", "cpu", "-quant", "int8int8", "-keep-alive", "1h", "-kv-sessions", "2"}
		if dir != "" {
			args = append(args, "-session-dir", dir)
		}
		h, closer, err := NewHandler(args)
		if err != nil {
			t.Fatal(err)
		}
		defer closer.Close()
		s := closer.(*handlerCloser).srv
		reused := func() float64 {
			code, body := postBody(t, h, "/v1/chat/completions", `{"model":"tiny","max_tokens":2,"temperature":0,"messages":[{"role":"user","content":"tell me a story"}]}`)
			var r struct {
				Usage struct {
					Reuse struct{ Reused float64 } `json:"prefill_reuse"`
				}
			}
			if err := json.Unmarshal([]byte(body), &r); code != http.StatusOK || err != nil {
				t.Fatalf("chat: %d %s (%v)", code, body, err)
			}
			return r.Usage.Reuse.Reused
		}
		reused()
		expireIdle(s, s.modelByName("tiny"))
		if got := reused(); (got > 0) != (dir != "") {
			t.Errorf("session dir %q: %v prompt tokens reused after the reload", dir, got)
		}
	}
}

// TestKeepAlive_requestZeroUnloads: keep_alive 0 on a chat request unloads the model by its own timer once the request is done.
func TestKeepAlive_requestZeroUnloads(t *testing.T) {
	h, closer, err := NewHandler([]string{"-model", "tiny=" + tinyChatCheckpoint(t), "-backend", "cpu", "-quant", "int8int8", "-keep-alive", "1h"})
	if err != nil {
		t.Fatal(err)
	}
	defer closer.Close()
	s := closer.(*handlerCloser).srv
	const chat = `{"max_tokens":2,"temperature":0,"messages":[{"role":"user","content":"hi"}],"keep_alive":`
	if code, body := postBody(t, h, "/v1/chat/completions", chat+`"soon"}`); code != http.StatusBadRequest || !strings.Contains(body, "keep_alive") {
		t.Fatalf("a malformed keep_alive: %d %s", code, body)
	}
	for range 2 { // the second request omits the model name too: the sole model is dormant
		if code, body := postBody(t, h, "/v1/chat/completions", chat+`0}`); code != http.StatusOK {
			t.Fatalf("chat: %d %s", code, body)
		}
		for deadline := time.Now().Add(30 * time.Second); s.dormantNow("tiny") == nil; time.Sleep(time.Millisecond) {
			if time.Now().After(deadline) {
				t.Fatal("the model was not unloaded")
			}
		}
	}
}

// TestKeepAlive_heldModelStays: an expired model a request holds is not unloaded, and neither is one whose deadline a later
// request moved.
func TestKeepAlive_heldModelStays(t *testing.T) {
	s, _ := keepFakes(t, time.Hour)
	lm, release, err := s.resolveModel("m", nil)
	if err != nil || lm == nil {
		t.Fatal(lm, err)
	}
	expireIdle(s, lm)
	if s.modelByName("m") != lm {
		t.Fatal("unloaded while a request held it")
	}
	release()
	s.unloadIdle(lm) // the release set a deadline an hour out
	if s.modelByName("m") != lm {
		t.Fatal("unloaded before its deadline")
	}
	expireIdle(s, lm)
	if c := lm.closer.(*countingCloser); s.modelByName("m") != nil || c.closed.Load() != 1 {
		t.Fatalf("idle and expired: loaded %v, closed %d times", s.modelByName("m") != nil, c.closed.Load())
	}
}

// TestKeepAlive_adapterBaseStays: two entries on one model's weights both stay loaded.
func TestKeepAlive_adapterBaseStays(t *testing.T) {
	s, _ := keepFakes(t, time.Hour)
	base := s.models["m"]
	s.models["a"] = &loadedModel{modelIdentity: modelIdentity{name: "a", adapter: "a", closer: base.closer}}
	s.retainLocked(base.closer)
	expireIdle(s, base)
	s.armIdle(s.models["a"], 0)
	if s.modelByName("m") != base || s.modelByName("a") == nil || !s.models["a"].residence.idle.due.IsZero() {
		t.Fatal("a base model with an adapter, or the adapter, was unloaded for idleness")
	}
}

// TestKeepAlive_failedReload: a dormant model that will not load answers 503 on both dialects without the load's own error, stays dormant, and
// is loaded by a later request once it can be.
func TestKeepAlive_failedReload(t *testing.T) {
	s, _ := keepFakes(t, time.Hour)
	expireIdle(s, s.models["m"])
	d := s.dormantNow("m")
	works := d.reload
	d.reload = func(context.Context) (*loadedModel, error) { return nil, errors.New("no room") }
	for name, with := range map[string]func(http.ResponseWriter, string, func(*loadedModel)){"openai": s.withModel, "anthropic": s.withModelAnthropic} {
		w := httptest.NewRecorder()
		with(w, "m", func(*loadedModel) { t.Error("served") })
		if w.Code != http.StatusServiceUnavailable || !strings.Contains(w.Body.String(), "could not be loaded again") || strings.Contains(w.Body.String(), "no room") {
			t.Errorf("%s: %d %s", name, w.Code, w.Body)
		}
	}
	func() { // a load that panics must not strand the requests behind it
		d.reload = func(context.Context) (*loadedModel, error) { panic("load") }
		defer func() { _ = recover() }()
		_, _ = s.wake("m")
	}()
	d.reload = works
	if lm, release, err := s.resolveModel("m", nil); lm == nil || err != nil {
		t.Fatal(lm, err)
	} else {
		release()
	}
}

// TestKeepAlive_unloadByName: an unload of a dormant model stops serving it, and one that lands during its reload wins: the
// reloaded model is closed, not served.
func TestKeepAlive_unloadByName(t *testing.T) {
	s, _ := keepFakes(t, time.Hour)
	expireIdle(s, s.models["m"])
	if st, body, ok := s.unloadByName("m", time.Second); !ok || st != http.StatusOK || body["freed"] != true {
		t.Fatal(st, body, ok)
	}
	if _, _, ok := s.unloadByName("m", time.Second); ok {
		t.Fatal("a second unload found the model")
	}

	s, _ = keepFakes(t, time.Hour)
	expireIdle(s, s.models["m"])
	d := s.dormantNow("m")
	late := &countingCloser{}
	d.reload = func(context.Context) (*loadedModel, error) {
		if _, _, ok := s.unloadByName("m", time.Second); !ok {
			t.Error("the reloading model was not found")
		}
		return &loadedModel{modelIdentity: modelIdentity{name: "m", closer: late}}, nil
	}
	if lm, _, err := s.resolveModel("m", nil); lm != nil || err != nil {
		t.Fatalf("resolved %v, %v after the unload", lm, err)
	}
	if late.closed.Load() != 1 {
		t.Fatalf("the reloaded model was closed %d times, want 1", late.closed.Load())
	}
}

// TestKeepAlive_dormantNameIsTaken: another load cannot take a dormant model's name.
func TestKeepAlive_dormantNameIsTaken(t *testing.T) {
	s, _ := keepFakes(t, time.Hour)
	expireIdle(s, s.models["m"])
	other := &countingCloser{}
	if s.publishLoaded(&loadedModel{modelIdentity: modelIdentity{name: "m", closer: other}}) || other.closed.Load() != 1 {
		t.Fatalf("published over a dormant model, or leaked (closed %d times)", other.closed.Load())
	}
}

// TestKeepAlive_offByDefault: without -keep-alive nothing is ever armed and a startup model's request value is ignored; a model
// loaded while the server runs takes it.
func TestKeepAlive_offByDefault(t *testing.T) {
	zero := &wirecore.KeepAlive{TTL: 0}
	s, _ := keepFakes(t, 0)
	s.startKeepAlive()
	lm, release, _ := s.resolveModel("m", zero)
	release()
	if !lm.residence.idle.due.IsZero() {
		t.Fatal("a startup model has a deadline without -keep-alive")
	}
	for _, c := range []struct {
		name  string
		flag  time.Duration
		late  bool
		asked *wirecore.KeepAlive
		want  time.Duration
	}{
		{"off", 0, false, nil, keepNever},
		{"off, asked", 0, false, zero, keepNever},
		{"off, loaded late", 0, true, nil, keepNever},
		{"off, loaded late, asked", 0, true, zero, 0},
		{"on", time.Minute, false, nil, time.Minute},
		{"on, asked", time.Minute, false, &wirecore.KeepAlive{TTL: time.Hour}, time.Hour},
		{"on, asked to stay", time.Minute, true, &wirecore.KeepAlive{TTL: wirecore.KeepNever}, keepNever},
	} {
		s.cfg.keepAlive = c.flag
		if got := s.keepAliveFor(&loadedModel{residence: modelResidence{late: c.late}}, c.asked); got != c.want {
			t.Errorf("%s: %v, want %v", c.name, got, c.want)
		}
	}
}

// TestKeepAlive_closeDuringReload: a model that finishes loading after the server began to close is closed, not published.
func TestKeepAlive_closeDuringReload(t *testing.T) {
	s, _ := keepFakes(t, time.Hour)
	_, cancel := s.initLifeContext()
	expireIdle(s, s.models["m"])
	var loaded io.Closer
	d := s.dormantNow("m")
	reload := d.reload
	d.reload = func(ctx context.Context) (*loadedModel, error) {
		cancel(errServerShutdown)
		lm, err := reload(ctx)
		loaded = lm.closer
		return lm, err
	}
	if found, err := s.wake("m"); !found || err != nil {
		t.Fatal(found, err)
	}
	if s.modelByName("m") != nil || loaded.(*countingCloser).closed.Load() != 1 {
		t.Fatal("a closing server published a reloaded model, or leaked it")
	}
	s.stopKeepAlive(time.Second)
	if lm, _, err := s.resolveModel("m", nil); lm != nil || err != nil {
		t.Fatal("a closed server still resolves its dormant model")
	}
}
