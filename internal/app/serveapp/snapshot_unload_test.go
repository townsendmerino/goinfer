package serveapp

import (
	"bytes"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/app/loadflags"
)

// The idle demoter and the shutdown checkpoint are not requests: each works from a registry snapshot and holds no
// liveness lock, so an unload can complete between the snapshot and the visit to that model. These tests replay that
// order with no race (snapshot, complete unload, visit), then run a sweep across a real unload.

// tieredServer is a server holding the tiny chat model as "tiny", with a session directory and idle demotion after ten
// minutes, after one chat turn: the model keeps one warm session. advance moves the session store's clock.
func tieredServer(t *testing.T) (srv *server, lm *loadedModel, advance func(time.Duration)) {
	t.Helper()
	srv, err := newServer(config{models: modelFlag{{name: "tiny", path: tinyChatCheckpoint(t)}}, load: loadflags.Flags{Backend: "cpu", Quant: "int8int8"},
		kvSessions: 2, sessionDir: t.TempDir(), kvIdleDemote: 10 * time.Minute, kvDemotedMax: 4})
	if err != nil {
		t.Fatalf("newServer: %v", err)
	}
	t.Cleanup(func() { srv.unloadByName("tiny", 10*time.Second) })
	srv.restoreSessions(srv.cfg)
	lm = srv.models["tiny"]
	clk := time.Unix(1_700_000_000, 0)
	lm.sessions.SetClock(func() time.Time { return clk })

	h, _ := srv.routes(srv.cfg, "", io.Discard)
	rec := httptest.NewRecorder()
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"model":"tiny","max_tokens":4,"temperature":0,"messages":[{"role":"user","content":"hi"}]}`))
	req.Header.Set("Content-Type", "application/json")
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("chat turn: %d %s", rec.Code, rec.Body.String())
	}
	return srv, lm, func(d time.Duration) { clk = clk.Add(d) }
}

// unloadTiny unloads tieredServer's model and waits for its drain.
func unloadTiny(t *testing.T, srv *server) {
	t.Helper()
	if status, body, ok := srv.unloadByName("tiny", 10*time.Second); !ok || status != http.StatusOK {
		t.Fatalf("unload: ok %v, status %d, %v", ok, status, body)
	}
}

// savedSessions lists the session snapshots in lm's folder of the session directory.
func savedSessions(t *testing.T, srv *server, lm *loadedModel) []string {
	t.Helper()
	saved, err := filepath.Glob(filepath.Join(sessionSubdir(srv.cfg.sessionDir, lm.fp, lm.name), "session-*"))
	if err != nil {
		t.Fatal(err)
	}
	return saved
}

func TestDemoteIdleSessions_skipsAModelUnloadedSinceTheSnapshot(t *testing.T) {
	srv, lm, advance := tieredServer(t)

	advance(11 * time.Minute)
	var out bytes.Buffer
	demoteIdleSessions(srv.modelList(), &out)
	lm.sessMu.Lock()
	resident, cold := len(lm.sessions.Order()), len(lm.sessions.Cold())
	lm.sessMu.Unlock()
	if resident != 0 || cold != 1 || !strings.Contains(out.String(), `demoted 1 idle session(s) for "tiny"`) {
		t.Fatalf("a sweep over a loaded model with one idle session: resident %d, cold %d, said %q; want 0, 1 and the demotion line", resident, cold, out.String())
	}

	snapshot := srv.modelList()
	unloadTiny(t, srv)
	out.Reset()
	demoteIdleSessions(snapshot, &out)
	if out.Len() != 0 {
		t.Errorf("a sweep over a model unloaded since the snapshot said %q, want nothing", out.String())
	}
}

func TestCheckpointModelSessions_skipsAModelUnloadedSinceTheSnapshot(t *testing.T) {
	srv, lm, _ := tieredServer(t)

	checkpointModelSessions(srv.modelList(), srv.cfg, time.Now().Add(5*time.Second))
	if got := savedSessions(t, srv, lm); len(got) != 1 {
		t.Fatalf("a checkpoint of a loaded model with one warm session left %d snapshot(s), want 1: %v", len(got), got)
	}

	// The unload saves the session itself. A checkpoint that then visits the model from an older snapshot has nothing
	// newer to write and must leave that file alone.
	snapshot := srv.modelList()
	unloadTiny(t, srv)
	if got := savedSessions(t, srv, lm); len(got) != 1 {
		t.Fatalf("the unload left %d snapshot(s), want 1: %v", len(got), got)
	}
	checkpointModelSessions(snapshot, srv.cfg, time.Now().Add(5*time.Second))
	if got := savedSessions(t, srv, lm); len(got) != 1 {
		t.Errorf("a checkpoint over a model unloaded since the snapshot left %d snapshot(s), want the 1 the unload saved: %v", len(got), got)
	}
}

// A load publishes its model before restoring its sessions, so an unload can complete in between.
func TestRestoreModelSessions_skipsAModelUnloadedSincePublish(t *testing.T) {
	srv, lm, _ := tieredServer(t)
	unloadTiny(t, srv)
	if got := savedSessions(t, srv, lm); len(got) != 1 {
		t.Fatalf("the unload left %d snapshot(s), want 1 for a restore to find: %v", len(got), got)
	}
	restoreModelSessions(lm, srv.cfg)
	if lm.sessions != nil {
		t.Error("restoring into an unloaded model gave it sessions again")
	}
}

// A sweep running across a real unload. The drain releases the model's sessions under the lock the sweep holds, which
// is what the race detector checks here: the sweeps go on after the unload so that one reads the released field.
func TestDemoteIdleSessions_whileAModelUnloads(t *testing.T) {
	srv, _, _ := tieredServer(t)
	snapshot := srv.modelList()
	var sweeps atomic.Int64
	stop := make(chan struct{})
	var wg sync.WaitGroup
	wg.Go(func() {
		for {
			select {
			case <-stop:
				return
			default:
			}
			demoteIdleSessions(snapshot, io.Discard)
			sweeps.Add(1)
		}
	})
	defer wg.Wait()
	defer close(stop)
	moreSweeps := func(n int64) {
		t.Helper()
		deadline := time.Now().Add(10 * time.Second)
		for want := sweeps.Load() + n; sweeps.Load() < want; runtime.Gosched() {
			if time.Now().After(deadline) {
				t.Fatalf("the sweeps stopped at %d, short of %d", sweeps.Load(), want)
			}
		}
	}
	moreSweeps(2)
	unloadTiny(t, srv)
	moreSweeps(2)
}
