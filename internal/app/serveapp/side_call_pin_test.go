package serveapp

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/app/serveapp/jobs"
)

func TestSideCall_fastAliasAndHeaderSetReadOnlyScope(t *testing.T) {
	f := newFastRig(t, "ok", true)
	f.lm.scriptedRecurrent = true
	f.lm.concurrent = 1
	f.lm.turns.setCap(1)
	f.s.cfg.maxQueue = 4
	js, err := jobs.NewStore("", 16)
	if err != nil {
		t.Fatal(err)
	}
	f.s.jobs = js
	var scopes []kvScope
	f.lm.onScriptedScope = func(sc kvScope) { scopes = append(scopes, sc) }
	f.ts.Close()

	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/responses", f.s.handleResponses)
	mux.HandleFunc("POST /v1/chat/completions", f.s.handleChat)
	mux.HandleFunc("POST /v1/messages", f.s.handleMessages)
	mux.HandleFunc("POST /v1/completions", f.s.handleCompletions)
	mux.HandleFunc("POST /v1/jobs", f.s.handleCreateJob)
	mux.HandleFunc("GET /v1/jobs/{id}", f.s.handleGetJob)
	ts := httptest.NewServer(mux)
	t.Cleanup(ts.Close)
	f.ts = ts

	postWithHeader := func(path string, body map[string]any, hdr map[string]string) map[string]any {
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
		if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusAccepted {
			t.Fatalf("%s: status %d: %s", path, resp.StatusCode, out)
		}
		var parsed map[string]any
		_ = json.Unmarshal(out, &parsed)
		return parsed
	}

	for _, rt := range fastRoutes {
		t.Run(rt.path, func(t *testing.T) {
			scopes = nil
			*f.prompts = nil

			postWithHeader(rt.path, rt.body("m", 16), nil)
			postWithHeader(rt.path, rt.body("m-fast", 16), nil)
			postWithHeader(rt.path, rt.body("m", 16), map[string]string{"X-Goinfer-KV-Read-Only": "1"})

			if len(scopes) != 3 {
				t.Fatalf("captured %d scopes, want 3", len(scopes))
			}
			if scopes[0].ReadOnly {
				t.Errorf("main model request set ReadOnly=true")
			}
			if !scopes[1].ReadOnly {
				t.Errorf("fast alias request set ReadOnly=false, want true")
			}
			if !scopes[2].ReadOnly {
				t.Errorf("X-Goinfer-KV-Read-Only request set ReadOnly=false, want true")
			}
			ps := *f.prompts
			if !slices.Equal(ps[0], ps[2]) {
				t.Errorf("X-Goinfer-KV-Read-Only changed rendered prompt tokens on main model")
			}
			if slices.Equal(ps[0], ps[1]) {
				t.Errorf("fast alias did not turn thinking off")
			}
		})
	}

	scopes = nil
	postWithHeader("/v1/completions", map[string]any{"model": "m", "prompt": "hello", "max_tokens": 4}, nil)
	postWithHeader("/v1/completions", map[string]any{"model": "m-fast", "prompt": "hello", "max_tokens": 4}, nil)
	postWithHeader("/v1/completions", map[string]any{"model": "m", "prompt": "hello", "max_tokens": 4}, map[string]string{"X-Goinfer-KV-Read-Only": "true"})
	if len(scopes) != 3 || scopes[0].ReadOnly || !scopes[1].ReadOnly || !scopes[2].ReadOnly {
		t.Fatalf("/v1/completions scopes = %+v, want [false, true, true]", scopes)
	}

	// Async POST /v1/jobs also propagates ReadOnly for fast-alias and X-Goinfer-KV-Read-Only requests.
	waitJob := func(id string) {
		t.Helper()
		deadline := time.Now().Add(5 * time.Second)
		for time.Now().Before(deadline) {
			resp, err := http.Get(ts.URL + "/v1/jobs/" + id)
			if err != nil {
				t.Fatal(err)
			}
			var st map[string]any
			_ = json.NewDecoder(resp.Body).Decode(&st)
			resp.Body.Close()
			if st["status"] == "done" || st["status"] == "failed" {
				return
			}
			time.Sleep(5 * time.Millisecond)
		}
		t.Fatalf("job %s did not complete", id)
	}
	scopes = nil
	j1 := postWithHeader("/v1/jobs", fastRoutes[0].body("m-fast", 8), nil)
	waitJob(j1["id"].(string))
	j2 := postWithHeader("/v1/jobs", fastRoutes[0].body("m", 8), map[string]string{"X-Goinfer-KV-Read-Only": "1"})
	waitJob(j2["id"].(string))
	if len(scopes) != 2 || !scopes[0].ReadOnly || !scopes[1].ReadOnly {
		t.Fatalf("/v1/jobs scopes = %+v, want [true, true]", scopes)
	}
}
