package serveapp

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/engine"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/jobs"
)

func TestKVNoEvict_HeaderParsingAndScopePropagation(t *testing.T) {
	f := newFastRig(t, "ok", true)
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

	post := func(path string, body map[string]any, hdr map[string]string) map[string]any {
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
			post(rt.path, rt.body("m", 8), nil)
			post(rt.path, rt.body("m-fast", 8), nil)
			post(rt.path, rt.body("m", 8), map[string]string{"X-Goinfer-KV-Read-Only": "1"})
			post(rt.path, rt.body("m", 8), map[string]string{"X-Goinfer-KV-No-Evict": "1"})
			post(rt.path, rt.body("m", 8), map[string]string{"X-Goinfer-KV-No-Evict": " TRUE "})
			post(rt.path, rt.body("m", 8), map[string]string{"X-Goinfer-KV-No-Evict": "0"})

			if len(scopes) != 6 {
				t.Fatalf("captured %d scopes, want 6", len(scopes))
			}
			if scopes[0].ReadOnly || scopes[0].NoEvict {
				t.Errorf("main scope = %+v, want ReadOnly=false NoEvict=false", scopes[0])
			}
			if !scopes[1].ReadOnly || scopes[1].NoEvict {
				t.Errorf("fast scope = %+v, want ReadOnly=true NoEvict=false", scopes[1])
			}
			if !scopes[2].ReadOnly || scopes[2].NoEvict {
				t.Errorf("read-only scope = %+v, want ReadOnly=true NoEvict=false", scopes[2])
			}
			for _, idx := range []int{3, 4} {
				if !scopes[idx].ReadOnly || !scopes[idx].NoEvict {
					t.Errorf("no-evict[%d] scope = %+v, want ReadOnly=true NoEvict=true", idx, scopes[idx])
				}
			}
			if scopes[5].ReadOnly || scopes[5].NoEvict {
				t.Errorf("no-evict=0 scope = %+v, want ReadOnly=false NoEvict=false", scopes[5])
			}
		})
	}

	scopes = nil
	post("/v1/completions", map[string]any{"model": "m", "prompt": "hi", "max_tokens": 4}, map[string]string{"X-Goinfer-KV-No-Evict": "true"})
	if len(scopes) != 1 || !scopes[0].ReadOnly || !scopes[0].NoEvict {
		t.Fatalf("/v1/completions scope = %+v, want ReadOnly=true NoEvict=true", scopes)
	}

	scopes = nil
	j := post("/v1/jobs", fastRoutes[0].body("m", 8), map[string]string{"X-Goinfer-KV-No-Evict": "1"})
	id := j["id"].(string)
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
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	if len(scopes) != 1 || !scopes[0].ReadOnly || !scopes[0].NoEvict {
		t.Fatalf("/v1/jobs scope = %+v, want ReadOnly=true NoEvict=true", scopes)
	}
}

type vlTestEngine struct {
	tokens []int
	err    error
}

func (e vlTestEngine) Start(_ context.Context, _ engine.Request) *engine.Stream {
	ch := make(chan int, len(e.tokens))
	for _, id := range e.tokens {
		ch <- id
	}
	close(ch)
	err := e.err
	return engine.NewStream(ch, func() *engine.Report { return &engine.Report{Err: err} }, nil)
}

func TestKVNoEvict_DriveVLReplyPrefixDelayedUntilFirstToken(t *testing.T) {
	f := newFastRig(t, "hello", true)
	helloIDs, err := f.lm.tk.Encode("hello", false)
	if err != nil {
		t.Fatal(err)
	}
	const prefix = "language English<asr_text>"
	vi := visionInput{ReplyPrefix: prefix, ASR: true, ImgPos: 1, ImgLen: 2}
	gr := genRequest{
		promptIDs: []int{1, 2, 3},
		maxTokens: 16,
		readOnly:  true,
		noEvict:   true,
	}

	t.Run("declined turn never calls onText so SSE 200 is not committed", func(t *testing.T) {
		f.lm.fakeEngine = vlTestEngine{err: errKVNoEvictDeclined}
		var chunks []string
		_, gerr := f.lm.driveVL(context.Background(), gr, vi, nil, nil, func(s string) {
			chunks = append(chunks, s)
		})
		if !errors.Is(gerr, errKVNoEvictDeclined) {
			t.Fatalf("driveVL err = %v, want errKVNoEvictDeclined", gerr)
		}
		if len(chunks) != 0 {
			t.Fatalf("onText called on declined NoEvict VL turn: chunks=%q, want none", chunks)
		}
	})

	t.Run("admitted turn emits ReplyPrefix before first generated token", func(t *testing.T) {
		f.lm.fakeEngine = vlTestEngine{tokens: helloIDs}
		var chunks []string
		_, gerr := f.lm.driveVL(context.Background(), gr, vi, nil, nil, func(s string) {
			chunks = append(chunks, s)
		})
		if gerr != nil {
			t.Fatalf("driveVL err = %v, want nil", gerr)
		}
		if len(chunks) < 2 || chunks[0] != prefix {
			t.Fatalf("chunks = %q, want prefix %q first followed by answer", chunks, prefix)
		}
	})

	t.Run("admitted empty completion still emits ReplyPrefix once", func(t *testing.T) {
		f.lm.fakeEngine = vlTestEngine{}
		var chunks []string
		_, gerr := f.lm.driveVL(context.Background(), gr, vi, nil, nil, func(s string) {
			chunks = append(chunks, s)
		})
		if gerr != nil {
			t.Fatalf("driveVL err = %v, want nil", gerr)
		}
		if !slices.Equal(chunks, []string{prefix}) {
			t.Fatalf("chunks = %q, want [%q]", chunks, prefix)
		}
	})
}
